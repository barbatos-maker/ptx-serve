use super::*;
use std::{fmt, ptr::null_mut};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Error(pub bs_status_t);
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = unsafe { std::ffi::CStr::from_ptr(bs_status_name(self.0)) };
        f.write_str(&name.to_string_lossy())
    }
}
impl std::error::Error for Error {}
pub fn check(status: bs_status_t) -> Result<(), Error> {
    if status == BS_OK {
        Ok(())
    } else {
        Err(Error(status))
    }
}

// A runtime owns a single pair of collective streams' epoch counters. Keep
// handles thread-local and tie every child to the runtime that allocated it.
/// One or two devices in tensor-parallel rank order.
pub struct Runtime(*mut bs_runtime_t);
impl Runtime {
    pub fn new(devices: &[i32]) -> Result<Self, Error> {
        if !(1..=2).contains(&devices.len()) {
            return Err(Error(BS_INVALID_ARGUMENT));
        }
        let mut r = null_mut();
        check(unsafe { bs_runtime_create(devices.as_ptr(), devices.len() as u32, &mut r) })?;
        Ok(Self(r))
    }
    pub fn as_raw(&self) -> *mut bs_runtime_t {
        self.0
    }
    pub fn stream(&self, device: i32) -> Result<CudaStream<'_>, Error> {
        let mut ptr = null_mut();
        check(unsafe { bs_stream_create(self.0, device, &mut ptr) })?;
        Ok(CudaStream { runtime: self, ptr })
    }
    pub fn alloc(&self, device: i32, bytes: usize) -> Result<DeviceBuffer<'_>, Error> {
        let mut ptr = null_mut();
        check(unsafe { bs_alloc(self.0, device, bytes as u64, &mut ptr) })?;
        Ok(DeviceBuffer {
            runtime: self,
            device,
            ptr,
            bytes,
        })
    }
    pub fn reserve(&self, device: i32, bytes: usize) -> Result<VmmAllocation<'_>, Error> {
        let mut ptr = null_mut();
        check(unsafe { bs_vmm_reserve(self.0, device, bytes as u64, &mut ptr) })?;
        Ok(VmmAllocation {
            _runtime: self,
            ptr,
            device,
            bytes,
            backup: None,
        })
    }
}
impl Drop for Runtime {
    fn drop(&mut self) {
        unsafe {
            bs_runtime_destroy(self.0);
        }
    }
}

/// Owned nonblocking stream. Use [CudaStream::sync] before reading results.
pub struct CudaStream<'r> {
    runtime: &'r Runtime,
    ptr: *mut c_void,
}
impl<'r> CudaStream<'r> {
    pub fn as_raw(&self) -> *mut c_void {
        self.ptr
    }
    pub fn sync(&self) -> Result<(), Error> {
        check(unsafe { bs_stream_sync(self.ptr) })
    }
    /// Capture a stream. Nest captures on the two devices for collectives.
    /// Any raw operation submitted by the callback must also be safe to replay
    /// on this stream until the returned graph is destroyed.
    pub fn capture(
        &self,
        record: impl FnOnce() -> Result<(), Error>,
    ) -> Result<CudaGraph<'r>, Error> {
        struct Recording<'a>(&'a CudaStream<'a>);
        impl Drop for Recording<'_> {
            fn drop(&mut self) {
                // End capture even when a recording closure panics.
                let _ = self.0.finish();
            }
        }
        check(unsafe { bs_graph_begin(self.runtime.0, self.ptr) })?;
        let guard = Recording(self);
        record()?;
        std::mem::forget(guard);
        self.finish()
    }
    fn finish(&self) -> Result<CudaGraph<'r>, Error> {
        let mut ptr = null_mut();
        check(unsafe { bs_graph_end(self.runtime.0, self.ptr, &mut ptr) })?;
        Ok(CudaGraph {
            ptr,
            runtime: self.runtime,
        })
    }
}
impl Drop for CudaStream<'_> {
    fn drop(&mut self) {
        unsafe {
            bs_stream_destroy(self.ptr);
        }
    }
}

/// Instantiated graph. Generic CUDA captures contain untyped device
/// pointers. For safe paired reduction replay use [AllReduceGraph].
pub struct CudaGraph<'r> {
    ptr: *mut bs_graph_t,
    runtime: &'r Runtime,
}
impl CudaGraph<'_> {
    /// # Safety
    /// All captured device pointers must remain valid and mapped through
    /// completion. Serialize launches, and submit any paired peer graph
    /// before waiting for either stream.
    pub unsafe fn launch(&self, stream: &CudaStream<'_>) -> Result<(), Error> {
        if !std::ptr::eq(stream.runtime, self.runtime) {
            return Err(Error(BS_INVALID_ARGUMENT));
        }
        check(unsafe { bs_graph_launch(self.ptr, stream.ptr) })
    }
}
impl Drop for CudaGraph<'_> {
    fn drop(&mut self) {
        unsafe {
            bs_graph_destroy(self.ptr);
        }
    }
}

/// Device bytes with full-length, blocking upload and download operations.
pub struct DeviceBuffer<'r> {
    runtime: &'r Runtime,
    device: i32,
    ptr: *mut c_void,
    bytes: usize,
}
impl DeviceBuffer<'_> {
    pub fn device(&self) -> i32 {
        self.device
    }
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn copy_from(&mut self, data: &[u8]) -> Result<(), Error> {
        if data.len() != self.bytes {
            return Err(Error(BS_INVALID_ARGUMENT));
        }
        check(unsafe {
            bs_memcpy(
                self.device,
                self.ptr,
                data.as_ptr().cast(),
                self.bytes as u64,
            )
        })
    }
    pub fn copy_to(&self, data: &mut [u8]) -> Result<(), Error> {
        if data.len() != self.bytes {
            return Err(Error(BS_INVALID_ARGUMENT));
        }
        check(unsafe {
            bs_memcpy(
                self.device,
                data.as_mut_ptr().cast(),
                self.ptr,
                self.bytes as u64,
            )
        })
    }
}
impl Drop for DeviceBuffer<'_> {
    fn drop(&mut self) {
        unsafe {
            bs_free(self.device, self.ptr);
        }
    }
}

/// Address-stable virtual allocation with an owned host backup while asleep.
/// Sleep acts on this mapping only. The engine controls the two-rank drain
/// and checks total memory pressure before declaring a service-level sleep.
pub struct VmmAllocation<'r> {
    _runtime: &'r Runtime,
    ptr: *mut bs_vmm_t,
    device: i32,
    bytes: usize,
    backup: Option<Vec<u8>>,
}
impl VmmAllocation<'_> {
    /// The address remains reserved in both states. Only access it while awake.
    pub fn address(&self) -> Result<*mut c_void, Error> {
        let mut p = null_mut();
        check(unsafe { bs_vmm_address(self.ptr, &mut p) })?;
        Ok(p)
    }
    pub fn copy_from(&mut self, data: &[u8]) -> Result<(), Error> {
        if self.backup.is_some() || data.len() != self.bytes {
            return Err(Error(BS_INVALID_ARGUMENT));
        }
        check(unsafe {
            bs_memcpy(
                self.device,
                self.address()?,
                data.as_ptr().cast(),
                self.bytes as u64,
            )
        })
    }
    pub fn copy_to(&self, data: &mut [u8]) -> Result<(), Error> {
        if self.backup.is_some() || data.len() != self.bytes {
            return Err(Error(BS_INVALID_ARGUMENT));
        }
        check(unsafe {
            bs_memcpy(
                self.device,
                data.as_mut_ptr().cast(),
                self.address()?,
                self.bytes as u64,
            )
        })
    }
    pub fn sleep(&mut self) -> Result<(), Error> {
        if self.backup.is_some() {
            return Err(Error(BS_INVALID_ARGUMENT));
        }
        let mut host = Vec::<u8>::new();
        host.try_reserve_exact(self.bytes)
            .map_err(|_| Error(BS_OUT_OF_MEMORY))?;
        // The blocking copy initializes the entire host allocation on success.
        unsafe {
            check(bs_vmm_sleep(
                self.ptr,
                host.as_mut_ptr().cast(),
                self.bytes as u64,
            ))?;
            host.set_len(self.bytes);
        }
        self.backup = Some(host);
        Ok(())
    }
    pub fn restore(&mut self) -> Result<(), Error> {
        let host = self.backup.as_ref().ok_or(Error(BS_INVALID_ARGUMENT))?;
        check(unsafe { bs_vmm_restore(self.ptr, host.as_ptr().cast(), self.bytes as u64) })?;
        self.backup = None;
        Ok(())
    }
}
impl Drop for VmmAllocation<'_> {
    fn drop(&mut self) {
        unsafe {
            bs_vmm_release(self.ptr);
        }
    }
}

/// A captured, in-place BF16 collective. Borrowing the allocations prevents
/// freeing, resizing, or replacing either buffer while the graphs can run.
pub struct AllReduceGraph<'a, 'r> {
    graphs: [CudaGraph<'r>; 2],
    streams: &'a [CudaStream<'r>; 2],
    buffers: &'a mut [DeviceBuffer<'r>; 2],
}
impl<'r> Runtime {
    /// Capture both ranks together. Buffers and streams are in runtime rank order.
    pub fn capture_all_reduce_bf16<'a>(
        &'r self,
        streams: &'a [CudaStream<'r>; 2],
        buffers: &'a mut [DeviceBuffer<'r>; 2],
    ) -> Result<AllReduceGraph<'a, 'r>, Error> {
        if buffers
            .iter()
            .any(|b| !std::ptr::eq(self, b.runtime) || !b.bytes.is_multiple_of(2))
            || streams.iter().any(|s| !std::ptr::eq(self, s.runtime))
        {
            return Err(Error(BS_INVALID_ARGUMENT));
        }
        let mut descriptors = buffers.each_ref().map(|buf| bs_tensor_t {
            data: buf.ptr,
            device: buf.device,
            scales: std::ptr::null(),
            shape: [buf.bytes as u64 / 2, 0, 0, 0],
            bytes: buf.bytes as u64,
            rank: 1,
            dtype: BS_DTYPE_BF16,
            block_elements: 1,
        });
        let raw = streams.each_ref().map(CudaStream::as_raw);
        let mut other = None;
        let first = streams[0].capture(|| {
            other = Some(streams[1].capture(|| {
                // SAFETY: Both descriptor and stream arrays are live through
                // submission. Their pointed-to resources are borrowed below.
                check(unsafe {
                    bs_all_reduce_sum(self.0, descriptors.as_mut_ptr(), 2, raw.as_ptr())
                })
            })?);
            Ok(())
        })?;
        Ok(AllReduceGraph {
            graphs: [first, other.ok_or(Error(BS_CUDA_ERROR))?],
            streams,
            buffers,
        })
    }
}

impl AllReduceGraph<'_, '_> {
    /// Submit both ranks before blocking for the result.
    pub fn replay(&self) -> Result<(), Error> {
        for (g, s) in self.graphs.iter().zip(self.streams) {
            // SAFETY: The buffer borrows cover both streams' completion.
            unsafe { g.launch(s) }?;
        }
        for s in self.streams {
            s.sync()?;
        }
        Ok(())
    }
    pub fn copy_from(&mut self, rank: usize, bytes: &[u8]) -> Result<(), Error> {
        self.buffers
            .get_mut(rank)
            .ok_or(Error(BS_INVALID_ARGUMENT))?
            .copy_from(bytes)
    }
    pub fn copy_to(&self, rank: usize, bytes: &mut [u8]) -> Result<(), Error> {
        self.buffers
            .get(rank)
            .ok_or(Error(BS_INVALID_ARGUMENT))?
            .copy_to(bytes)
    }
}
