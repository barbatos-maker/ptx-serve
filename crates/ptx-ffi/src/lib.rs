//! CT211 CUDA runtime and raw ABI v1 bindings.
//!
//! [Runtime] borrows tie allocations, graphs and streams to their owner.
//! See `kernels/include/ptx_kernels.h` for the device layouts. Raw
//! operations enqueue work. Keep buffers live until their stream completes
//! and through every replay of graphs that reference them. [sampling] verifies
//! DFlash2 proposals using sparse conditional scores on the host.
#![allow(non_camel_case_types)]

use std::ffi::c_void;

pub const BS_ABI_VERSION: u32 = 1;
pub type bs_status_t = i32;
pub const BS_OK: bs_status_t = 0;
pub const BS_INVALID_ARGUMENT: bs_status_t = 1;
pub const BS_UNSUPPORTED: bs_status_t = 2;
pub const BS_OUT_OF_MEMORY: bs_status_t = 3;
pub const BS_CUDA_ERROR: bs_status_t = 4;
pub type bs_dtype_t = u32;
pub const BS_DTYPE_BF16: bs_dtype_t = 1;
pub const BS_DTYPE_NVFP4: bs_dtype_t = 2;
pub const BS_DTYPE_MXFP4: bs_dtype_t = 3;
pub const BS_DTYPE_FP8_E4M3: bs_dtype_t = 4;
pub const BS_DTYPE_MXFP8: bs_dtype_t = 5;
pub const BS_DTYPE_Q8_0: bs_dtype_t = 6;
pub const BS_DTYPE_F16: bs_dtype_t = 7;
pub const BS_DTYPE_F32: bs_dtype_t = 8;
pub const BS_DTYPE_INT8_W8A8: bs_dtype_t = 9;
pub const BS_DTYPE_INT8_W8A16: bs_dtype_t = 10;
pub const BS_DTYPE_INT4_AWQ: bs_dtype_t = 11;
pub const BS_DTYPE_INT4_GPTQ: bs_dtype_t = 12;
pub const BS_DTYPE_Q4_0: bs_dtype_t = 13;
pub const BS_DTYPE_Q4_K: bs_dtype_t = 14;

pub const BS_INT4_ROW: u32 = 0;
pub const BS_INT4_NATIVE: u32 = 1;
pub const BS_INT4_GPTQ_V1: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct bs_int4_scales_t {
    pub scales: *const u16,
    pub zeros: *const c_void,
    pub zero_bits: u32,
    pub packing: u32,
}

pub const BS_KV_BF16: u32 = 1;
pub const BS_KV_FP16: u32 = 2;
pub const BS_KV_FP8_E4M3: u32 = 3;
pub const BS_KV_FP8_E5M2: u32 = 4;
pub const BS_KV_INT8: u32 = 5;
pub const BS_KV_INT4: u32 = 6;
pub const BS_KV_NVFP4: u32 = 7;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct bs_kv_config_t {
    pub k_dtype: u32,
    pub v_dtype: u32,
    pub k_group_size: u32,
    pub v_group_size: u32,
    pub block_tokens: u32,
}

impl TryFrom<ptx_kv::KvCompressionConfig> for bs_kv_config_t {
    type Error = Error;
    fn try_from(c: ptx_kv::KvCompressionConfig) -> Result<Self, Error> {
        use ptx_kv::KvDtype::*;
        let dtype = |d| match d {
            Bf16 => BS_KV_BF16,
            Fp16 => BS_KV_FP16,
            Fp8E4M3 => BS_KV_FP8_E4M3,
            Fp8E5M2 => BS_KV_FP8_E5M2,
            Int8 => BS_KV_INT8,
            Int4 => BS_KV_INT4,
            Nvfp4 => BS_KV_NVFP4,
        };
        let c = c.effective();
        c.validate(128).map_err(|_| Error(BS_INVALID_ARGUMENT))?;
        Ok(Self {
            k_dtype: dtype(c.k_dtype),
            v_dtype: dtype(c.v_dtype),
            k_group_size: c.k_group_size as u32,
            v_group_size: c.v_group_size as u32,
            block_tokens: c
                .block_tokens
                .try_into()
                .map_err(|_| Error(BS_INVALID_ARGUMENT))?,
        })
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct bs_kv_cache_t {
    pub config: bs_kv_config_t,
    pub device: i32,
    pub total_heads: i32,
    pub first_head: i32,
    pub kv_heads: i32,
    pub pages: u32,
    pub bytes: u64,
    pub data: *mut u8,
    pub table: *const i32,
    pub error: *mut i32,
}

#[repr(C)]
pub struct bs_runtime_t {
    _opaque: [u8; 0],
}
#[repr(C)]
pub struct bs_vmm_t {
    _opaque: [u8; 0],
}
#[repr(C)]
pub struct bs_graph_t {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct bs_nvfp4_scales_t {
    pub blocks: *const u8,
    pub amax: *const f32,
    pub denominator: f32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct bs_tensor_t {
    pub data: *mut c_void,
    pub scales: *const c_void,
    pub shape: [u64; 4],
    pub bytes: u64,
    pub rank: u32,
    pub dtype: bs_dtype_t,
    pub device: i32,
    pub block_elements: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct bs_target_attn_t {
    pub q: *const c_void,
    pub r: *const c_void,
    pub gate: *const c_void,
    pub sink: *const c_void,
    pub k: *const c_void,
    pub v: *const c_void,
    pub q_scale: *const c_void,
    pub r_scale: *const c_void,
    pub projection: *const c_void,
    pub cache: *mut u8,
    pub table: *const i32,
    pub position: *const i32,
    pub out: *mut c_void,
    pub start: i32,
    pub rows: i32,
    pub window: i32,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct bs_selector_t {
    pub logits: *const f32,
    pub hidden: *const c_void,
    pub projection: *const c_void,
    pub predecessor: *const c_void,
    pub successor: *const c_void,
    pub ids: *mut i32,
    pub unary: *mut f32,
    pub scores: *mut f32,
    pub used: *mut f32,
    pub proposals: *mut i32,
    pub stride: i32,
    pub valid: i32,
    pub anchor: i32,
    pub start: i32,
    pub temperature: f32,
    pub seed: u64,
}
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct bs_candidate_t {
    pub score: f32,
    pub id: i32,
}
unsafe extern "C" {
    pub fn bs_embedding(
        ids: *const i32,
        weights: *const c_void,
        first: i32,
        count: i32,
        out: *mut c_void,
        rows: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_residual_start(
        partial: *const c_void,
        attention: *const c_void,
        r0: *mut f32,
        rows: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_residual_finish(
        r0: *const f32,
        mlp: *const c_void,
        partial: *mut c_void,
        rows: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_top16_shard(
        logits: *const f32,
        stride: i32,
        first: i32,
        valid: i32,
        out: *mut bs_candidate_t,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_select_tp(
        params: *const bs_selector_t,
        left: *const bs_candidate_t,
        right: *const bs_candidate_t,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_abi_version() -> u32;
    pub fn bs_tensor_size() -> u64;
    pub fn bs_status_name(status: bs_status_t) -> *const std::ffi::c_char;
    pub fn bs_validate_tensor(tensor: *const bs_tensor_t) -> bs_status_t;
    pub fn bs_stream_create(
        runtime: *mut bs_runtime_t,
        device: i32,
        out: *mut *mut c_void,
    ) -> bs_status_t;
    pub fn bs_stream_destroy(stream: *mut c_void) -> bs_status_t;
    pub fn bs_stream_sync(stream: *mut c_void) -> bs_status_t;
    pub fn bs_alloc(
        runtime: *mut bs_runtime_t,
        device: i32,
        bytes: u64,
        out: *mut *mut c_void,
    ) -> bs_status_t;
    pub fn bs_free(device: i32, ptr: *mut c_void) -> bs_status_t;
    pub fn bs_memcpy(device: i32, dst: *mut c_void, src: *const c_void, bytes: u64) -> bs_status_t;
    pub fn bs_runtime_create(
        devices: *const i32,
        count: u32,
        out: *mut *mut bs_runtime_t,
    ) -> bs_status_t;
    pub fn bs_runtime_destroy(runtime: *mut bs_runtime_t) -> bs_status_t;
    pub fn bs_uva_enable_peer_access(runtime: *mut bs_runtime_t, src: i32, dst: i32)
    -> bs_status_t;
    pub fn bs_vmm_reserve(
        runtime: *mut bs_runtime_t,
        device: i32,
        bytes: u64,
        out: *mut *mut bs_vmm_t,
    ) -> bs_status_t;
    pub fn bs_vmm_address(allocation: *mut bs_vmm_t, out: *mut *mut c_void) -> bs_status_t;
    pub fn bs_vmm_sleep(allocation: *mut bs_vmm_t, host: *mut c_void, bytes: u64) -> bs_status_t;
    pub fn bs_vmm_restore(
        allocation: *mut bs_vmm_t,
        host: *const c_void,
        bytes: u64,
    ) -> bs_status_t;
    pub fn bs_vmm_release(allocation: *mut bs_vmm_t) -> bs_status_t;
    pub fn bs_linear_dispatch(
        runtime: *mut bs_runtime_t,
        weights: *const bs_tensor_t,
        input: *const bs_tensor_t,
        output: *mut bs_tensor_t,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_kv_append(
        runtime: *mut bs_runtime_t,
        cache: *const bs_kv_cache_t,
        keys: *const bs_tensor_t,
        values: *const bs_tensor_t,
        start: u32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_paged_attention(
        runtime: *mut bs_runtime_t,
        cache: *const bs_kv_cache_t,
        query: *const bs_tensor_t,
        seq_len: u32,
        window: u32,
        output: *mut bs_tensor_t,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_gemv(
        runtime: *mut bs_runtime_t,
        weights: *const bs_tensor_t,
        input: *const bs_tensor_t,
        output: *mut bs_tensor_t,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_gemm(
        runtime: *mut bs_runtime_t,
        weights: *const bs_tensor_t,
        input: *const bs_tensor_t,
        output: *mut bs_tensor_t,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_all_reduce_sum(
        runtime: *mut bs_runtime_t,
        peers: *mut bs_tensor_t,
        count: u32,
        streams: *const *mut c_void,
    ) -> bs_status_t;
    pub fn bs_attention(
        runtime: *mut bs_runtime_t,
        query: *const bs_tensor_t,
        keys: *const bs_tensor_t,
        values: *const bs_tensor_t,
        block_table: *const i32,
        seq_len: u32,
        window: u32,
        output: *mut bs_tensor_t,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_moe(
        runtime: *mut bs_runtime_t,
        input: *const bs_tensor_t,
        experts: *const bs_tensor_t,
        indices: *const i32,
        scores: *const f32,
        top_k: u32,
        output: *mut bs_tensor_t,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_graph_begin(runtime: *mut bs_runtime_t, stream: *mut c_void) -> bs_status_t;
    pub fn bs_graph_end(
        runtime: *mut bs_runtime_t,
        stream: *mut c_void,
        out: *mut *mut bs_graph_t,
    ) -> bs_status_t;
    pub fn bs_graph_launch(graph: *mut bs_graph_t, stream: *mut c_void) -> bs_status_t;
    pub fn bs_graph_destroy(graph: *mut bs_graph_t) -> bs_status_t;
    pub fn bs_quantize(
        format: bs_dtype_t,
        x: *const c_void,
        codes: *mut u8,
        blocks: *mut u8,
        row_scale: *mut f32,
        channel_max: *const f32,
        weight: i32,
        rows: i32,
        width: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_rms_norm(
        x: *const c_void,
        dtype: bs_dtype_t,
        gamma: *const c_void,
        residual: *mut c_void,
        out: *mut c_void,
        rows: i32,
        width: i32,
        draft: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_softcap(
        logits: *mut f32,
        rows: i32,
        stride: i32,
        valid: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_rope(
        x: *mut c_void,
        positions: *const i32,
        rows: i32,
        heads: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_swiglu(
        gate_up: *const c_void,
        out: *mut c_void,
        rows: i32,
        width: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_attn_res(
        sources: *const c_void,
        last_f32: *const f32,
        queries: *const f32,
        out: *mut f32,
        rows: i32,
        depth: i32,
        count: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_loop_controller(
        dst: *const f32,
        message: *const f32,
        down: *const c_void,
        gain: *const c_void,
        forget: *const c_void,
        gamma: *const c_void,
        out: *mut c_void,
        rows: i32,
        pass: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_short_conv(
        x: *const c_void,
        history: *const c_void,
        weights: *const c_void,
        delta: *const c_void,
        out: *mut c_void,
        rows: i32,
        width: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_history_commit(
        history: *mut c_void,
        x: *const c_void,
        committed: i32,
        width: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_draft_conv(
        x: *const c_void,
        base: *const c_void,
        delta: *const c_void,
        out: *mut c_void,
        rows: i32,
        width: i32,
        side: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_target_attention(params: *const bs_target_attn_t, stream: *mut c_void)
    -> bs_status_t;
    pub fn bs_draft_store(
        k: *const c_void,
        v: *const c_void,
        cache: *mut c_void,
        slots: *const i32,
        rows: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_draft_attention(
        q: *const c_void,
        cache: *const c_void,
        table: *const i32,
        tmp_k: *const c_void,
        tmp_v: *const c_void,
        out: *mut c_void,
        start: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_route(
        logits: *const f32,
        bias: *const f32,
        indices: *mut i32,
        gamma: *mut f32,
        rows: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_situ(
        gate_up: *const c_void,
        gamma: *const f32,
        out: *mut c_void,
        slots: i32,
        width: i32,
        stream: *mut c_void,
    ) -> bs_status_t;
    pub fn bs_select(params: *const bs_selector_t, stream: *mut c_void) -> bs_status_t;
}
mod runtime;
pub use runtime::*;
#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::{null, null_mut};

    #[test]
    fn linked_kernel_contains_cuda_image_and_runtime() {
        // Inspect the final link so a host-only compilation or removal of
        // cudart by --as-needed cannot silently pass the ABI probes.
        let output = std::process::Command::new("readelf")
            .env("LC_ALL", "C")
            .args(["-SW", "-d"])
            .arg(std::env::current_exe().unwrap())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let elf = String::from_utf8(output.stdout).unwrap();
        assert!(
            elf.split_whitespace().any(|s| s == ".nv_fatbin"),
            "missing CUDA image"
        );
        assert!(
            elf.lines()
                .any(|line| line.contains("(NEEDED)") && line.contains("[libcudart.so")),
            "missing CUDA runtime dependency"
        );
    }

    #[test]
    fn status_names_and_layout() {
        use std::mem::offset_of;
        assert_eq!(size_of::<bs_nvfp4_scales_t>(), 24);
        assert_eq!(size_of::<bs_int4_scales_t>(), 24);
        assert_eq!(size_of::<bs_kv_config_t>(), 20);
        assert_eq!(size_of::<bs_kv_cache_t>(), 72);
        assert_eq!(size_of::<bs_target_attn_t>(), 120);
        assert_eq!(size_of::<bs_selector_t>(), 112);
        assert_eq!(size_of::<bs_candidate_t>(), 8);
        assert_eq!(align_of::<bs_tensor_t>(), 8);
        assert_eq!(offset_of!(bs_tensor_t, shape), 16);
        assert_eq!(offset_of!(bs_tensor_t, bytes), 48);
        assert_eq!(offset_of!(bs_tensor_t, dtype), 60);
        assert_eq!(offset_of!(bs_tensor_t, block_elements), 68);
        for (code, name) in [
            (BS_OK, "BS_OK"),
            (BS_INVALID_ARGUMENT, "BS_INVALID_ARGUMENT"),
            (BS_UNSUPPORTED, "BS_UNSUPPORTED"),
            (BS_OUT_OF_MEMORY, "BS_OUT_OF_MEMORY"),
            (BS_CUDA_ERROR, "BS_CUDA_ERROR"),
            (-1, "BS_UNKNOWN"),
        ] {
            // SAFETY: bs_status_name always returns a static C string.
            let actual = unsafe { std::ffi::CStr::from_ptr(bs_status_name(code)) };
            assert_eq!(actual.to_bytes(), name.as_bytes());
        }
    }

    #[test]
    fn host_descriptor_and_handles() {
        let mut data = [0u8; 64];
        let mut tensor = bs_tensor_t {
            data: data.as_mut_ptr().cast(),
            scales: null(),
            shape: [1, 32, 0, 0],
            bytes: 64,
            rank: 2,
            dtype: BS_DTYPE_F16,
            device: 0,
            block_elements: 1,
        };
        // SAFETY: the descriptor and out slots are local and valid. Probes never
        // access the data pointer or any CUDA resource.
        unsafe {
            assert_eq!(bs_validate_tensor(&tensor), BS_OK);
            tensor.rank = 5;
            assert_eq!(bs_validate_tensor(&tensor), BS_INVALID_ARGUMENT);
            tensor.rank = 2;
            tensor.shape[0] = u64::MAX;
            assert_eq!(bs_validate_tensor(&tensor), BS_INVALID_ARGUMENT);
            let mut runtime = std::ptr::dangling_mut();
            assert_eq!(
                bs_runtime_create([0, 0].as_ptr(), 2, &mut runtime),
                BS_INVALID_ARGUMENT
            );
            assert!(runtime.is_null());
            let mut address = data.as_mut_ptr().cast();
            assert_eq!(
                bs_vmm_address(null_mut(), &mut address),
                BS_INVALID_ARGUMENT
            );
            assert!(address.is_null());
        }
    }

    #[test]
    fn host_abi_matches() {
        unsafe {
            assert_eq!(bs_abi_version(), BS_ABI_VERSION);
            assert_eq!(bs_tensor_size() as usize, size_of::<bs_tensor_t>());
            assert_eq!(
                bs_runtime_create(null(), 0, null_mut()),
                BS_INVALID_ARGUMENT
            );
        }
    }
}

pub mod inkling2;
pub mod muse_glimmer;
pub mod qwen4;
pub mod sampling;
