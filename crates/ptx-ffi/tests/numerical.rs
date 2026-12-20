use ptx_ffi::*;
use std::ptr::{null, null_mut};

#[path = "numerical/linear.rs"]
mod linear;

// Only plain integer and floating point buffers are used by these tests.
trait Element: Copy + Default {}
impl Element for u8 {}
impl Element for u16 {}
impl Element for i32 {}
impl Element for f32 {}
fn upload<'a, T: Element>(rt: &'a Runtime, x: &[T]) -> DeviceBuffer<'a> {
    upload_on(rt, 0, x)
}
fn upload_on<'a, T: Element>(rt: &'a Runtime, device: i32, x: &[T]) -> DeviceBuffer<'a> {
    let mut d = rt.alloc(device, size_of_val(x)).unwrap();
    d.copy_from(unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), size_of_val(x)) })
        .unwrap();
    d
}
fn alloc<T: Element>(rt: &Runtime, n: usize) -> DeviceBuffer<'_> {
    rt.alloc(0, n * size_of::<T>()).unwrap()
}
fn read<T: Element>(s: &CudaStream, d: &DeviceBuffer) -> Vec<T> {
    s.sync().unwrap();
    assert!(d.bytes().is_multiple_of(size_of::<T>()));
    let mut values = vec![T::default(); d.bytes() / size_of::<T>()];
    d.copy_to(unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast(), d.bytes()) })
        .unwrap();
    values
}
fn f(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}
fn bits(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
fn bf(x: f32) -> f32 {
    f(bits(x))
}
fn pattern(n: usize, mut seed: u32, scale: f32) -> Vec<u16> {
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            bits(((seed >> 16) as i32 - 32768) as f32 * (scale / 32768.))
        })
        .collect()
}
fn desc(buf: &DeviceBuffer, dtype: u32, dims: &[usize]) -> bs_tensor_t {
    let mut shape = [0; 4];
    for (p, &v) in shape.iter_mut().zip(dims) {
        *p = v as u64
    }
    bs_tensor_t {
        data: buf.as_ptr(),
        scales: null(),
        shape,
        rank: dims.len() as u32,
        dtype,
        bytes: buf.bytes() as u64,
        device: buf.device(),
        block_elements: match dtype {
            BS_DTYPE_NVFP4 => 16,
            BS_DTYPE_MXFP8 | BS_DTYPE_MXFP4 => 32,
            _ => 1,
        },
    }
}

fn compare(got: &[f32], expected: &[f32], tolerance: f64) -> (f64, f64) {
    assert_eq!(got.len(), expected.len());
    let (mut xx, mut yy, mut xy, mut peak, mut err, mut at) = (0., 0., 0., 0f64, 0f64, 0);
    for (i, (&x, &y)) in got.iter().zip(expected).enumerate() {
        assert!(x.is_finite() && y.is_finite(), "nonfinite {i} {x} {y}");
        let (x, y) = (x as f64, y as f64);
        xx += x * x;
        yy += y * y;
        xy += x * y;
        peak = peak.max(y.abs());
        if (x - y).abs() > err {
            err = (x - y).abs();
            at = i;
        }
    }
    if peak == 0. {
        assert_eq!(err, 0.);
        return (1., 0.);
    }
    let cos = xy / (xx * yy).sqrt();
    assert!(
        cos >= 0.9999 && err <= tolerance * peak,
        "cos {cos}, peak {peak}, max error {err} at {at}, got {} vs {}",
        got[at],
        expected[at]
    );
    (cos, err / peak)
}

fn check_bf(s: &CudaStream, d: &DeviceBuffer, reference: &[f32]) {
    let got: Vec<_> = read::<u16>(s, d).into_iter().map(f).collect();
    compare(&got, reference, 0.008);
}
#[path = "numerical/attention.rs"]
mod attention;
#[path = "numerical/ops.rs"]
mod ops;
#[path = "numerical/selector.rs"]
mod selector;

#[path = "numerical/integer.rs"]
mod integer;
#[path = "numerical/split_kv.rs"]
mod split_kv;
