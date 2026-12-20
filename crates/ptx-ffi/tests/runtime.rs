use ptx_ffi::*;
use std::process::Command;

fn usage() -> Vec<u32> {
    let result = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
        .unwrap();
    assert!(result.status.success());
    String::from_utf8(result.stdout)
        .unwrap()
        .lines()
        .map(|s| s.trim().parse().unwrap())
        .collect()
}

fn bf(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
fn input(dev: usize, len: usize) -> Vec<u8> {
    (0..len)
        .flat_map(|i| bf(((i * 157 + dev * 137) % 1021) as f32 / 37. - 10.).to_le_bytes())
        .collect()
}
fn sum(a: &[u8], b: &[u8]) -> Vec<u8> {
    fn float(p: &[u8]) -> f32 {
        f32::from_bits((u16::from_le_bytes([p[0], p[1]]) as u32) << 16)
    }
    a.as_chunks::<2>()
        .0
        .iter()
        .zip(b.as_chunks::<2>().0)
        .flat_map(|(x, y)| bf(float(x) + float(y)).to_le_bytes())
        .collect()
}

#[test]
fn peer_sum_graph_and_vmm() -> Result<(), Error> {
    let rt = Runtime::new(&[0, 1])?;
    let s = [rt.stream(0)?, rt.stream(1)?];
    let streams = s.each_ref().map(CudaStream::as_raw);
    let bytes = 256 << 20;
    let mut v = [rt.reserve(0, bytes)?, rt.reserve(1, bytes)?];
    let pointers = [v[0].address()?, v[1].address()?];
    let mut host = vec![0u8; bytes];
    for n in [2304, 2304 * 4, 2304 * 8, 73, 12291] {
        let mut desc = [0, 1].map(|i| bs_tensor_t {
            data: pointers[i],
            scales: std::ptr::null(),
            shape: [1, n as u64, 0, 0],
            bytes: (2 * n) as u64,
            rank: 2,
            dtype: BS_DTYPE_BF16,
            device: i as i32,
            block_elements: 1,
        });
        let mut reduce = || {
            check(unsafe { bs_all_reduce_sum(rt.as_raw(), desc.as_mut_ptr(), 2, streams.as_ptr()) })
        };
        let a = input(0, n);
        let b = input(1, n);
        for (d, p) in [a.as_slice(), b.as_slice()].iter().enumerate() {
            check(unsafe { bs_memcpy(d as i32, pointers[d], p.as_ptr().cast(), p.len() as u64) })?;
        }
        reduce()?;
        let expected = sum(&a, &b);
        let verify = |reference: &[u8]| -> Result<(), Error> {
            for (i, stream) in s.iter().enumerate() {
                stream.sync()?;
                let mut got = vec![0u8; 2 * n];
                check(unsafe {
                    bs_memcpy(
                        i as i32,
                        got.as_mut_ptr().cast(),
                        pointers[i],
                        got.len() as u64,
                    )
                })?;
                assert!(
                    got == reference,
                    "rank {i}, elements {n}, first bad byte {:?}",
                    got.iter().zip(reference).position(|(x, y)| x != y)
                );
            }
            Ok(())
        };
        verify(&expected)?;
        let mut g1 = None;
        let g0 = s[0].capture(|| {
            g1 = Some(s[1].capture(|| {
                reduce()?;
                reduce()
            })?);
            Ok(())
        })?;
        let launch = || unsafe {
            g0.launch(&s[0])?;
            g1.as_ref().unwrap().launch(&s[1])
        };
        launch()?;
        let twice = sum(&expected, &expected);
        let four = sum(&twice, &twice);
        verify(&four)?;
        if n == 2304 * 8 {
            for (i, slice) in host.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                *slice = (i as u64).wrapping_mul(0x517cc1b727220a95).to_ne_bytes();
            }
            host[..four.len()].copy_from_slice(&four);
            for (d, region) in v.iter_mut().enumerate() {
                host[bytes - 1] = d as u8;
                region.copy_from(&host)?;
            }
            let before = usage();
            for region in &mut v {
                region.sleep()?;
                assert!(region.sleep().is_err());
            }
            let asleep = usage();
            eprintln!("VMM VRAM in MiB {before:?} -> {asleep:?}");
            for i in 0..2 {
                assert!(asleep[i] <= 1024 && before[i] >= asleep[i] + 256);
                assert_eq!(pointers[i], v[i].address()?);
                v[i].restore()?;
                assert_eq!(pointers[i], v[i].address()?);
                let mut got = vec![0u8; bytes];
                v[i].copy_to(&mut got)?;
                host[bytes - 1] = i as u8;
                assert!(got == host, "VMM round trip mismatch on rank {i}");
            }
        }
        launch()?;
        let eight = sum(&four, &four);
        verify(&sum(&eight, &eight))?;
    }
    Ok(())
}

#[test]
fn buffers_and_recovery() -> Result<(), Error> {
    let rt = Runtime::new(&[0])?;
    assert!(rt.alloc(1, 4).is_err());
    let s = rt.stream(0)?;
    let mut buf = rt.alloc(0, 11)?;
    assert!(buf.copy_from(&[1]).is_err());
    buf.copy_from(&[4; 11])?;
    let mut out = [0; 11];
    buf.copy_to(&mut out)?;
    assert_eq!(out, [4; 11]);
    assert!(s.capture(|| Err(Error(BS_INVALID_ARGUMENT))).is_err());
    s.sync()?;
    let mut v = rt.reserve(0, 11)?;
    v.copy_from(&out)?;
    v.sleep()?;
    assert!(v.copy_to(&mut out).is_err());
    v.restore()?;
    v.copy_to(&mut out)?;
    assert_eq!(out, [4; 11]);
    Ok(())
}
