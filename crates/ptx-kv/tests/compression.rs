use ptx_kv::{
    HostL2Cache, KvCompressionConfig,
    KvDtype::{self, *},
    L2Entry,
};

#[test]
fn all_pairs_match_wire_layout_and_round_trip() {
    let formats = [Bf16, Fp16, Fp8E4M3, Fp8E5M2, Int8, Int4];
    let values: Vec<_> = (0..2 * 128 * 16)
        .map(|i| 2. * (i as f32 * 0.383).sin())
        .collect();
    for k in formats {
        for v in formats {
            let cfg = KvCompressionConfig {
                k_dtype: k,
                v_dtype: v,
                v_group_size: 32,
                ..Default::default()
            };
            let layout = cfg.layout(2, 128).unwrap();
            for (dtype, group, len) in [
                (k, 64, layout.k_bytes_per_block),
                (v, 32, layout.v_bytes_per_block),
            ] {
                let bytes = dtype.quantize(&values, group).unwrap();
                assert_eq!(bytes.len(), len);
                let decoded = dtype.dequantize(&bytes, group).unwrap();
                assert_eq!(values.len(), decoded.len());
                let tolerance = match dtype {
                    Bf16 => 0.004,
                    Fp16 => 0.0005,
                    Fp8E4M3 => 0.063,
                    Fp8E5M2 => 0.126,
                    Int8 => 0.009,
                    Int4 => 0.135,
                    Nvfp4 => unreachable!(),
                };
                for (&x, y) in values.iter().zip(decoded) {
                    assert!((x - y).abs() < tolerance, "{dtype:?}: {x} vs {y}")
                }
            }
            assert_eq!(layout.bytes_per_block(), 16 * layout.bytes_per_token());
            assert_eq!(
                layout.max_blocks_for_vram_bytes(8 * layout.bytes_per_block() - 1),
                7
            );
        }
    }
}
#[test]
fn exact_bytes_and_validation() {
    let cfg = KvCompressionConfig {
        k_dtype: Fp8E4M3,
        v_dtype: Int4,
        ..Default::default()
    };
    let l = cfg.layout(1, 128).unwrap();
    assert_eq!((l.k_bytes_per_token, l.v_bytes_per_token), (128, 70));
    let baseline = KvCompressionConfig::default().layout(1, 128).unwrap();
    assert_eq!(baseline.bytes_per_token(), 512);
    assert!(baseline.bytes_per_token() as f64 / l.bytes_per_token() as f64 > 2.5);
    assert_eq!(Int8.group_bytes(64).unwrap(), 67);
    assert_eq!(Int4.quantize(&[0., 15.], 2).unwrap(), [0, 60, 0, 240]);
    for n in [0, 1, 3, 48, 256] {
        assert!(
            KvCompressionConfig {
                v_group_size: n,
                ..cfg
            }
            .validate(128)
            .is_err()
        )
    }
    assert!(
        KvCompressionConfig {
            block_tokens: 0,
            ..cfg
        }
        .validate(128)
        .is_err()
    );
    assert!(cfg.layout(usize::MAX, 128).is_err());
    assert!(Int8.dequantize(&[1], 64).is_err());
    assert!(Int4.quantize(&[f32::NAN; 64], 64).is_err());
    for dtype in [Int8, Int4] {
        for x in [-12., 0., 0.5] {
            let bytes = dtype.quantize(&[x; 64], 64).unwrap();
            assert!((dtype.dequantize(&bytes, 64).unwrap()[0] - x).abs() < 0.01);
        }
    }
}
#[test]
fn fp8_wire_values() {
    for (dtype, max, code, one) in [
        (KvDtype::Fp8E4M3, 448., 126, 56),
        (Fp8E5M2, 57344., 123, 60),
    ] {
        assert_eq!(
            dtype.quantize(&[1., max, f32::MAX, -0.], 1).unwrap(),
            [one, code, code, 128]
        );
        for i in 0..=code {
            for b in [i, i + 128] {
                let x = dtype.dequantize(&[b], 1).unwrap();
                assert_eq!(dtype.quantize(&x, 1).unwrap(), [b]);
            }
        }
    }
}
#[test]
fn typed_l2_blocks_cannot_alias() {
    let mut cache = HostL2Cache::new(32768);
    let key = vec![1; 8];
    let cfg = KvCompressionConfig {
        k_dtype: Fp8E4M3,
        v_dtype: Int4,
        block_tokens: 8,
        ..Default::default()
    };
    let a = cfg.layout(1, 128).unwrap();
    let b = KvCompressionConfig {
        k_dtype: Int4,
        v_dtype: Fp8E4M3,
        ..cfg
    }
    .layout(1, 128)
    .unwrap();
    let c = KvCompressionConfig {
        k_group_size: 32,
        ..cfg
    }
    .layout(1, 128)
    .unwrap();
    let entry = L2Entry {
        offset: 0,
        bytes: a.bytes_per_block(),
    };
    cache.insert_block(key.clone(), a, entry).unwrap();
    assert_eq!(cache.get(&key), None);
    assert_eq!(cache.get_block(&key, b), None);
    assert_eq!(cache.get_block(&key, c), None);
    assert!(cache.insert_block(key.clone(), b, entry).is_err());
    let second = L2Entry {
        offset: entry.bytes,
        ..entry
    };
    cache.insert_block(key.clone(), b, second).unwrap();
    assert_eq!(cache.get_block(&key, a), Some(entry));
    assert_eq!(cache.get_block(&key, b), Some(second));
    assert_eq!(cache.evict_all_l2_for_sleep(), entry.bytes * 2);
    assert_eq!(cache.get_block(&key, b), None);
}

#[test]
fn planned_pages_feed_paged_kv_radix_and_l2() {
    use ptx_kv::{BlockPool, PagedKv, RadixCache};
    let cfg = KvCompressionConfig {
        k_dtype: Fp16,
        v_dtype: Int4,
        block_tokens: 8,
        ..Default::default()
    };
    let layout = cfg.layout(1, 128).unwrap();
    let capacity = layout.bytes_per_block() * 3;
    let pool = BlockPool::for_layout(layout, capacity).unwrap();
    let mut seq = PagedKv::new(pool.clone());
    let mut tree = RadixCache::new(pool.clone());
    let mut l2 = HostL2Cache::new(capacity);
    seq.append(17).unwrap();
    assert_eq!(pool.available(), 0);
    assert_eq!(tree.insert(&[9; 17], &seq).unwrap(), 2);
    assert_eq!(tree.lookup(&[9; 15]).len(), 8);
    let block = layout.quantize_block(&[2.; 1024], &[-1.; 1024]).unwrap();
    assert_eq!(block.len(), layout.bytes_per_block());
    let entry = L2Entry {
        offset: 0,
        bytes: block.len(),
    };
    l2.insert_block(vec![9; 8], layout, entry).unwrap();
    assert_eq!(l2.get_block(&[9; 8], layout), Some(entry));
    let (k, v) = layout.dequantize_block(&block).unwrap();
    assert_eq!(k, [2.; 1024]);
    assert!(v.iter().all(|x| (x + 1.).abs() < 0.001));
    assert!(layout.dequantize_block(&block[1..]).is_err());
    assert!(layout.quantize_block(&k, &v[1..]).is_err());
}

#[test]
fn unit_nvfp4_and_sliding_policy() {
    let x = [
        0., 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5., 6., -0.5, -1., -1.5, -2., -3., -4., -6.,
    ];
    let wire = Nvfp4.quantize(&x, 16).unwrap();
    assert_eq!(wire, [0x38, 0, 0x22, 0x44, 0x66, 0x97, 0xba, 0xdc, 0xfe]);
    assert_eq!(Nvfp4.quantize(&[0.; 16], 16).unwrap(), [0; 9]);
    assert_eq!(Nvfp4.dequantize(&wire, 16).unwrap()[8..], x[8..]);
    let mut c = KvCompressionConfig {
        k_dtype: Nvfp4,
        v_dtype: Nvfp4,
        ..Default::default()
    };
    assert_eq!(c.layout(13, 128).unwrap().bytes_per_token(), 1872);
    assert_eq!(
        c.sliding().layout(39, 128).unwrap().bytes_per_token(),
        19968
    );
    c.swa_k_dtype = Some(Fp8E4M3);
    assert_eq!(c.sliding().layout(1, 128).unwrap().bytes_per_token(), 384);
}
