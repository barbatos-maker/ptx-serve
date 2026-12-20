use ptx_ffi::muse_glimmer::{Config, Engine, VOCAB, top20};
use std::path::Path;

#[test]
fn rejects_invalid_geometry_before_opening_checkpoint() {
    let defaults = Config::default();
    for cfg in [
        Config {
            max_batch: 0,
            ..defaults
        },
        Config {
            max_batch: 9,
            ..defaults
        },
        Config {
            max_model_len: 0,
            ..defaults
        },
        Config {
            max_model_len: 131073,
            ..defaults
        },
        Config {
            kv: ptx_kv::KvCompressionConfig {
                block_tokens: 256,
                ..defaults.kv
            },
            ..defaults
        },
    ] {
        let err = Engine::open(cfg, Path::new("missing")).err().unwrap();
        assert!(err.to_string().starts_with("invalid Muse"));
    }
}

#[test]
fn stable_rank_boundary_and_global_normalization() {
    let mut logits = vec![-20.; VOCAB];
    let middle = VOCAB / 2;
    logits[middle - 1] = 20.;
    logits[middle] = 20.;
    let best = top20(&logits).unwrap();
    assert_eq!(best.len(), 20);
    assert_eq!(best[0].0 as usize, middle - 1);
    assert_eq!(best[1].0 as usize, middle);
    assert_eq!(best[2].0, 0);
    assert_eq!(best[19].0, 17);
    assert!((best[0].1 + std::f64::consts::LN_2).abs() < 1e-10);
    logits[0] = f32::NAN;
    assert!(top20(&logits).is_err());
    assert!(top20(&logits[1..]).is_err());
}
