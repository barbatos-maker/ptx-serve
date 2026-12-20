use ptx_http::{ChatRequest, LogitsProcessor};
use std::collections::BTreeMap;

#[test]
fn penalties_precede_bias_and_temperature() {
    let req = ChatRequest {
        repetition_penalty: Some(2.),
        presence_penalty: Some(1.),
        frequency_penalty: Some(0.5),
        temperature: Some(0.5),
        logit_bias: Some(BTreeMap::from([(0, 1.)])),
        logprobs: Some(true),
        top_logprobs: Some(3),
        ..Default::default()
    };
    let mut sampler = LogitsProcessor::new(&req, &[0, 1], None).unwrap();
    // Prompt repetition only. Scores [4,-1,0] become [6,-4,0].
    let first = sampler.sample(&[4., -1., 0.]).unwrap();
    assert_eq!(first.token, 0);
    let top = first.top_logprobs;
    assert_eq!(top.iter().map(|e| e.0).collect::<Vec<_>>(), [0, 2, 1]);
    assert!((top[0].1 - top[1].1 - 6.).abs() < 1e-10);
    assert!((top[1].1 - top[2].1 - 4.).abs() < 1e-10);
    // The generated token now incurs both presence and frequency costs.
    let next = sampler.sample(&[4., -1., 0.]).unwrap().top_logprobs;
    assert!((next[0].1 - next[1].1 - 3.).abs() < 1e-10);
}

#[test]
fn normalization_after_min_k_and_nucleus_filters() {
    let req = ChatRequest {
        temperature: Some(1.),
        top_p: Some(0.79),
        min_p: Some(0.25),
        top_k: Some(3),
        logprobs: Some(true),
        top_logprobs: Some(20),
        ..Default::default()
    };
    let mut p = LogitsProcessor::new(&req, &[], None).unwrap();
    let sample = p
        .sample(&[5f32.ln(), 3f32.ln(), 2f32.ln(), 1.5f32.ln(), 0.])
        .unwrap();
    assert_eq!(sample.top_logprobs.len(), 2);
    assert!((sample.top_logprobs[0].1.exp() - 0.625).abs() < 1e-6);
    assert!((sample.top_logprobs[1].1.exp() - 0.375).abs() < 1e-6);
    assert_eq!(sample.logprob, sample.top_logprobs[sample.token as usize].1);
    let mut p = LogitsProcessor::new(
        &ChatRequest {
            min_p: Some(1.),
            top_p: Some(1.),
            ..req
        },
        &[],
        None,
    )
    .unwrap();
    assert_eq!(p.sample(&[-10., -9.9, 0.]).unwrap().top_logprobs, [(2, 0.)]);
}

#[test]
fn seed_replays_across_steps_greedy_breaks_ties_by_id() {
    let run = |seed, temperature| {
        let req = ChatRequest {
            seed: Some(seed),
            temperature: Some(temperature),
            ignore_eos: true,
            ..Default::default()
        };
        let mut p = LogitsProcessor::new(&req, &[], Some(2)).unwrap();
        (0..30)
            .map(|_| p.sample(&[0., 0., 100.]).unwrap().token)
            .collect::<Vec<_>>()
    };
    assert_eq!(run(1, 1.), run(1, 1.));
    assert_ne!(run(1, 1.), run(2, 1.));
    assert_eq!(run(2, 0.), [0; 30]);
    assert!(!run(1, 1.).contains(&2));
}
#[test]
fn invalid_floats_and_empty_distributions_are_errors() {
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let req = ChatRequest {
            temperature: Some(x),
            ..Default::default()
        };
        assert!(req.validate_sampling().is_err());
        let req = ChatRequest {
            repetition_penalty: Some(x),
            ..Default::default()
        };
        assert!(req.validate_sampling().is_err());
        let mut p = LogitsProcessor::new(&ChatRequest::default(), &[], None).unwrap();
        assert!(p.sample(&[x]).is_err());
        assert!(p.sample(&[]).is_err());
    }
}
