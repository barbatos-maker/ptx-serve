use ptx_text::{InklingTokenizer, Result};
use std::{hint::black_box, time::Instant};

fn main() -> Result<()> {
    let tokenizer = InklingTokenizer::load("/hdd/model/Inkling-2-Mini")?;
    let line = "CT211에서 토큰 경계를 확인합니다. The quick brown fox jumps over a lazy dog. 🚀\n\
                fn append(v: &mut Vec<u32>, i: u32) { v.push(i + 42); } // 디코딩\n\
                for (int j = 0; j < 1024; ++j) { std::cout << j << '\\n'; }\n";
    let doc = line.repeat(10240 / line.len());
    let ids = tokenizer.encode(&doc);
    assert_eq!(tokenizer.decode(&ids, false)?, doc);
    let runs = 500;
    let report = |task: &str, start: Instant| {
        let seconds = start.elapsed().as_secs_f64() / runs as f64;
        println!(
            "{task}: {:.3} ms/document, {:.2} MB/s",
            seconds * 1e3,
            doc.len() as f64 / seconds / 1e6
        );
    };
    println!(
        "{} UTF-8 bytes, {} tokens, {runs} iterations",
        doc.len(),
        ids.len()
    );
    let start = Instant::now();
    for _ in 0..runs {
        black_box(tokenizer.encode(black_box(&doc)));
    }
    report("encode", start);
    let start = Instant::now();
    for _ in 0..runs {
        black_box(tokenizer.decode(black_box(&ids), false)?);
    }
    report("decode", start);
    Ok(())
}
