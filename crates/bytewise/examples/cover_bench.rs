//! Times cover computation on every prefix of a few texts.
//!
//! `cargo run --release --example cover_bench -- path/to/tokenizer.json`

use bytewise::cover::Coverer;
use bytewise::tokenizer::{NormSegment, Tokenizer};
use std::time::Instant;

const TEXTS: &[&str] = &[
    "The quick brown fox jumps over the lazy dog, and then it naps.",
    "def fibonacci(n):\n    return n if n < 2 else fibonacci(n - 1) + fibonacci(n - 2)",
    "東京は日本の首都です。人口は約1400万人です。",
    "Die Straße war naß, aber wir gingen trotzdem spazieren.",
];

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: cover_bench TOKENIZER_JSON");
    let tok = Tokenizer::from_file(&path).unwrap();
    let cov = Coverer::new(&tok).unwrap();
    if let Ok(p) = std::env::var("BENCH_PREFIX") {
        let p = p.replace("\\n", "\n");
        for k in 0..3 {
            let t = Instant::now();
            let c = cov.cover_normalized(p.as_bytes()).unwrap();
            println!(
                "run {k}: {:.1} ms, {} branches, {} leaves",
                1e3 * t.elapsed().as_secs_f64(),
                c.branches.len(),
                c.len()
            );
        }
        return;
    }
    let (mut n, mut leaves, mut branches) = (0usize, 0usize, 0usize);
    let mut worst = (0.0f64, String::new());
    let t0 = Instant::now();
    let limit: usize = std::env::args()
        .nth(2)
        .map_or(TEXTS.len(), |s| s.parse().unwrap());
    for text in &TEXTS[..limit] {
        let segs = tok.segments(text);
        let [NormSegment::Text(norm)] = &segs[..] else {
            continue;
        };
        for p in 1..=norm.len() {
            let t = Instant::now();
            let c = cov.cover_normalized(&norm.as_bytes()[..p]).unwrap();
            let dt = t.elapsed().as_secs_f64();
            if dt > worst.0 {
                worst = (
                    dt,
                    String::from_utf8_lossy(&norm.as_bytes()[..p]).into_owned(),
                );
            }
            n += 1;
            leaves += c.len();
            branches += c.branches.len();
        }
    }
    let total = t0.elapsed().as_secs_f64();
    println!(
        "{n} prefixes: {:.3} ms/prefix, {:.1} branches and {:.0} leaves on average; worst {:.1} ms at {:?}",
        1e3 * total / n as f64,
        branches as f64 / n as f64,
        leaves as f64 / n as f64,
        1e3 * worst.0,
        worst.1
    );
}
