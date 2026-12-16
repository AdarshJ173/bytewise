//! Cost profile of covers on real text: for evenly spaced character cuts
//! of the multilingual fixture, the number of branches (one LM call each),
//! the branches off the text's own encoding (the calls a primed KV cache
//! does not already answer), leaves, and time; for both the prefix cover
//! and the joint next-byte cover. Prints one Markdown row per tokenizer.
//!
//! `cargo run --release --example cover_stats -- data/tokenizers/{gpt2,xglm}.json`

use bytewise::cover::{Cover, Coverer};
use bytewise::tokenizer::{NormSegment, Tokenizer};
use std::time::Instant;

#[derive(Default)]
struct Acc {
    n: usize,
    branches: usize,
    off_path: usize,
    leaves: usize,
    times: Vec<f64>,
}

impl Acc {
    fn add(&mut self, c: &Cover, ids: &[u32], dt: f64) {
        self.n += 1;
        self.branches += c.branches.len();
        self.off_path += c
            .branches
            .iter()
            .filter(|b| !ids.starts_with(&b.context))
            .count();
        self.leaves += c.len();
        self.times.push(dt);
    }

    fn row(&mut self) -> String {
        self.times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let q = |f: f64| self.times[((self.times.len() - 1) as f64 * f) as usize] * 1e3;
        let n = self.n as f64;
        format!(
            "{:.2} | {:.2} | {:.0} | {:.2} | {:.1}",
            self.branches as f64 / n,
            self.off_path as f64 / n,
            self.leaves as f64 / n,
            q(0.5),
            q(0.99)
        )
    }
}

fn main() {
    let texts: Vec<String> = include_str!("../tests/fixtures/multilingual.jsonl")
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .filter(|t: &String| t.chars().count() >= 8)
        .collect();
    println!("| tokenizer | prefixes | branches | off-path | leaves | p50 ms | p99 ms | next-byte branches | off-path | leaves | p50 ms | p99 ms |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|");
    for path in std::env::args().skip(1) {
        let tok = Tokenizer::from_file(&path).unwrap();
        let cov = Coverer::new(&tok).unwrap();
        let (mut pre, mut next) = (Acc::default(), Acc::default());
        for text in texts.iter().step_by(6) {
            let segs = tok.segments(text);
            let [NormSegment::Text(norm)] = &segs[..] else {
                continue;
            };
            let ids = tok.encode_normalized(norm);
            // Up to 12 evenly spaced character cuts per text keep a run to
            // a minute or two per tokenizer.
            let cuts: Vec<usize> = norm.char_indices().skip(1).map(|(k, _)| k).collect();
            let stride = cuts.len().div_ceil(12).max(1);
            for &k in cuts.iter().step_by(stride) {
                let p = &norm.as_bytes()[..k];
                let t = Instant::now();
                let c = cov.cover_normalized(p).unwrap();
                pre.add(&c, &ids, t.elapsed().as_secs_f64());
                let t = Instant::now();
                let c = cov.cover_next_bytes(p).unwrap();
                let dt = t.elapsed().as_secs_f64();
                if dt > 1.0 && std::env::var_os("COVER_STATS_SLOW").is_some() {
                    eprintln!(
                        "slow next-byte cover {dt:.1}s: {:?}",
                        String::from_utf8_lossy(p)
                    );
                }
                next.add(&c, &ids, dt);
            }
        }
        let name = std::path::Path::new(&path)
            .file_stem()
            .unwrap()
            .to_string_lossy()
            .into_owned();
        let n = pre.n;
        println!("| {name} | {n} | {} | {} |", pre.row(), next.row());
    }
}
