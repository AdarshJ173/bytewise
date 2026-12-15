//! Soundness of covers on real tokenizers and text: for a prefix `p` of the
//! normalized text, the minimal covering prefix of the *true* encoding of the
//! full text must be in `cover(p)`.

mod common;

use bytewise::cover::{minimal_covering_prefix, Coverer};
use bytewise::tokenizer::NormSegment;

/// Deterministic sample of byte positions in `0..=n`.
fn positions(n: usize, seed: usize, k: usize) -> Vec<usize> {
    if n <= k {
        return (0..=n).collect();
    }
    let mut x = seed as u64 * 0x9E37_79B9_7F4A_7C15 + 1;
    let mut v: Vec<usize> = (0..k)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % (n as u64 + 1)) as usize
        })
        .collect();
    v.push(n);
    v.sort();
    v.dedup();
    v
}

fn check(name: &str, per_text: usize, max_len: usize) {
    let Some(tok) = common::load(name) else {
        return;
    };
    let cov = Coverer::new(&tok).unwrap();
    let (mut n, mut total, mut worst) = (0usize, 0usize, 0usize);
    for (ti, text) in common::texts().iter().enumerate() {
        let segs = tok.segments(text);
        let [NormSegment::Text(norm)] = &segs[..] else {
            continue;
        };
        if norm.len() > max_len {
            continue;
        }
        let ids = tok.encode_normalized(norm);
        if ids.iter().any(|&i| tok.vocab().is_special(i)) {
            continue;
        }
        for p in positions(norm.len(), ti, per_text) {
            let want = minimal_covering_prefix(&tok, &ids, p).unwrap();
            let cover = cov.cover_normalized(&norm.as_bytes()[..p]).unwrap();
            assert!(
                cover.contains(want),
                "{name}: prefix {:?} of {norm:?}: true leaf {want:?} missing from {} leaves",
                String::from_utf8_lossy(&norm.as_bytes()[..p]),
                cover.len()
            );
            n += 1;
            total += cover.len();
            worst = worst.max(cover.len());
        }
    }
    eprintln!(
        "{name}: {n} prefixes, {:.1} leaves on average, at most {worst}",
        total as f64 / n as f64
    );
}

#[test]
fn gpt2() {
    check("gpt2", 12, 400);
}

#[test]
fn llama3() {
    check("llama3", 12, 400);
}

#[test]
fn qwen3() {
    check("qwen3", 12, 400);
}

#[test]
fn llama2() {
    check("llama2", 4, 120);
}

#[test]
fn unigram_t5fixture() {
    check("unigram_t5fixture", 12, 400);
}

#[test]
fn unigram_spiece30k() {
    check("unigram_spiece30k", 12, 400);
}

/// The model-specific fast paths give the same covers as full re-encoding.
fn fast_matches_reference(name: &str, texts: usize, per_text: usize) {
    let Some(tok) = common::load(name) else {
        return;
    };
    let fast = Coverer::new(&tok).unwrap();
    let slow = Coverer::new(&tok).unwrap().reference();
    let mut n = 0;
    for (ti, text) in common::texts().iter().enumerate().step_by(7).take(texts) {
        let segs = tok.segments(text);
        let [NormSegment::Text(norm)] = &segs[..] else {
            continue;
        };
        for p in positions(norm.len().min(160), ti, per_text) {
            let prefix = &norm.as_bytes()[..p];
            assert_eq!(
                fast.cover_normalized(prefix).unwrap(),
                slow.cover_normalized(prefix).unwrap(),
                "{name}: prefix {:?}",
                String::from_utf8_lossy(prefix)
            );
            n += 1;
        }
    }
    eprintln!("{name}: fast path agrees on {n} prefixes");
}

#[test]
fn fast_paths_agree() {
    for name in common::REAL {
        fast_matches_reference(name, 60, 3);
    }
}
