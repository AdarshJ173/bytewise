//! Brute-force oracle for covers on small synthetic tokenizers.
//!
//! We enumerate every raw string over a tiny alphabet up to a length bound,
//! encode it, and collect, for every byte prefix `p` of its normalized form,
//! the minimal covering prefix of its encoding. That is the true cover of `p`
//! (restricted to the enumerated strings). The engine's cover must contain it
//! (soundness), and for prefixes far enough from the length bound the two
//! must be equal (exactness), up to the reported over-approximation.

use bytewise::bytelevel::encode_bytes;
use bytewise::cover::{minimal_covering_prefix, Coverer};
use bytewise::pretokenizer::GPT2_PATTERN;
use bytewise::tokenizer::{NormSegment, Tokenizer};
use bytewise::TokenId;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Random text over `alphabet`.
fn corpus(rng: &mut Rng, alphabet: &[char], n: usize) -> String {
    (0..n)
        .map(|_| alphabet[rng.below(alphabet.len())])
        .collect()
}

/// Learns `k` BPE merges over `words` (each a sequence of symbols).
fn train_bpe(mut words: Vec<Vec<String>>, k: usize) -> Vec<(String, String)> {
    let mut merges = Vec::new();
    for _ in 0..k {
        let mut counts: HashMap<(String, String), usize> = HashMap::new();
        for w in &words {
            for p in w.windows(2) {
                *counts.entry((p[0].clone(), p[1].clone())).or_default() += 1;
            }
        }
        let Some(best) = counts
            .into_iter()
            .max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0)))
        else {
            break;
        };
        let (a, b) = best.0;
        for w in words.iter_mut() {
            let mut out = Vec::with_capacity(w.len());
            let mut i = 0;
            while i < w.len() {
                if i + 1 < w.len() && w[i] == a && w[i + 1] == b {
                    out.push(format!("{a}{b}"));
                    i += 2;
                } else {
                    out.push(w[i].clone());
                    i += 1;
                }
            }
            *w = out;
        }
        merges.push((a, b));
    }
    merges
}

fn byte_level_bpe(seed: u64, pattern: Option<&str>, nmerges: usize, ignore_merges: bool) -> Value {
    let mut rng = Rng(seed);
    let text = corpus(&mut rng, &['a', 'b', ' ', 'é'], 3000);
    let words: Vec<Vec<String>> = text
        .split_inclusive(' ')
        .map(|w| w.bytes().map(|b| encode_bytes(&[b])).collect())
        .collect();
    let merges = train_bpe(words, nmerges);
    let mut vocab: BTreeMap<String, usize> = BTreeMap::new();
    for b in 0..=255u8 {
        let n = vocab.len();
        vocab.entry(encode_bytes(&[b])).or_insert(n);
    }
    for (a, b) in &merges {
        let n = vocab.len();
        vocab.entry(format!("{a}{b}")).or_insert(n);
    }
    let pre = match pattern {
        None => json!({"type": "ByteLevel", "add_prefix_space": false, "use_regex": true}),
        Some(p) => json!({"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": p}, "behavior": "Isolated", "invert": false},
            {"type": "ByteLevel", "add_prefix_space": false, "use_regex": false}
        ]}),
    };
    json!({
        "normalizer": null,
        "pre_tokenizer": pre,
        "added_tokens": [],
        "post_processor": null,
        "model": {
            "type": "BPE", "vocab": vocab, "ignore_merges": ignore_merges,
            "merges": merges.iter().map(|(a, b)| format!("{a} {b}")).collect::<Vec<_>>(),
        }
    })
}

/// SentencePiece-style BPE: `▁` for spaces, no pretokenizer, byte fallback;
/// `é` is left out of the vocabulary so it falls back to bytes.
fn sp_bpe(seed: u64, nmerges: usize) -> Value {
    let mut rng = Rng(seed);
    let text = corpus(&mut rng, &['a', 'b', 'c', '▁'], 3000);
    let words: Vec<Vec<String>> = text
        .split_inclusive('▁')
        .map(|w| w.chars().map(String::from).collect())
        .collect();
    let merges = train_bpe(words, nmerges);
    let mut vocab: BTreeMap<String, usize> = BTreeMap::new();
    for b in 0..=255u8 {
        vocab.insert(format!("<0x{b:02X}>"), b as usize);
    }
    for c in ["a", "b", "c", "▁"] {
        let n = vocab.len();
        vocab.insert(c.to_string(), n);
    }
    for (a, b) in &merges {
        let n = vocab.len();
        vocab.entry(format!("{a}{b}")).or_insert(n);
    }
    json!({
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Prepend", "prepend": "▁"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
        ]},
        "pre_tokenizer": null,
        "added_tokens": [],
        "post_processor": null,
        "model": {
            "type": "BPE", "vocab": vocab, "byte_fallback": true, "fuse_unk": true,
            "merges": merges.iter().map(|(a, b)| format!("{a} {b}")).collect::<Vec<_>>(),
        }
    })
}

/// Unigram with random pieces and scores, Metaspace pretokenizer, byte
/// fallback (`é` is not a piece).
fn unigram(seed: u64, npieces: usize, split: bool) -> Value {
    let mut rng = Rng(seed);
    let mut pieces: BTreeSet<String> = BTreeSet::new();
    while pieces.len() < npieces {
        let len = 2 + rng.below(4);
        pieces.insert(corpus(&mut rng, &['a', 'b', '▁'], len));
    }
    let mut vocab = vec![json!(["<unk>", 0.0])];
    for b in 0..=255u8 {
        vocab.push(json!([format!("<0x{b:02X}>"), 0.0]));
    }
    for c in ["a", "b", "▁"] {
        vocab.push(json!([c, -3.0 - rng.below(100) as f64 / 50.0]));
    }
    for p in pieces {
        // Quantized scores make ties (and HF tie-breaking) common.
        vocab.push(json!([p, -2.0 - rng.below(8) as f64 / 2.0]));
    }
    json!({
        "normalizer": null,
        "pre_tokenizer": {"type": "Metaspace", "replacement": "▁", "prepend_scheme": "always", "split": split},
        "added_tokens": [],
        "post_processor": null,
        "model": {"type": "Unigram", "unk_id": 0, "vocab": vocab, "byte_fallback": true}
    })
}

/// All strings over `alphabet` with at most `max_len` chars.
fn all_strings(alphabet: &[char], max_len: usize) -> Vec<String> {
    let mut out = vec![String::new()];
    let mut frontier = vec![String::new()];
    for _ in 0..max_len {
        let mut next = Vec::new();
        for s in &frontier {
            for &c in alphabet {
                let mut t = s.clone();
                t.push(c);
                next.push(t);
            }
        }
        out.extend(next.iter().cloned());
        frontier = next;
    }
    out
}

/// Whether some string realizes `leaf` as the minimal covering prefix of
/// prefix `p`: tries the leaf's own text, completed to a char boundary and
/// extended by up to three alphabet chars. Strings longer than the
/// enumeration bound are how true leaves escape the brute force.
fn has_witness(
    tok: &Tokenizer,
    p: &[u8],
    leaf: &[TokenId],
    alphabet: &[char],
    raw_of: fn(&str) -> Option<String>,
) -> bool {
    let text = tok.vocab().decode(leaf);
    let cut = (0..=text.len())
        .rev()
        .find(|&k| std::str::from_utf8(&text[..k]).is_ok())
        .unwrap();
    for w in all_strings(alphabet, 3) {
        let mut cand = text[..cut].to_vec();
        cand.extend_from_slice(w.as_bytes());
        if !cand.starts_with(&text) {
            continue;
        }
        let Some(raw) = raw_of(std::str::from_utf8(&cand).unwrap()) else {
            continue;
        };
        if tok.normalize(&raw).as_bytes() != &cand[..] {
            continue;
        }
        let ids = tok.encode(&raw);
        if minimal_covering_prefix(tok, &ids, p.len()) == Some(leaf) {
            return true;
        }
    }
    false
}

/// Raw text for normalized text, when there is no normalizer.
fn identity(s: &str) -> Option<String> {
    Some(s.to_string())
}

/// Raw text for SentencePiece-normalized text (`▁` prepended, spaces as `▁`).
fn from_metaspace(s: &str) -> Option<String> {
    Some(s.strip_prefix('▁')?.replace('▁', " "))
}

struct Report {
    prefixes: usize,
    exact_checked: usize,
    extra_leaves: usize,
    true_leaves: usize,
}

/// Checks covers of every prefix against the brute-force truth. Prefixes
/// reachable from raw strings of at most `max_len - slack` chars are checked
/// for exactness too.
fn run(
    name: &str,
    cfg: &Value,
    alphabet: &[char],
    max_len: usize,
    slack: usize,
    raw_of: fn(&str) -> Option<String>,
) -> Report {
    let tok = Tokenizer::from_json(cfg).unwrap_or_else(|e| panic!("{name}: {e}"));
    let cov = Coverer::new(&tok).unwrap();
    let slow = Coverer::new(&tok).unwrap().reference();
    // prefix bytes -> (true leaves, shortest raw length reaching it)
    let mut truth: HashMap<Vec<u8>, (BTreeSet<Vec<TokenId>>, usize)> = HashMap::new();
    for s in all_strings(alphabet, max_len) {
        let segs = tok.segments(&s);
        let norm = match &segs[..] {
            [] => String::new(),
            [NormSegment::Text(t)] => t.clone(),
            _ => panic!("{name}: unexpected segments for {s:?}"),
        };
        let ids = tok.encode(&s);
        assert_eq!(
            tok.vocab().decode(&ids),
            norm.as_bytes(),
            "{name}: surfaces of {s:?}"
        );
        let chars = s.chars().count();
        for p in 0..=norm.len() {
            let leaf = minimal_covering_prefix(&tok, &ids, p).unwrap().to_vec();
            let e = truth
                .entry(norm.as_bytes()[..p].to_vec())
                .or_insert((BTreeSet::new(), usize::MAX));
            e.0.insert(leaf);
            e.1 = e.1.min(chars);
        }
    }
    let mut rep = Report {
        prefixes: 0,
        exact_checked: 0,
        extra_leaves: 0,
        true_leaves: 0,
    };
    let mut keys: Vec<_> = truth.keys().cloned().collect();
    keys.sort();
    for p in keys {
        let (want, shortest) = &truth[&p];
        let cover = cov.cover_normalized(&p).unwrap();
        assert_eq!(cover, slow.cover_normalized(&p).unwrap(), "{name}: fast path differs");
        let got: BTreeSet<Vec<TokenId>> = cover.sequences().collect();
        for w in want {
            assert!(
                got.contains(w),
                "{name}: prefix {:?}: true leaf {:?} missing\n  got  {:?}\n  want {:?}",
                String::from_utf8_lossy(&p),
                tok.vocab().decode(w),
                got,
                want
            );
        }
        rep.prefixes += 1;
        // Over the full Unicode alphabet a prefix ending inside a character
        // has continuations the tiny alphabet lacks; check those for
        // soundness only.
        if *shortest + slack <= max_len && std::str::from_utf8(&p).is_ok() {
            rep.exact_checked += 1;
            rep.true_leaves += want.len();
            for extra in got.difference(want) {
                if !has_witness(&tok, &p, extra, alphabet, raw_of) {
                    if rep.extra_leaves < 3 {
                        let show = |l: &Vec<TokenId>| {
                            l.iter()
                                .map(|&t| {
                                    String::from_utf8_lossy(tok.vocab().surface(t)).into_owned()
                                })
                                .collect::<Vec<_>>()
                        };
                        eprintln!(
                            "{name}: extra leaf for {:?}: {:?}; true: {:?}",
                            String::from_utf8_lossy(&p),
                            show(extra),
                            want.iter().map(show).collect::<Vec<_>>()
                        );
                    }
                    rep.extra_leaves += 1;
                }
            }
        }
    }
    eprintln!(
        "{name}: {} prefixes sound; {} checked for exactness: {} true leaves, {} extra",
        rep.prefixes, rep.exact_checked, rep.true_leaves, rep.extra_leaves
    );
    rep
}

#[test]
fn byte_level_bpe_gpt2_regex_is_exact() {
    for seed in 1..4 {
        let cfg = byte_level_bpe(seed, None, 40, false);
        let r = run(
            &format!("bl-bpe/gpt2/{seed}"),
            &cfg,
            &['a', 'b', ' ', 'é'],
            7,
            4,
            identity,
        );
        assert_eq!(r.extra_leaves, 0);
    }
}

#[test]
fn byte_level_bpe_no_split_is_exact() {
    for seed in 1..4 {
        let cfg = byte_level_bpe(seed, Some("$^"), 40, false);
        let r = run(
            &format!("bl-bpe/nosplit/{seed}"),
            &cfg,
            &['a', 'b', ' ', 'é'],
            7,
            4,
            identity,
        );
        assert_eq!(r.extra_leaves, 0);
    }
}

#[test]
fn byte_level_bpe_ignore_merges_is_exact() {
    for seed in 1..4 {
        let cfg = byte_level_bpe(seed, Some(r" ?\p{L}+|\s+(?!\S)|\s+"), 40, true);
        let r = run(
            &format!("bl-bpe/ignore-merges/{seed}"),
            &cfg,
            &['a', 'b', ' ', 'é'],
            7,
            4,
            identity,
        );
        assert_eq!(r.extra_leaves, 0);
    }
}

#[test]
fn sentencepiece_bpe_byte_fallback_is_exact() {
    for seed in 1..4 {
        let cfg = sp_bpe(seed, 30);
        let r = run(
            &format!("sp-bpe/{seed}"),
            &cfg,
            &['a', 'b', 'c', ' ', 'é'],
            7,
            4,
            from_metaspace,
        );
        assert_eq!(r.extra_leaves, 0);
    }
}

#[test]
fn unigram_metaspace_is_exact() {
    for seed in 1..4 {
        let cfg = unigram(seed, 25, true);
        let r = run(
            &format!("unigram/split/{seed}"),
            &cfg,
            &['a', 'b', ' ', 'é'],
            7,
            4,
            from_metaspace,
        );
        assert_eq!(r.extra_leaves, 0);
    }
}

#[test]
fn unigram_no_split_is_exact() {
    for seed in 1..4 {
        let cfg = unigram(seed, 25, false);
        let r = run(
            &format!("unigram/nosplit/{seed}"),
            &cfg,
            &['a', 'b', ' ', 'é'],
            7,
            4,
            from_metaspace,
        );
        assert_eq!(r.extra_leaves, 0);
    }
}

#[test]
fn gpt2_pattern_compiles() {
    assert!(bytewise::regex::Regex::new(GPT2_PATTERN).is_ok());
}
