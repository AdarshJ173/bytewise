//! Small synthetic tokenizers (as `tokenizer.json` values) for oracle tests.

use bytewise::bytelevel::encode_bytes;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Xorshift generator.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Random text over `alphabet`.
pub fn corpus(rng: &mut Rng, alphabet: &[char], n: usize) -> String {
    (0..n)
        .map(|_| alphabet[rng.below(alphabet.len())])
        .collect()
}

/// Learns `k` BPE merges over `words` (each a sequence of symbols).
pub fn train_bpe(mut words: Vec<Vec<String>>, k: usize) -> Vec<(String, String)> {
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

pub fn byte_level_bpe(
    seed: u64,
    pattern: Option<&str>,
    nmerges: usize,
    ignore_merges: bool,
) -> Value {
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
pub fn sp_bpe(seed: u64, nmerges: usize) -> Value {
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
pub fn unigram(seed: u64, npieces: usize, split: bool) -> Value {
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
