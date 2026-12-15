//! Shared helpers for integration tests.
#![allow(dead_code)]

pub mod synth;

use bytewise::tokenizer::Tokenizer;
use std::path::PathBuf;

/// Directory holding real `tokenizer.json` files (see `tools/fetch_tokenizers.py`).
pub fn tokcache() -> PathBuf {
    match std::env::var("BYTEWISE_TOKCACHE") {
        Ok(p) => PathBuf::from(p),
        Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/tokenizers"),
    }
}

/// Loads a cached tokenizer, or `None` (with a note) when it is missing.
pub fn load(name: &str) -> Option<Tokenizer> {
    let path = tokcache().join(format!("{name}.json"));
    if !path.exists() {
        eprintln!(
            "skipping {name}: {} not found (run tools/fetch_tokenizers.py)",
            path.display()
        );
        return None;
    }
    Some(Tokenizer::from_file(&path).unwrap())
}

/// The multilingual text fixture.
pub fn texts() -> Vec<String> {
    include_str!("../fixtures/multilingual.jsonl")
        .lines()
        .map(|l| serde_json::from_str::<String>(l).unwrap())
        .collect()
}

/// Names of all real tokenizers used in tests.
pub const REAL: &[&str] = &[
    "gpt2",
    "llama2",
    "llama3",
    "qwen3",
    "unigram_t5fixture",
    "unigram_spiece30k",
];
