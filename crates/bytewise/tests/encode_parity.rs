//! Encoding parity with HuggingFace `tokenizers` on real tokenizers.
//!
//! Reference ids come from `tools/gen_encode_fixture.py`. Tokenizer files are
//! fetched by `tools/fetch_tokenizers.py` into `$BYTEWISE_TOKCACHE` (default
//! `data/tokenizers`); tests for missing files are skipped with a note.

use bytewise::tokenizer::Tokenizer;
use std::path::PathBuf;

pub fn tokcache() -> PathBuf {
    match std::env::var("BYTEWISE_TOKCACHE") {
        Ok(p) => PathBuf::from(p),
        Err(_) => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/tokenizers"),
    }
}

fn texts() -> Vec<String> {
    include_str!("fixtures/multilingual.jsonl")
        .lines()
        .map(|l| serde_json::from_str::<String>(l).unwrap())
        .collect()
}

fn check(name: &str) {
    let path = tokcache().join(format!("{name}.json"));
    if !path.exists() {
        eprintln!("skipping {name}: {} not found (run tools/fetch_tokenizers.py)", path.display());
        return;
    }
    let tok = Tokenizer::from_file(&path).unwrap();
    let expected_src =
        std::fs::read_to_string(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
            "tests/fixtures/encode/{name}.jsonl"
        )))
        .unwrap();
    let texts = texts();
    let mut failures = Vec::new();
    for (text, line) in texts.iter().zip(expected_src.lines()) {
        let expected: Vec<u32> = serde_json::from_str(line).unwrap();
        let got = tok.encode(text);
        if got != expected {
            failures.push((text.clone(), expected, got));
        }
        // Surfaces must reassemble the normalized text, unless the encoding
        // contains an unknown token (which is lossy by definition).
        let ids = tok.encode(text);
        if !ids.iter().any(|&i| tok.vocab().is_special(i)) {
            let norm = tok.normalize(text);
            assert_eq!(tok.vocab().decode(&ids), norm.as_bytes(), "{name}: {text:?}");
        }
    }
    for (t, e, g) in failures.iter().take(5) {
        eprintln!("{name}: {t:?}\n  expected {e:?}\n  got      {g:?}");
    }
    assert!(failures.is_empty(), "{name}: {}/{} mismatches", failures.len(), texts.len());
}

#[test]
fn gpt2() {
    check("gpt2");
}

#[test]
fn llama2() {
    check("llama2");
}

#[test]
fn llama3() {
    check("llama3");
}

#[test]
fn qwen3() {
    check("qwen3");
}

#[test]
fn unigram_t5fixture() {
    check("unigram_t5fixture");
}

#[test]
fn unigram_spiece30k() {
    check("unigram_spiece30k");
}
