//! Encoding parity with HuggingFace `tokenizers` on real tokenizers.
//!
//! Reference ids come from `tools/gen_encode_fixture.py`. Tokenizer files are
//! fetched by `tools/fetch_tokenizers.py` into `$BYTEWISE_TOKCACHE` (default
//! `data/tokenizers`); tests for missing files are skipped with a note.

mod common;

use std::path::PathBuf;

fn check(name: &str) {
    let Some(tok) = common::load(name) else {
        return;
    };
    let expected_src = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join(format!("tests/fixtures/encode/{name}.jsonl")),
    )
    .unwrap();
    let texts = common::texts();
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
            assert_eq!(
                tok.vocab().decode(&ids),
                norm.as_bytes(),
                "{name}: {text:?}"
            );
        }
    }
    for (t, e, g) in failures.iter().take(5) {
        eprintln!("{name}: {t:?}\n  expected {e:?}\n  got      {g:?}");
    }
    assert!(
        failures.is_empty(),
        "{name}: {}/{} mismatches",
        failures.len(),
        texts.len()
    );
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

#[test]
fn xglm() {
    check("xglm");
}

#[test]
fn qwen25() {
    check("qwen25");
}

#[test]
fn bloom() {
    check("bloom");
}

#[test]
fn smollm2() {
    check("smollm2");
}
