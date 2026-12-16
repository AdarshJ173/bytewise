//! Encoding parity with HuggingFace `tokenizers` on real tokenizers.
//!
//! Reference ids come from `tools/gen_encode_fixture.py`. Tokenizer files are
//! fetched by `tools/fetch_tokenizers.py` into `$BYTEWISE_TOKCACHE` (default
//! `data/tokenizers`); tests for missing files are skipped with a note.

mod common;

use bytewise::tokenizer::NormSegment;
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
        // contains an unknown token (which is lossy by definition) or an added
        // token: DeepSeek Coder adds tokens such as "ü" whose byte-level
        // surface is a different byte (0xFC), so they cannot round-trip.
        let ids = tok.encode(text);
        let plain = matches!(&tok.segments(text)[..], [] | [NormSegment::Text(_)]);
        if plain && !ids.iter().any(|&i| tok.vocab().is_special(i)) {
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

#[test]
fn pythia() {
    check("pythia");
}

#[test]
fn olmo2() {
    check("olmo2");
}

#[test]
fn starcoder2() {
    check("starcoder2");
}

#[test]
fn deepseek_coder() {
    check("deepseek_coder");
}

#[test]
fn granite3() {
    check("granite3");
}

#[test]
fn phi3() {
    check("phi3");
}

#[test]
fn phi2() {
    check("phi2");
}

#[test]
fn mistral() {
    check("mistral");
}

#[test]
fn stablelm2() {
    check("stablelm2");
}

#[test]
fn falcon() {
    check("falcon");
}

#[test]
fn gemma2() {
    check("gemma2");
}

#[test]
fn gemma3() {
    check("gemma3");
}

#[test]
fn deepseek_v3() {
    check("deepseek_v3");
}

#[test]
fn mistral_nemo() {
    check("mistral_nemo");
}

/// GPT-2's `tokenizer.json` on the Hub has no `model.type`; it loads as BPE
/// and encodes like the typed copy.
#[test]
fn model_type_is_inferred() {
    let Some(tok) = common::load("gpt2") else {
        return;
    };
    let path = common::tokcache().join("gpt2.json");
    let Ok(src) = std::fs::read_to_string(&path) else {
        return;
    };
    let mut v: serde_json::Value = serde_json::from_str(&src).unwrap();
    v["model"].as_object_mut().unwrap().remove("type");
    let untyped = bytewise::tokenizer::Tokenizer::from_json(&v).unwrap();
    for s in ["Hello world", "naïve café 123", "  spaces\n"] {
        assert_eq!(untyped.encode(s), tok.encode(s), "{s}");
    }
}
