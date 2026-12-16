//! `Tokenizer::audit` on real tokenizers: known missing bytes, lossy round
//! trips and normalizer classes.

mod common;

use bytewise::audit::Boundary;

#[test]
fn missing_bytes() {
    if let Some(t) = common::load("falcon") {
        let a = t.audit();
        // 15 bytes of valid UTF-8 (controls and the 0xF2 lead byte) plus 13
        // that never occur in UTF-8.
        assert_eq!(a.unproducible_utf8.len(), 15, "{:?}", a.unproducible_utf8);
        assert!(a.unproducible_utf8.contains(&0x0B));
        assert_eq!(a.unproducible_invalid.len(), 13);
        assert!(a.lossy.iter().any(|(w, _)| w.contains('\u{3}')));
    }
    if let Some(t) = common::load("bloom") {
        assert_eq!(t.audit().unproducible_utf8, vec![0x0B]);
    }
    for name in ["gpt2", "llama3", "qwen25", "llama2"] {
        if let Some(t) = common::load(name) {
            assert!(t.audit().unproducible_utf8.is_empty(), "{name}");
        }
    }
}

#[test]
fn added_tokens_that_do_not_round_trip() {
    // DeepSeek Coder's non-special added tokens for Latin-1 letters ("ù",
    // "ú", ...) have byte-level surfaces that are not their UTF-8 bytes, so
    // text containing them does not survive encode then decode (HuggingFace
    // `tokenizers` decodes "Yorùbá" as "Yor\u{FFFD}bá" as well).
    let Some(t) = common::load("deepseek_coder") else {
        return;
    };
    let a = t.audit();
    assert!(a.textual_added.iter().any(|c| c == "ù"));
    assert!(a
        .lossy
        .iter()
        .any(|(w, d)| w.contains("Yorùbá") && d.contains('\u{FFFD}')));
}

#[test]
fn normalizer_classes() {
    let cases = [
        ("qwen25", Boundary::Nfc),
        ("pythia", Boundary::Nfc),
        ("llama2", Boundary::Stable),
        ("gpt2", Boundary::Stable),
        ("xglm", Boundary::Unstable),
    ];
    for (name, want) in cases {
        if let Some(t) = common::load(name) {
            assert_eq!(t.audit().boundary, want, "{name}");
        }
    }
    // XGLM cannot encode decomposed Hangul or emoji.
    if let Some(t) = common::load("xglm") {
        let a = t.audit();
        assert!(a.lossy.iter().any(|(w, _)| w.contains('🤗')));
        assert!(a.normalized.iter().any(|(i, _)| i.contains('ﬁ')));
    }
}

#[test]
fn unknown_letters() {
    // Agrees with HF `tokenizers`: the same characters encode to <unk>.
    if let Some(t) = common::load("xglm") {
        let a = t.audit();
        assert_eq!(a.unknown_alnum, 139_710);
        assert_eq!(a.unknown_examples[0], 'Ċ');
    }
    for name in ["gpt2", "llama2", "gemma2", "phi3", "qwen25"] {
        if let Some(t) = common::load(name) {
            assert_eq!(t.audit().unknown_alnum, 0, "{name}");
        }
    }
}
