//! `Tokenizer::prompt_prefixes` against brute force on real tokenizers: for
//! a raw prompt `s` and continuations `x`, `normalize(s·x)` must start with
//! exactly one alternative when the result is flagged exact, and with at most
//! one otherwise.

mod common;

use bytewise::tokenizer::Tokenizer;
use unicode_normalization::UnicodeNormalization;

const ALPHABET: [&str; 14] = [
    "a", "e", " ", "\u{301}", "\u{323}", "\u{1100}", "\u{1161}", "\u{11A8}", "é", "가", "\n", "数",
    "Σ", "ﬁ",
];

fn strings(max: usize) -> Vec<String> {
    let mut all = vec![String::new()];
    let mut frontier = vec![String::new()];
    for _ in 0..max {
        let next: Vec<String> = frontier
            .iter()
            .flat_map(|s| ALPHABET.iter().map(move |c| format!("{s}{c}")))
            .collect();
        all.extend(next.iter().cloned());
        frontier = next;
    }
    all
}

/// Checks the partition property; returns how many prompts were exact.
fn check(name: &str, tok: &Tokenizer) -> usize {
    let prompts: Vec<String> = strings(2)
        .into_iter()
        .flat_map(|s| [format!("The cafe{s}"), format!("한{s}"), s])
        .collect();
    let conts = strings(2);
    let mut exact = 0;
    for s in &prompts {
        let a = tok.prompt_prefixes(s);
        exact += a.exact as usize;
        for (i, p) in a.alternatives.iter().enumerate() {
            for (j, q) in a.alternatives.iter().enumerate() {
                assert!(
                    i == j || !q.starts_with(p.as_str()),
                    "{name} {s:?}: not prefix-free"
                );
            }
        }
        for x in &conts {
            let t = tok.normalize(&format!("{s}{x}"));
            let hits = a
                .alternatives
                .iter()
                .filter(|p| t.starts_with(p.as_str()))
                .count();
            if a.exact {
                assert_eq!(hits, 1, "{name}: {s:?} + {x:?} -> {t:?}");
            } else {
                assert!(hits <= 1, "{name}: {s:?} + {x:?} -> {t:?}");
            }
        }
    }
    eprintln!("{name}: {exact} of {} prompts exact", prompts.len());
    exact
}

#[test]
fn nfc_tokenizers_partition() {
    for name in ["qwen25", "pythia"] {
        let Some(tok) = common::load(name) else {
            continue;
        };
        let exact = check(name, &tok);
        assert!(exact > 0);
        let a = tok.prompt_prefixes("The cafe");
        assert!(a.exact);
        assert!(a.alternatives.len() > 10, "{:?}", a.alternatives);
        assert!(a.alternatives.contains(&tok.normalize("The café")));
    }
}

#[test]
fn other_normalizers_partition() {
    for name in ["gpt2", "llama2", "llama3", "xglm", "phi3", "bloom"] {
        let Some(tok) = common::load(name) else {
            continue;
        };
        check(name, &tok);
        // Normalizers without composition never have more than one alternative.
        assert_eq!(tok.prompt_prefixes("The cafe").alternatives.len(), 1);
    }
}

#[test]
fn nfd_input_hits_the_boundary() {
    let Some(tok) = common::load("qwen25") else {
        return;
    };
    let text: String = "Café 한국어".nfd().collect();
    let mut affected = 0;
    for (i, _) in text.char_indices().skip(1) {
        let a = tok.prompt_prefixes(&text[..i]);
        let naive = tok.normalize(&text[..i]);
        if !tok.normalize(&text).starts_with(&naive) {
            affected += 1;
            // The naive prefix is wrong, but one alternative is right.
            assert!(a
                .alternatives
                .iter()
                .any(|p| tok.normalize(&text).starts_with(p.as_str())));
        }
    }
    assert!(affected >= 4, "{affected}");
}
