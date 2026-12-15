//! Differential and soundness tests for the pretokenizer regex engine.
//!
//! The fixture was produced by `tools/gen_regex_fixture.py` with Python's
//! `regex` module, which shares Oniguruma's leftmost-first semantics.

use bytewise::regex::{MatchEnd, Regex};
use std::collections::HashMap;

struct Case {
    regex: String,
    text: String,
    pieces: Vec<String>,
}

fn load() -> Vec<Case> {
    let src = include_str!("fixtures/regex_split.jsonl");
    src.lines()
        .map(|l| {
            let v: serde_json::Value = serde_json::from_str(l).unwrap();
            Case {
                regex: v["regex"].as_str().unwrap().to_string(),
                text: v["text"].as_str().unwrap().to_string(),
                pieces: v["pieces"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|p| p.as_str().unwrap().to_string())
                    .collect(),
            }
        })
        .collect()
}

fn compiled(cache: &mut HashMap<String, Regex>, p: &str) -> Regex {
    cache
        .entry(p.to_string())
        .or_insert_with(|| Regex::new(p).unwrap())
        .clone()
}

#[test]
fn full_text_splits_match_reference() {
    let mut cache = HashMap::new();
    let cases = load();
    assert!(cases.len() >= 1000);
    for c in &cases {
        let re = compiled(&mut cache, &c.regex);
        let t: Vec<char> = c.text.chars().collect();
        let mut got = Vec::new();
        let mut pos = 0;
        while pos < t.len() {
            match re.match_full(&t, pos) {
                Some(e) if e > pos => {
                    got.push(t[pos..e].iter().collect::<String>());
                    pos = e;
                }
                _ => {
                    got.push(t[pos].to_string());
                    pos += 1;
                }
            }
        }
        assert_eq!(got, c.pieces, "pattern {:?} text {:?}", c.regex, c.text);
    }
}

/// Soundness of streaming mode: for every prefix of the text, the set of
/// possible match ends reported with `eof = false` must contain what actually
/// happens once the full text is known.
#[test]
fn streaming_outcomes_contain_the_truth() {
    let mut cache = HashMap::new();
    for c in &load() {
        let re = compiled(&mut cache, &c.regex);
        let t: Vec<char> = c.text.chars().collect();
        let mut start = 0;
        for piece in &c.pieces {
            let len = piece.chars().count();
            let end = start + len;
            let matched = re.match_full(&t, start) == Some(end);
            if matched {
                for m in start + 1..=t.len() {
                    let possible = re.match_at(&t[..m], start, false);
                    let truth = if end <= m {
                        MatchEnd::At(end)
                    } else {
                        MatchEnd::Beyond
                    };
                    assert!(
                        possible.contains(&truth),
                        "pattern {:?} text {:?} prefix {:?}: {truth:?} not in {possible:?}",
                        c.regex,
                        c.text,
                        t[..m].iter().collect::<String>()
                    );
                }
            }
            start = end;
        }
    }
}
