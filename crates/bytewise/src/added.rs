//! Added tokens: strings that HuggingFace tokenizers cut out of the text
//! *before* normalization (or right after it, for `normalized: true` tokens)
//! and map directly to an id.
//!
//! Matching is leftmost-longest. `lstrip`/`rstrip` let the token absorb
//! adjacent whitespace and `single_word` requires word boundaries around it.
//! Every segment between matches goes through the full pipeline separately,
//! which is why, for example, a SentencePiece tokenizer prepends `▁` to the
//! text that follows an added `(`.

use crate::trie::ByteTrie;
use crate::TokenId;

/// One added token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddedToken {
    /// Token id.
    pub id: TokenId,
    /// Literal content.
    pub content: String,
    /// Control token (BOS, EOS, ...).
    pub special: bool,
    /// Matched on normalized text instead of raw text.
    pub normalized: bool,
    /// Absorb whitespace on the left.
    pub lstrip: bool,
    /// Absorb whitespace on the right.
    pub rstrip: bool,
    /// Match only as a whole word.
    pub single_word: bool,
}

/// A segment of text produced by splitting on added tokens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Segment {
    /// Ordinary text (byte range).
    Text(std::ops::Range<usize>),
    /// An added token occupying this byte range.
    Added(TokenId, std::ops::Range<usize>),
}

/// A set of added tokens of one kind (raw or normalized matching).
#[derive(Clone, Debug, Default)]
pub struct AddedVocab {
    tokens: Vec<AddedToken>,
    trie: ByteTrie,
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

impl AddedVocab {
    /// Builds a matcher from tokens.
    pub fn new(tokens: Vec<AddedToken>) -> Self {
        let trie = ByteTrie::from_tokens(
            tokens
                .iter()
                .enumerate()
                .map(|(i, t)| (t.content.as_bytes(), i as TokenId)),
        );
        Self { tokens, trie }
    }

    /// Whether there is nothing to match.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// The tokens.
    pub fn tokens(&self) -> &[AddedToken] {
        &self.tokens
    }

    /// Finds the longest token matching at byte `pos` that satisfies its
    /// word-boundary constraint; returns (token index, end).
    fn longest_at(&self, s: &str, pos: usize) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize)> = None;
        self.trie.prefixes_of(&s.as_bytes()[pos..], |len, idx| {
            let end = pos + len;
            let tok = &self.tokens[idx as usize];
            if tok.single_word {
                let before = s[..pos].chars().next_back();
                let after = s[end..].chars().next();
                let first = tok.content.chars().next();
                let last = tok.content.chars().next_back();
                if before.is_some_and(is_word_char) && first.is_some_and(is_word_char) {
                    return;
                }
                if after.is_some_and(is_word_char) && last.is_some_and(is_word_char) {
                    return;
                }
            }
            if best.map_or(true, |(_, e)| end > e) {
                best = Some((idx as usize, end));
            }
        });
        best
    }

    /// Splits `s` into text segments and added tokens.
    pub fn split(&self, s: &str) -> Vec<Segment> {
        if self.tokens.is_empty() {
            return if s.is_empty() {
                vec![]
            } else {
                vec![Segment::Text(0..s.len())]
            };
        }
        // Leftmost-longest non-overlapping matches.
        let mut matches: Vec<(usize, usize, usize)> = Vec::new();
        let mut pos = 0;
        while pos < s.len() {
            if !s.is_char_boundary(pos) {
                pos += 1;
                continue;
            }
            match self.longest_at(s, pos) {
                Some((idx, end)) => {
                    matches.push((idx, pos, end));
                    pos = end;
                }
                None => pos += 1,
            }
        }
        let mut out = Vec::new();
        let mut text_start = 0;
        for (idx, mut a, mut b) in matches {
            let tok = &self.tokens[idx];
            if tok.lstrip {
                a = s[text_start..a].trim_end().len() + text_start;
            }
            if tok.rstrip {
                b += s[b..].len() - s[b..].trim_start().len();
            }
            if a > text_start {
                out.push(Segment::Text(text_start..a));
            }
            out.push(Segment::Added(tok.id, a..b));
            text_start = b;
        }
        if text_start < s.len() {
            out.push(Segment::Text(text_start..s.len()));
        }
        out
    }

    /// Parses the `added_tokens` array of a `tokenizer.json`.
    pub fn parse_json(v: &serde_json::Value) -> Vec<AddedToken> {
        v.as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|t| {
                        Some(AddedToken {
                            id: t["id"].as_u64()? as TokenId,
                            content: t["content"].as_str()?.to_string(),
                            special: t["special"].as_bool().unwrap_or(false),
                            normalized: t["normalized"].as_bool().unwrap_or(false),
                            lstrip: t["lstrip"].as_bool().unwrap_or(false),
                            rstrip: t["rstrip"].as_bool().unwrap_or(false),
                            single_word: t["single_word"].as_bool().unwrap_or(false),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(id: TokenId, c: &str) -> AddedToken {
        AddedToken {
            id,
            content: c.into(),
            special: false,
            normalized: false,
            lstrip: false,
            rstrip: false,
            single_word: false,
        }
    }

    #[test]
    fn leftmost_longest() {
        let v = AddedVocab::new(vec![tok(1, "<a>"), tok(2, "<a><b>"), tok(3, "(")]);
        assert_eq!(
            v.split("x<a><b>y(z"),
            vec![
                Segment::Text(0..1),
                Segment::Added(2, 1..7),
                Segment::Text(7..8),
                Segment::Added(3, 8..9),
                Segment::Text(9..10)
            ]
        );
    }

    #[test]
    fn strip_and_single_word() {
        let mut t = tok(1, "<m>");
        t.lstrip = true;
        t.rstrip = true;
        let v = AddedVocab::new(vec![t]);
        assert_eq!(
            v.split("a  <m>  b"),
            vec![
                Segment::Text(0..1),
                Segment::Added(1, 1..8),
                Segment::Text(8..9)
            ]
        );
        let mut w = tok(2, "ab");
        w.single_word = true;
        let v = AddedVocab::new(vec![w]);
        assert_eq!(
            v.split("ab cab"),
            vec![Segment::Added(2, 0..2), Segment::Text(2..6)]
        );
    }
}
