//! Pretokenizers: split normalized text into pieces that BPE/Unigram encode
//! independently.
//!
//! A HuggingFace pretokenizer can both *transform* text (Metaspace replaces
//! spaces with `▁` and may prepend one; ByteLevel may add a prefix space) and
//! *split* it. We separate the two: [`PreTokenizer::transform`] produces the
//! final normalized text, and [`PreTokenizer::split`] returns piece
//! boundaries over it. This separation is what lets the covering engine work
//! on one byte string with a set of possible piece boundaries.

use crate::regex::Regex;
use std::ops::Range;

/// GPT-2's pretokenization pattern (used by `ByteLevel` with `use_regex`).
pub const GPT2_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// What happens to the regex matches when splitting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitBehavior {
    /// Matches and the text between them become separate pieces.
    Isolated,
    /// Matches are dropped.
    Removed,
    /// Each match is appended to the preceding piece.
    MergedWithPrevious,
    /// Each match is prepended to the following piece.
    MergedWithNext,
    /// Consecutive matches are merged into one piece.
    Contiguous,
}

/// When Metaspace prepends the replacement character.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrependScheme {
    /// Always.
    Always,
    /// Only to the first piece.
    First,
    /// Never.
    Never,
}

/// A pretokenizer.
#[derive(Clone, Debug)]
pub enum PreTokenizer {
    /// Apply in order.
    Sequence(Vec<PreTokenizer>),
    /// Regex split.
    Split {
        /// Compiled pattern.
        regex: Regex,
        /// Behavior of matches.
        behavior: SplitBehavior,
    },
    /// GPT-2 byte-level pretokenizer.
    ByteLevel {
        /// Add a space before the text if it does not start with one.
        add_prefix_space: bool,
        /// Split with [`GPT2_PATTERN`].
        regex: Option<Regex>,
    },
    /// SentencePiece-style whitespace handling.
    Metaspace {
        /// Replacement character, usually `▁`.
        replacement: char,
        /// Prepend scheme.
        prepend: PrependScheme,
        /// Split before each replacement character.
        split: bool,
    },
    /// Split digits from other characters.
    Digits {
        /// Every digit is its own piece.
        individual: bool,
    },
}

/// Splits `text` (as chars, with byte offsets) by `re` according to `behavior`.
fn regex_split(
    re: &Regex,
    behavior: SplitBehavior,
    text: &str,
    range: Range<usize>,
) -> Vec<Range<usize>> {
    let sub = &text[range.clone()];
    let chars: Vec<char> = sub.chars().collect();
    let mut offs: Vec<usize> = sub.char_indices().map(|(i, _)| i + range.start).collect();
    offs.push(range.end);
    // Non-overlapping leftmost matches, as (start char, end char).
    let mut matches = Vec::new();
    let mut pos = 0;
    while pos < chars.len() {
        match re.match_full(&chars, pos) {
            Some(e) if e > pos => {
                matches.push((pos, e));
                pos = e;
            }
            _ => pos += 1,
        }
    }
    // Pieces as (start, end, is_match) covering the whole range.
    let mut parts: Vec<(usize, usize, bool)> = Vec::new();
    let mut prev = 0;
    for &(s, e) in &matches {
        if s > prev {
            parts.push((prev, s, false));
        }
        parts.push((s, e, true));
        prev = e;
    }
    if prev < chars.len() {
        parts.push((prev, chars.len(), false));
    }
    let mut out: Vec<(usize, usize)> = Vec::new();
    match behavior {
        SplitBehavior::Isolated => out = parts.iter().map(|&(s, e, _)| (s, e)).collect(),
        SplitBehavior::Removed => {
            out = parts.iter().filter(|p| !p.2).map(|&(s, e, _)| (s, e)).collect()
        }
        SplitBehavior::MergedWithPrevious => {
            let mut prev_match = false;
            for &(s, e, m) in &parts {
                if m && !out.is_empty() && !prev_match {
                    out.last_mut().unwrap().1 = e;
                } else {
                    out.push((s, e));
                }
                prev_match = m;
            }
        }
        SplitBehavior::MergedWithNext => {
            let mut pending: Option<usize> = None;
            for &(s, e, m) in &parts {
                if m {
                    if let Some(ps) = pending {
                        out.push((ps, s));
                    }
                    pending = Some(s);
                } else {
                    out.push((pending.take().unwrap_or(s), e));
                }
            }
            if let Some(ps) = pending {
                out.push((ps, chars.len()));
            }
        }
        SplitBehavior::Contiguous => {
            let mut prev_match = false;
            for &(s, e, m) in &parts {
                if m && prev_match {
                    out.last_mut().unwrap().1 = e;
                } else {
                    out.push((s, e));
                }
                prev_match = m;
            }
        }
    }
    out.into_iter().filter(|(s, e)| e > s).map(|(s, e)| offs[s]..offs[e]).collect()
}

impl PreTokenizer {
    /// Text transformation applied before splitting.
    pub fn transform(&self, text: &str) -> String {
        self.transform_with(text, true)
    }

    /// Text transformation for a segment; `first` tells whether the segment
    /// starts the input (relevant for Metaspace's `first` prepend scheme).
    pub fn transform_with(&self, text: &str, first: bool) -> String {
        match self {
            PreTokenizer::Sequence(v) => {
                let mut t = text.to_string();
                for p in v {
                    t = p.transform_with(&t, first);
                }
                t
            }
            PreTokenizer::ByteLevel { add_prefix_space: true, .. } => {
                if text.is_empty() || text.starts_with(' ') {
                    text.to_string()
                } else {
                    format!(" {text}")
                }
            }
            PreTokenizer::Metaspace { replacement, prepend, .. } => {
                let r = replacement.to_string();
                let mut t = text.replace(' ', &r);
                let wants = match prepend {
                    PrependScheme::Always => true,
                    PrependScheme::First => first,
                    PrependScheme::Never => false,
                };
                if wants && !t.is_empty() && !t.starts_with(&r) {
                    t.insert_str(0, &r);
                }
                t
            }
            _ => text.to_string(),
        }
    }

    /// Piece boundaries over already-transformed text.
    pub fn split(&self, text: &str) -> Vec<Range<usize>> {
        self.split_ranges(text, vec![0..text.len()])
    }

    fn split_ranges(&self, text: &str, pieces: Vec<Range<usize>>) -> Vec<Range<usize>> {
        match self {
            PreTokenizer::Sequence(v) => {
                let mut p = pieces;
                for x in v {
                    p = x.split_ranges(text, p);
                }
                p
            }
            PreTokenizer::Split { regex, behavior } => pieces
                .into_iter()
                .flat_map(|r| regex_split(regex, *behavior, text, r))
                .collect(),
            PreTokenizer::ByteLevel { regex: Some(re), .. } => pieces
                .into_iter()
                .flat_map(|r| regex_split(re, SplitBehavior::Isolated, text, r))
                .collect(),
            PreTokenizer::ByteLevel { regex: None, .. } => pieces,
            PreTokenizer::Metaspace { replacement, split, .. } => {
                if !*split {
                    return pieces;
                }
                let mut out = Vec::new();
                for r in pieces {
                    let mut start = r.start;
                    for (i, c) in text[r.clone()].char_indices() {
                        let at = r.start + i;
                        if c == *replacement && at > start {
                            out.push(start..at);
                            start = at;
                        }
                    }
                    if r.end > start {
                        out.push(start..r.end);
                    }
                }
                out
            }
            PreTokenizer::Digits { individual } => {
                let re = Regex::new(if *individual { r"\p{N}" } else { r"\p{N}+" })
                    .expect("static pattern");
                pieces
                    .into_iter()
                    .flat_map(|r| regex_split(&re, SplitBehavior::Isolated, text, r))
                    .collect()
            }
        }
    }

    /// Parses the `pre_tokenizer` field of a `tokenizer.json`.
    pub fn from_json(v: &serde_json::Value) -> Result<Option<Self>, String> {
        if v.is_null() {
            return Ok(None);
        }
        let ty = v["type"].as_str().ok_or("pre_tokenizer without type")?;
        let p = match ty {
            "Sequence" => {
                let mut out = Vec::new();
                for x in v["pretokenizers"].as_array().ok_or("Sequence without pretokenizers")? {
                    if let Some(p) = Self::from_json(x)? {
                        out.push(p);
                    }
                }
                PreTokenizer::Sequence(out)
            }
            "Split" => {
                if v["invert"].as_bool().unwrap_or(false) {
                    return Err("inverted Split is not supported".into());
                }
                let pat = if let Some(r) = v["pattern"]["Regex"].as_str() {
                    r.to_string()
                } else if let Some(s) = v["pattern"]["String"].as_str() {
                    regex_syntax::escape(s)
                } else {
                    return Err("Split without pattern".into());
                };
                let behavior = match v["behavior"].as_str().unwrap_or("Isolated") {
                    "Isolated" => SplitBehavior::Isolated,
                    "Removed" => SplitBehavior::Removed,
                    "MergedWithPrevious" => SplitBehavior::MergedWithPrevious,
                    "MergedWithNext" => SplitBehavior::MergedWithNext,
                    "Contiguous" => SplitBehavior::Contiguous,
                    b => return Err(format!("unknown split behavior {b}")),
                };
                PreTokenizer::Split { regex: Regex::new(&pat).map_err(|e| e.0)?, behavior }
            }
            "ByteLevel" => PreTokenizer::ByteLevel {
                add_prefix_space: v["add_prefix_space"].as_bool().unwrap_or(false),
                regex: if v["use_regex"].as_bool().unwrap_or(true) {
                    Some(Regex::new(GPT2_PATTERN).expect("static pattern"))
                } else {
                    None
                },
            },
            "Metaspace" => {
                let replacement = v["replacement"].as_str().and_then(|s| s.chars().next()).unwrap_or('▁');
                let prepend = match v["prepend_scheme"].as_str() {
                    Some("always") => PrependScheme::Always,
                    Some("first") => PrependScheme::First,
                    Some("never") => PrependScheme::Never,
                    _ => {
                        if v["add_prefix_space"].as_bool().unwrap_or(true) {
                            PrependScheme::Always
                        } else {
                            PrependScheme::Never
                        }
                    }
                };
                PreTokenizer::Metaspace {
                    replacement,
                    prepend,
                    split: v["split"].as_bool().unwrap_or(true),
                }
            }
            "Digits" => {
                PreTokenizer::Digits { individual: v["individual_digits"].as_bool().unwrap_or(false) }
            }
            other => return Err(format!("unsupported pre_tokenizer {other}")),
        };
        Ok(Some(p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces<'a>(t: &'a str, r: &[Range<usize>]) -> Vec<&'a str> {
        r.iter().map(|x| &t[x.clone()]).collect()
    }

    #[test]
    fn byte_level_gpt2_split() {
        let p = PreTokenizer::ByteLevel {
            add_prefix_space: false,
            regex: Some(Regex::new(GPT2_PATTERN).unwrap()),
        };
        let t = p.transform("Hello  world!");
        assert_eq!(pieces(&t, &p.split(&t)), vec!["Hello", " ", " world", "!"]);
    }

    #[test]
    fn metaspace_transform_and_split() {
        let p = PreTokenizer::Metaspace { replacement: '▁', prepend: PrependScheme::Always, split: true };
        let t = p.transform("Hello world");
        assert_eq!(t, "▁Hello▁world");
        assert_eq!(pieces(&t, &p.split(&t)), vec!["▁Hello", "▁world"]);
    }

    #[test]
    fn split_behaviors() {
        let re = Regex::new("-").unwrap();
        let t = "a-b--c";
        let r = |b| pieces(t, &regex_split(&re, b, t, 0..t.len()));
        assert_eq!(r(SplitBehavior::Isolated), vec!["a", "-", "b", "-", "-", "c"]);
        assert_eq!(r(SplitBehavior::Removed), vec!["a", "b", "c"]);
        assert_eq!(r(SplitBehavior::MergedWithPrevious), vec!["a-", "b-", "-", "c"]);
        assert_eq!(r(SplitBehavior::MergedWithNext), vec!["a", "-b", "-", "-c"]);
        assert_eq!(r(SplitBehavior::Contiguous), vec!["a", "-", "b", "--", "c"]);
    }

    #[test]
    fn digits() {
        let p = PreTokenizer::Digits { individual: true };
        assert_eq!(pieces("a12b", &p.split("a12b")), vec!["a", "1", "2", "b"]);
    }
}
