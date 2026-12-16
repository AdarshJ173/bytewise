//! Text normalizers (the first stage of a HuggingFace tokenizer pipeline).

use crate::precompiled::Precompiled;
use crate::regex::Regex;
use unicode_normalization::UnicodeNormalization;

/// Whether the normalization of a prompt is a prefix of the normalization
/// of every text that starts with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stability {
    /// `N(s·x)` starts with `N(s)` for every `x`.
    Stable,
    /// Unicode NFC first, then stable steps: see [`crate::boundary`].
    Nfc,
    /// Not known to be stable for this prompt.
    Unstable,
}

/// A text normalizer.
#[derive(Clone, Debug)]
pub enum Normalizer {
    /// SentencePiece precompiled charsmap.
    Precompiled(Box<Precompiled>),
    /// Replace every (leftmost, non-overlapping) regex match.
    ReplaceRegex {
        /// Compiled pattern.
        regex: Regex,
        /// Replacement.
        content: String,
    },
    /// Apply normalizers in order.
    Sequence(Vec<Normalizer>),
    /// Prepend a string to non-empty text.
    Prepend(String),
    /// Replace every occurrence of a literal string.
    Replace {
        /// Literal pattern.
        pattern: String,
        /// Replacement.
        content: String,
    },
    /// Unicode NFC.
    Nfc,
    /// Unicode NFD.
    Nfd,
    /// Unicode NFKC.
    Nfkc,
    /// Unicode NFKD.
    Nfkd,
    /// Lowercase.
    Lowercase,
    /// Remove combining marks (usually after NFD/NFKD).
    StripAccents,
    /// Strip whitespace on the left and/or right.
    Strip {
        /// Strip leading whitespace.
        left: bool,
        /// Strip trailing whitespace.
        right: bool,
    },
}

impl Normalizer {
    /// Applies the normalizer to a complete text.
    pub fn apply(&self, s: &str) -> String {
        match self {
            Normalizer::Sequence(v) => {
                let mut cur = s.to_string();
                for n in v {
                    cur = n.apply(&cur);
                }
                cur
            }
            Normalizer::Prepend(p) => {
                if s.is_empty() {
                    String::new()
                } else {
                    format!("{p}{s}")
                }
            }
            Normalizer::Replace { pattern, content } => {
                if pattern.is_empty() {
                    s.to_string()
                } else {
                    s.replace(pattern.as_str(), content)
                }
            }
            Normalizer::Precompiled(p) => p.normalize(s),
            Normalizer::ReplaceRegex { regex, content } => {
                let chars: Vec<char> = s.chars().collect();
                let mut out = String::with_capacity(s.len());
                let mut pos = 0;
                while pos < chars.len() {
                    match regex.match_full(&chars, pos) {
                        Some(e) if e > pos => {
                            out.push_str(content);
                            pos = e;
                        }
                        _ => {
                            out.push(chars[pos]);
                            pos += 1;
                        }
                    }
                }
                out
            }
            Normalizer::Nfc => s.nfc().collect(),
            Normalizer::Nfd => s.nfd().collect(),
            Normalizer::Nfkc => s.nfkc().collect(),
            Normalizer::Nfkd => s.nfkd().collect(),
            Normalizer::Lowercase => s.to_lowercase(),
            Normalizer::StripAccents => s
                .chars()
                .filter(|&c| !unicode_normalization::char::is_combining_mark(c))
                .collect(),
            Normalizer::Strip { left, right } => {
                let mut t = s;
                if *left {
                    t = t.trim_start();
                }
                if *right {
                    t = t.trim_end();
                }
                t.to_string()
            }
        }
    }

    /// Whether the output never contains `c`, for any input. Conservative:
    /// `false` when unsure.
    pub fn never_outputs(&self, c: char) -> bool {
        match self {
            Normalizer::Replace { pattern, content } => {
                pattern.chars().eq(std::iter::once(c)) && !content.contains(c)
            }
            Normalizer::Sequence(v) => v
                .iter()
                .rposition(|n| n.never_outputs(c))
                .is_some_and(|i| v[i + 1..].iter().all(|n| !n.may_introduce(c))),
            _ => false,
        }
    }

    /// Whether the output can contain `c` where the input did not.
    /// Conservative: `true` when unsure.
    fn may_introduce(&self, c: char) -> bool {
        match self {
            Normalizer::Prepend(p) => p.contains(c),
            Normalizer::Replace { content, .. } => content.contains(c),
            Normalizer::Strip { .. } | Normalizer::StripAccents => false,
            Normalizer::Lowercase => c.is_alphabetic(),
            Normalizer::Sequence(v) => v.iter().any(|n| n.may_introduce(c)),
            _ => true,
        }
    }

    /// How text after `s` can change the normalization of `s`: see
    /// [`Stability`].
    pub fn stability(&self, s: &str) -> Stability {
        use unicode_normalization::char::canonical_combining_class;
        let ends_with_starter = |t: String| {
            t.chars()
                .next_back()
                .map_or(true, |c| canonical_combining_class(c) == 0)
        };
        let stable = |b: bool| {
            if b {
                Stability::Stable
            } else {
                Stability::Unstable
            }
        };
        match self {
            Normalizer::Sequence(v) => {
                let mut cur = s.to_string();
                let mut out = Stability::Stable;
                for (i, n) in v.iter().enumerate() {
                    match n.stability(&cur) {
                        Stability::Stable => {}
                        Stability::Nfc if i == 0 => out = Stability::Nfc,
                        _ => return Stability::Unstable,
                    }
                    cur = n.apply(&cur);
                }
                out
            }
            Normalizer::Prepend(_) | Normalizer::StripAccents => Stability::Stable,
            Normalizer::Replace { pattern, .. } => stable(pattern.chars().count() <= 1),
            Normalizer::Strip { right, .. } => stable(!*right || !s.ends_with(char::is_whitespace)),
            Normalizer::Lowercase => stable(!s.contains(['Σ', 'σ', 'ς'])),
            Normalizer::Nfc => Stability::Nfc,
            Normalizer::Nfd => stable(ends_with_starter(s.nfd().collect())),
            Normalizer::Nfkd => stable(ends_with_starter(s.nfkd().collect())),
            Normalizer::Nfkc | Normalizer::Precompiled(_) | Normalizer::ReplaceRegex { .. } => {
                Stability::Unstable
            }
        }
    }

    /// Parses the `normalizer` field of a `tokenizer.json`.
    pub fn from_json(v: &serde_json::Value) -> Result<Option<Self>, String> {
        if v.is_null() {
            return Ok(None);
        }
        let ty = v["type"].as_str().ok_or("normalizer without type")?;
        let n = match ty {
            "Sequence" => {
                let mut out = Vec::new();
                for x in v["normalizers"]
                    .as_array()
                    .ok_or("Sequence without normalizers")?
                {
                    if let Some(n) = Self::from_json(x)? {
                        out.push(n);
                    }
                }
                Normalizer::Sequence(out)
            }
            "Prepend" => Normalizer::Prepend(v["prepend"].as_str().unwrap_or("").to_string()),
            "Replace" => {
                let content = v["content"].as_str().unwrap_or("").to_string();
                if let Some(p) = v["pattern"]["String"].as_str() {
                    Normalizer::Replace {
                        pattern: p.to_string(),
                        content,
                    }
                } else if let Some(r) = v["pattern"]["Regex"].as_str() {
                    Normalizer::ReplaceRegex {
                        regex: Regex::new(r).map_err(|e| e.0)?,
                        content,
                    }
                } else {
                    return Err("Replace without pattern".into());
                }
            }
            "Precompiled" => {
                let b64 = v["precompiled_charsmap"].as_str().unwrap_or("");
                if b64.is_empty() {
                    return Ok(None);
                }
                Normalizer::Precompiled(Box::new(Precompiled::from_base64(b64)?))
            }
            "NFC" => Normalizer::Nfc,
            "NFD" => Normalizer::Nfd,
            "NFKC" => Normalizer::Nfkc,
            "NFKD" => Normalizer::Nfkd,
            "Lowercase" => Normalizer::Lowercase,
            "StripAccents" => Normalizer::StripAccents,
            "Strip" => Normalizer::Strip {
                left: v["strip_left"].as_bool().unwrap_or(true),
                right: v["strip_right"].as_bool().unwrap_or(true),
            },
            other => return Err(format!("unsupported normalizer {other}")),
        };
        Ok(Some(n))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama2_style_sequence() {
        let n = Normalizer::Sequence(vec![
            Normalizer::Prepend("▁".into()),
            Normalizer::Replace {
                pattern: " ".into(),
                content: "▁".into(),
            },
        ]);
        assert_eq!(n.apply("Hello world"), "▁Hello▁world");
        assert_eq!(n.apply(""), "");
    }

    #[test]
    fn never_outputs() {
        let gemma = Normalizer::Replace {
            pattern: " ".into(),
            content: "▁".into(),
        };
        assert!(gemma.never_outputs(' '));
        assert!(!gemma.never_outputs('▁'));
        let seq = |v| Normalizer::Sequence(v);
        assert!(seq(vec![gemma.clone(), Normalizer::Nfc]).never_outputs(' ') == false);
        assert!(seq(vec![Normalizer::Nfkc, gemma.clone()]).never_outputs(' '));
        assert!(!seq(vec![gemma.clone(), Normalizer::Prepend(" ".into())]).never_outputs(' '));
        assert!(!Normalizer::Nfc.never_outputs(' '));
    }

    #[test]
    fn nfc_composes() {
        assert_eq!(Normalizer::Nfc.apply("e\u{301}"), "é");
        assert_eq!(Normalizer::Nfkc.apply("ﬁ"), "fi");
    }

    #[test]
    fn parse_json() {
        let v: serde_json::Value = serde_json::from_str(
            r#"{"type":"Sequence","normalizers":[{"type":"Prepend","prepend":"▁"},
               {"type":"Replace","pattern":{"String":" "},"content":"▁"}]}"#,
        )
        .unwrap();
        let n = Normalizer::from_json(&v).unwrap().unwrap();
        assert_eq!(n.apply("a b"), "▁a▁b");
    }

    #[test]
    fn regex_replace() {
        let n = Normalizer::ReplaceRegex {
            regex: Regex::new(" {2,}").unwrap(),
            content: "▁".into(),
        };
        assert_eq!(n.apply("a  b c   d"), "a▁b c▁d");
    }
}
