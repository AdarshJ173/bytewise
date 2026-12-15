//! Text normalizers (the first stage of a HuggingFace tokenizer pipeline).

use unicode_normalization::UnicodeNormalization;

/// A text normalizer.
#[derive(Clone, Debug, PartialEq)]
pub enum Normalizer {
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
            Normalizer::Nfc => s.nfc().collect(),
            Normalizer::Nfd => s.nfd().collect(),
            Normalizer::Nfkc => s.nfkc().collect(),
            Normalizer::Nfkd => s.nfkd().collect(),
            Normalizer::Lowercase => s.to_lowercase(),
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

    /// Parses the `normalizer` field of a `tokenizer.json`.
    pub fn from_json(v: &serde_json::Value) -> Result<Option<Self>, String> {
        if v.is_null() {
            return Ok(None);
        }
        let ty = v["type"].as_str().ok_or("normalizer without type")?;
        let n = match ty {
            "Sequence" => {
                let mut out = Vec::new();
                for x in v["normalizers"].as_array().ok_or("Sequence without normalizers")? {
                    if let Some(n) = Self::from_json(x)? {
                        out.push(n);
                    }
                }
                Normalizer::Sequence(out)
            }
            "Prepend" => Normalizer::Prepend(v["prepend"].as_str().unwrap_or("").to_string()),
            "Replace" => {
                let pattern = v["pattern"]["String"]
                    .as_str()
                    .ok_or("only literal Replace patterns are supported")?
                    .to_string();
                Normalizer::Replace { pattern, content: v["content"].as_str().unwrap_or("").into() }
            }
            "NFC" => Normalizer::Nfc,
            "NFD" => Normalizer::Nfd,
            "NFKC" => Normalizer::Nfkc,
            "NFKD" => Normalizer::Nfkd,
            "Lowercase" => Normalizer::Lowercase,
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
            Normalizer::Replace { pattern: " ".into(), content: "▁".into() },
        ]);
        assert_eq!(n.apply("Hello world"), "▁Hello▁world");
        assert_eq!(n.apply(""), "");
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
}
