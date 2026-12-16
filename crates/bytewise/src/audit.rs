//! What a tokenizer cannot represent, and where byte-level probabilities
//! need care: a load-time report.
//!
//! * Bytes no token sequence can produce (BLOOM lacks 0x0B, Falcon 28 base
//!   bytes): HuggingFace `tokenizers` silently drops them when encoding, and
//!   such text has probability 0 under the model.
//! * Text the normalizer changes (NFKC folds `ﬁ`, precompiled maps collapse
//!   spaces): the model scores the normalized text, not the input.
//! * Characters encoded as the unknown token: decoding loses them.
//! * Whether text after a prompt can change the prompt's normalization (the
//!   normalization boundary, see [`crate::boundary`]).
//! * Non-special added tokens whose content is ordinary text: they split
//!   raw text before normalization.

use crate::normalizer::{Normalizer, Stability};
use crate::tokenizer::{NormSegment, Tokenizer};
use rustc_hash::FxHashMap;
use std::fmt;

/// Strings that exercise normalizers and vocabularies: compatibility
/// characters, decomposed text, whitespace runs, controls, many scripts.
pub const PROBES: &[&str] = &[
    "plain ASCII text",
    "two  spaces and\ttab",
    "line\nbreak\r\n",
    "ﬁle ①２ ｶﾀｶﾅ",
    "café naïve",
    "cafe\u{301} nai\u{308}ve",
    "Tiếng Việt",
    "한국어",
    "\u{1112}\u{1161}\u{11AB}\u{1100}\u{116E}\u{11A8}",
    "日本語のテキスト",
    "中文文本",
    "Русский текст",
    "Ελληνικά",
    "עברית",
    "العربية",
    "हिन्दी",
    "தமிழ்",
    "ไทย",
    "Yorùbá",
    "emoji 🤗🎉",
    "{x} [y] <z> ~ ` ^ | \\",
    "control\u{0B}\u{03}\u{1F}chars",
    "zero\u{200B}width\u{FEFF}",
    "ΣΊΣΥΦΟΣ",
];

/// A load-time report on a tokenizer.
#[derive(Clone, Debug)]
pub struct Audit {
    /// Bytes no token can produce, split into bytes that occur in valid
    /// UTF-8 and bytes that never do (0xC0, 0xC1, 0xF5..=0xFF).
    pub unproducible_utf8: Vec<u8>,
    /// See [`Audit::unproducible_utf8`].
    pub unproducible_invalid: Vec<u8>,
    /// Normalizer, briefly described.
    pub normalizer: String,
    /// How text after a prompt can affect the prompt's normalization.
    pub boundary: Boundary,
    /// Probes the normalizer changes: (input, normalized).
    pub normalized: Vec<(String, String)>,
    /// Probes whose normalized form does not survive encode then decode
    /// (unknown tokens, dropped bytes, added tokens whose surface differs
    /// from their content): (normalized, decoded).
    pub lossy: Vec<(String, String)>,
    /// Non-special added tokens whose content looks like ordinary text: it
    /// contains a letter or digit and is not bracketed like a placeholder
    /// (`<unused0>`, `[multimodal]`). Raw text is split on them before
    /// normalization, and covers do not propose them.
    pub textual_added: Vec<String>,
    /// Letters and digits (Unicode Alphabetic or Numeric, up to U+3FFFF)
    /// whose normalized form holds a character that only encodes to the
    /// unknown token: every text containing one has probability 0.
    pub unknown_alnum: usize,
    /// The first few of [`Audit::unknown_alnum`], in code point order.
    pub unknown_examples: Vec<char>,
}

/// How a tokenizer's normalizer behaves at a prompt boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// No normalizer, or one that never rewrites text before the end of a
    /// prompt: the normalized prompt is a prefix of every continuation.
    Stable,
    /// Stable except for specific characters at the end of the prompt
    /// (trailing whitespace under right-strip, sigma under lowercasing,
    /// trailing marks under NFD); `prompt_prefixes` reports which.
    MostlyStable,
    /// NFC: composition across the boundary, handled exactly for mark-free
    /// final characters.
    Nfc,
    /// Precompiled charsmaps, NFKC or regex replacements: treated with the
    /// normalized prompt as a lower bound.
    Unstable,
}

fn describe(n: &Normalizer) -> String {
    match n {
        Normalizer::Sequence(v) if v.is_empty() => "none (empty sequence)".into(),
        Normalizer::Sequence(v) => v.iter().map(describe).collect::<Vec<_>>().join(" + "),
        Normalizer::Precompiled(_) => "Precompiled".into(),
        Normalizer::ReplaceRegex { content, .. } => format!("ReplaceRegex(→{content:?})"),
        Normalizer::Prepend(p) => format!("Prepend({p:?})"),
        Normalizer::Replace { pattern, content } => format!("Replace({pattern:?}→{content:?})"),
        Normalizer::Nfc => "NFC".into(),
        Normalizer::Nfd => "NFD".into(),
        Normalizer::Nfkc => "NFKC".into(),
        Normalizer::Nfkd => "NFKD".into(),
        Normalizer::Lowercase => "Lowercase".into(),
        Normalizer::StripAccents => "StripAccents".into(),
        Normalizer::Strip { left, right } => format!("Strip(left={left}, right={right})"),
    }
}

/// Classifies a normalizer by trying prompts that end in each kind of
/// sensitive character.
fn boundary_of(n: &Normalizer) -> Boundary {
    let tests = ["a", "a ", "Σ", "e\u{301}"];
    let st: Vec<Stability> = tests.iter().map(|t| n.stability(t)).collect();
    if st.contains(&Stability::Nfc) {
        Boundary::Nfc
    } else if st.iter().all(|&s| s == Stability::Stable) {
        Boundary::Stable
    } else if st[0] == Stability::Stable {
        Boundary::MostlyStable
    } else {
        Boundary::Unstable
    }
}

impl Tokenizer {
    /// Whether `c` encodes, alone, to tokens that spell it, or occurs inside
    /// a token (a Unigram piece such as `▁X` can hold a character that is
    /// not a piece by itself). Otherwise it only encodes to the unknown
    /// token.
    fn encodes_char(
        &self,
        c: char,
        inside: &rustc_hash::FxHashSet<char>,
        memo: &mut FxHashMap<char, bool>,
    ) -> bool {
        *memo.entry(c).or_insert_with(|| {
            if inside.contains(&c) {
                return true;
            }
            let mut buf = [0u8; 4];
            let b = c.encode_utf8(&mut buf).as_bytes();
            let ids = self.model().encode_piece(b);
            let v = self.vocab();
            ids.iter().map(|&t| v.surface(t).len()).sum::<usize>() == b.len()
        })
    }

    fn unknown_alnum(&self) -> (usize, Vec<char>) {
        let v = self.vocab();
        let inside: rustc_hash::FxHashSet<char> = (0..v.len() as u32)
            .filter_map(|t| std::str::from_utf8(v.surface(t)).ok())
            .flat_map(|s| s.chars())
            .collect();
        let mut memo = FxHashMap::default();
        let mut n = 0;
        let mut examples = Vec::new();
        for c in (0..0x40000u32).filter_map(char::from_u32) {
            if !c.is_alphanumeric() {
                continue;
            }
            let mut buf = [0u8; 4];
            let s: &str = c.encode_utf8(&mut buf);
            let norm = match self.normalizer() {
                Some(nz) => nz.apply(s),
                None => s.to_string(),
            };
            // Whitespace is the pretokenizer's business (Metaspace turns it
            // into ▁), not a vocabulary character.
            if !norm
                .chars()
                .filter(|d| !d.is_whitespace())
                .all(|d| self.encodes_char(d, &inside, &mut memo))
            {
                n += 1;
                if examples.len() < 8 {
                    examples.push(c);
                }
            }
        }
        (n, examples)
    }

    /// A load-time report: see [`Audit`].
    pub fn audit(&self) -> Audit {
        let model = self.model();
        let (mut unproducible_utf8, mut unproducible_invalid) = (Vec::new(), Vec::new());
        for b in 0..=255u8 {
            if !model.represents_byte(b) {
                if matches!(b, 0xC0 | 0xC1 | 0xF5..=0xFF) {
                    unproducible_invalid.push(b);
                } else {
                    unproducible_utf8.push(b);
                }
            }
        }
        let (normalizer, boundary) = match self.normalizer() {
            Some(n) => (describe(n), boundary_of(n)),
            None => ("none".into(), Boundary::Stable),
        };
        let mut normalized = Vec::new();
        let mut lossy = Vec::new();
        for &p in PROBES {
            // Normalizer alone, without the pretokenizer's own transforms
            // (ByteLevel's prefix space, Metaspace's ▁), which are reversible.
            // Spaces shown as `▁` (Prepend/Replace in SentencePiece-style
            // pipelines) are undone by the decoder and not reported.
            if let Some(n) = self.normalizer() {
                let out = n.apply(p);
                let undone = out.replace('▁', " ");
                if out != p && undone.strip_prefix(' ').unwrap_or(&undone) != p {
                    normalized.push((p.to_string(), out));
                }
            }
            // What decoding should give: normalized text, with added tokens
            // as their literal content.
            let mut want = String::new();
            for seg in self.segments(p) {
                match seg {
                    NormSegment::Text(t) => want.push_str(&t),
                    NormSegment::Added(id) => match self.added_tokens().find(|a| a.id == id) {
                        Some(a) => want.push_str(&a.content),
                        None => want.push_str(&String::from_utf8_lossy(self.vocab().surface(id))),
                    },
                }
            }
            let dec = self.vocab().decode(&self.encode(p));
            if dec != want.as_bytes() {
                lossy.push((want, String::from_utf8_lossy(&dec).into_owned()));
            }
        }
        let (unknown_alnum, unknown_examples) = self.unknown_alnum();
        let textual_added = self
            .added_tokens()
            .filter(|t| !t.special && looks_like_text(&t.content))
            .map(|t| t.content.clone())
            .collect();
        Audit {
            unproducible_utf8,
            unproducible_invalid,
            normalizer,
            boundary,
            normalized,
            lossy,
            textual_added,
            unknown_alnum,
            unknown_examples,
        }
    }
}

fn looks_like_text(s: &str) -> bool {
    let bracketed = |o, c| s.starts_with(o) && s.ends_with(c) && s.len() > 2;
    s.chars().any(char::is_alphanumeric) && !bracketed('<', '>') && !bracketed('[', ']')
}

fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join(" ")
}

impl fmt::Display for Audit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.unproducible_utf8.is_empty() {
            writeln!(f, "bytes:       every byte of valid UTF-8 is producible")?;
        } else {
            writeln!(
                f,
                "bytes:       {} UTF-8 bytes cannot be produced (probability 0; HF drops them): {}",
                self.unproducible_utf8.len(),
                hex(&self.unproducible_utf8)
            )?;
        }
        if self.unknown_alnum > 0 {
            writeln!(
                f,
                "characters:  {} letters/digits only encode to the unknown token (probability 0), e.g. {}",
                self.unknown_alnum,
                self.unknown_examples.iter().collect::<String>()
            )?;
        }
        if !self.unproducible_invalid.is_empty() {
            writeln!(
                f,
                "             {} bytes that never occur in UTF-8 are absent (harmless)",
                self.unproducible_invalid.len()
            )?;
        }
        writeln!(f, "normalizer:  {}", self.normalizer)?;
        let b = match self.boundary {
            Boundary::Stable => "stable: the normalized prompt is a prefix of every continuation",
            Boundary::MostlyStable => {
                "stable except for some final characters (see prompt_prefixes)"
            }
            Boundary::Nfc => {
                "NFC: later text can recompose the prompt's last character (handled exactly)"
            }
            Boundary::Unstable => "not prefix-stable: the normalized prompt gives a lower bound",
        };
        writeln!(f, "boundary:    {b}")?;
        for (i, o) in &self.normalized {
            writeln!(f, "rewrites:    {i:?} -> {o:?}")?;
        }
        for (n, d) in &self.lossy {
            writeln!(f, "lossy:       {n:?} decodes as {d:?}")?;
        }
        if !self.textual_added.is_empty() {
            let shown: Vec<_> = self.textual_added.iter().take(8).collect();
            writeln!(
                f,
                "added:       {} non-special added tokens contain text, e.g. {shown:?}",
                self.textual_added.len()
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_normalizers() {
        assert_eq!(boundary_of(&Normalizer::Nfc), Boundary::Nfc);
        assert_eq!(boundary_of(&Normalizer::Nfkc), Boundary::Unstable);
        assert_eq!(boundary_of(&Normalizer::Lowercase), Boundary::MostlyStable);
        assert_eq!(
            boundary_of(&Normalizer::Sequence(vec![
                Normalizer::Prepend("▁".into()),
                Normalizer::Replace {
                    pattern: " ".into(),
                    content: "▁".into()
                },
            ])),
            Boundary::Stable
        );
    }
}
