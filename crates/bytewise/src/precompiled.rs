//! SentencePiece "precompiled charsmap" normalization.
//!
//! SentencePiece models (T5, mT5, XLM-R, ALBERT, ...) ship their normalization
//! rules (usually `nmt_nfkc`) as a binary blob: a little-endian `u32` trie
//! size, a Darts double-array trie mapping input byte strings to offsets, and
//! a pool of NUL-terminated replacement strings. This module decodes the blob
//! and reproduces HuggingFace's `spm_precompiled` behaviour exactly, including
//! its grapheme-wise application.

use base64::Engine;
use unicode_segmentation::UnicodeSegmentation;

/// A decoded precompiled charsmap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Precompiled {
    array: Vec<u32>,
    normalized: Vec<u8>,
}

fn has_leaf(unit: u32) -> bool {
    (unit >> 8) & 1 == 1
}

fn value(unit: u32) -> u32 {
    unit & ((1u32 << 31) - 1)
}

fn label(unit: u32) -> u32 {
    unit & ((1u32 << 31) | 0xFF)
}

fn offset(unit: u32) -> u32 {
    (unit >> 10) << ((unit & (1u32 << 9)) >> 6)
}

impl Precompiled {
    /// Decodes the raw charsmap bytes.
    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < 4 {
            return Err("precompiled charsmap too short".into());
        }
        let trie_size = u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize;
        if 4 + trie_size > b.len() || trie_size % 4 != 0 {
            return Err("precompiled charsmap has a bad trie size".into());
        }
        let array = b[4..4 + trie_size]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(Self {
            array,
            normalized: b[4 + trie_size..].to_vec(),
        })
    }

    /// Decodes the base64 string stored in `tokenizer.json`.
    pub fn from_base64(s: &str) -> Result<Self, String> {
        let raw = base64::engine::general_purpose::STANDARD
            .decode(s)
            .map_err(|e| format!("bad base64 charsmap: {e}"))?;
        Self::from_bytes(&raw)
    }

    /// Darts common-prefix search; returns the values of all matching prefixes
    /// in increasing length.
    fn common_prefix_search(&self, key: &[u8]) -> Vec<u32> {
        let mut out = Vec::new();
        if self.array.is_empty() {
            return out;
        }
        let mut node_pos: u32 = 0;
        let unit = self.array[0];
        node_pos ^= offset(unit);
        for &c in key {
            if c == 0 {
                break;
            }
            node_pos ^= c as u32;
            let Some(&unit) = self.array.get(node_pos as usize) else {
                return out;
            };
            if label(unit) != c as u32 {
                return out;
            }
            node_pos ^= offset(unit);
            if has_leaf(unit) {
                if let Some(&leaf) = self.array.get(node_pos as usize) {
                    out.push(value(leaf));
                }
            }
        }
        out
    }

    /// Replacement for `chunk`, following `spm_precompiled`: the *first*
    /// (shortest) prefix match decides, whatever its length.
    fn transform(&self, chunk: &str) -> Option<&str> {
        let results = self.common_prefix_search(chunk.as_bytes());
        let &start = results.first()?;
        let start = start as usize;
        let mut end = start;
        while end < self.normalized.len() && self.normalized[end] != 0 {
            end += 1;
        }
        std::str::from_utf8(self.normalized.get(start..end)?).ok()
    }

    /// Normalizes a string.
    pub fn normalize(&self, s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        for g in s.graphemes(true) {
            if g.len() < 6 {
                if let Some(n) = self.transform(g) {
                    out.push_str(n);
                    continue;
                }
            }
            for (i, c) in g.char_indices() {
                let part = &g[i..i + c.len_utf8()];
                match self.transform(part) {
                    Some(n) => out.push_str(n),
                    None => out.push(c),
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_truncated_blobs() {
        assert!(Precompiled::from_bytes(&[1, 2]).is_err());
        assert!(Precompiled::from_bytes(&[8, 0, 0, 0, 1]).is_err());
    }

    #[test]
    fn empty_trie_is_identity() {
        let p = Precompiled::from_bytes(&[0, 0, 0, 0]).unwrap();
        assert_eq!(p.normalize("héllo ﬁ"), "héllo ﬁ");
    }
}
