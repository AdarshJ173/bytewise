//! Byte-pair encoding, with the semantics of HuggingFace `tokenizers`.
//!
//! A [`Bpe`] model encodes one pretokenized *piece* (a byte string in the
//! normalized text) into token ids:
//!
//! 1. split the piece into initial symbols: one per byte for byte-level BPE,
//!    one per character otherwise (characters missing from the vocabulary
//!    become byte-fallback tokens `<0xAB>` or the unknown token);
//! 2. repeatedly merge the adjacent pair with the lowest merge rank, taking
//!    the leftmost occurrence on ties.
//!
//! With `ignore_merges` (Llama 3), a piece that is itself a vocabulary entry
//! becomes that single token without running merges.

use crate::TokenId;
use std::collections::HashMap;

/// A BPE model.
#[derive(Clone, Debug)]
pub struct Bpe {
    /// Token string -> id.
    vocab: HashMap<String, TokenId>,
    /// (left, right) -> (rank, merged).
    merges: HashMap<(TokenId, TokenId), (u32, TokenId)>,
    byte_level: bool,
    /// For byte-level models: id of each byte's base token.
    byte_ids: Vec<Option<TokenId>>,
    /// For byte fallback: id of `<0xAB>` for each byte.
    fallback_ids: Vec<Option<TokenId>>,
    byte_fallback: bool,
    unk: Option<TokenId>,
    fuse_unk: bool,
    ignore_merges: bool,
}

/// Options for building a [`Bpe`].
#[derive(Clone, Debug, Default)]
pub struct BpeOptions {
    /// Use the GPT-2 byte-level alphabet (one initial symbol per byte).
    pub byte_level: bool,
    /// Map unknown characters to `<0xAB>` byte tokens.
    pub byte_fallback: bool,
    /// Unknown token string.
    pub unk_token: Option<String>,
    /// Merge consecutive unknown tokens into one.
    pub fuse_unk: bool,
    /// Pieces present in the vocabulary skip merging.
    pub ignore_merges: bool,
}

/// Errors when building a model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BpeError(pub String);

impl std::fmt::Display for BpeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "bpe: {}", self.0)
    }
}

impl std::error::Error for BpeError {}

impl Bpe {
    /// Builds a model from a vocabulary (string -> id) and an ordered merge list.
    pub fn new(
        vocab: HashMap<String, TokenId>,
        merges: &[(String, String)],
        opts: BpeOptions,
    ) -> Result<Self, BpeError> {
        let mut m = HashMap::with_capacity(merges.len());
        for (rank, (a, b)) in merges.iter().enumerate() {
            let ia = *vocab.get(a).ok_or_else(|| BpeError(format!("merge token {a:?} not in vocab")))?;
            let ib = *vocab.get(b).ok_or_else(|| BpeError(format!("merge token {b:?} not in vocab")))?;
            let ab = format!("{a}{b}");
            let iab = *vocab
                .get(&ab)
                .ok_or_else(|| BpeError(format!("merge result {ab:?} not in vocab")))?;
            // Keep the first (lowest-rank) occurrence of duplicate merges.
            m.entry((ia, ib)).or_insert((rank as u32, iab));
        }
        let table = crate::bytelevel::bytes_to_unicode();
        let byte_ids = (0..256)
            .map(|b| vocab.get(&table[b].to_string()).copied())
            .collect::<Vec<_>>();
        if opts.byte_level && byte_ids.iter().any(Option::is_none) {
            return Err(BpeError("byte-level vocabulary is missing base byte tokens".into()));
        }
        let fallback_ids =
            (0..256).map(|b| vocab.get(&format!("<0x{b:02X}>")).copied()).collect::<Vec<_>>();
        let unk = match &opts.unk_token {
            Some(u) => vocab.get(u).copied(),
            None => None,
        };
        Ok(Self {
            vocab,
            merges: m,
            byte_level: opts.byte_level,
            byte_ids,
            fallback_ids,
            byte_fallback: opts.byte_fallback,
            unk,
            fuse_unk: opts.fuse_unk,
            ignore_merges: opts.ignore_merges,
        })
    }

    /// Whether the model uses the byte-level alphabet.
    pub fn is_byte_level(&self) -> bool {
        self.byte_level
    }

    /// Token id of a vocabulary string.
    pub fn token_id(&self, s: &str) -> Option<TokenId> {
        self.vocab.get(s).copied()
    }

    /// Merge rule for an adjacent pair, if any: `(rank, merged id)`.
    pub fn merge(&self, a: TokenId, b: TokenId) -> Option<(u32, TokenId)> {
        self.merges.get(&(a, b)).copied()
    }

    /// Initial symbols of a piece, before merging.
    pub fn initial_symbols(&self, piece: &[u8]) -> Vec<TokenId> {
        let mut out = Vec::with_capacity(piece.len());
        if self.byte_level {
            out.extend(piece.iter().map(|&b| self.byte_ids[b as usize].expect("checked")));
            return out;
        }
        let s = String::from_utf8_lossy(piece);
        let mut buf = [0u8; 4];
        let mut last_unk = false;
        for c in s.chars() {
            let cs = c.encode_utf8(&mut buf);
            if let Some(&id) = self.vocab.get(&*cs) {
                out.push(id);
                last_unk = false;
            } else if self.byte_fallback
                && cs.bytes().all(|b| self.fallback_ids[b as usize].is_some())
            {
                out.extend(cs.bytes().map(|b| self.fallback_ids[b as usize].unwrap()));
                last_unk = false;
            } else if let Some(u) = self.unk {
                if !(self.fuse_unk && last_unk) {
                    out.push(u);
                }
                last_unk = true;
            }
        }
        out
    }

    /// Encodes one piece.
    pub fn encode_piece(&self, piece: &[u8]) -> Vec<TokenId> {
        if piece.is_empty() {
            return Vec::new();
        }
        if self.ignore_merges {
            let key = if self.byte_level {
                crate::bytelevel::encode_bytes(piece)
            } else {
                String::from_utf8_lossy(piece).into_owned()
            };
            if let Some(&id) = self.vocab.get(&key) {
                return vec![id];
            }
        }
        let syms = self.initial_symbols(piece);
        self.apply_merges(syms)
    }

    /// Applies merges to a symbol sequence (lowest rank first, leftmost on ties).
    pub fn apply_merges(&self, mut syms: Vec<TokenId>) -> Vec<TokenId> {
        loop {
            let mut best: Option<(u32, usize, TokenId)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some((rank, id)) = self.merge(syms[i], syms[i + 1]) {
                    if best.map_or(true, |(r, _, _)| rank < r) {
                        best = Some((rank, i, id));
                    }
                }
            }
            match best {
                Some((_, i, id)) => {
                    syms[i] = id;
                    syms.remove(i + 1);
                }
                None => return syms,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy() -> Bpe {
        let toks = ["a", "b", "c", "ab", "bc", "abc", "aa"];
        let vocab: HashMap<String, TokenId> =
            toks.iter().enumerate().map(|(i, t)| (t.to_string(), i as TokenId)).collect();
        let merges: Vec<(String, String)> = [("a", "b"), ("b", "c"), ("ab", "c"), ("a", "a")]
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect();
        Bpe::new(vocab, &merges, BpeOptions::default()).unwrap()
    }

    #[test]
    fn lowest_rank_first() {
        let m = toy();
        // "abc": (a,b) rank 0 beats (b,c) rank 1, then (ab,c) -> abc.
        assert_eq!(m.encode_piece(b"abc"), vec![5]);
        // "bcab": (b,c) at 0 rank 1, (a,b) at 2 rank 0 -> merge ab first, then bc.
        assert_eq!(m.encode_piece(b"bcab"), vec![4, 3]);
    }

    #[test]
    fn leftmost_on_ties() {
        let m = toy();
        assert_eq!(m.encode_piece(b"aaa"), vec![6, 0]);
    }

    #[test]
    fn unknown_characters_without_fallback_or_unk_are_dropped() {
        let m = toy();
        // 'é' is dropped, which makes 'a' and 'b' adjacent: they merge.
        assert_eq!(m.encode_piece("aéb".as_bytes()), vec![3]);
    }
}
