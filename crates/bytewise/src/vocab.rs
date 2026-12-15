//! Token surfaces: the bytes each token contributes to the *normalized* text.
//!
//! Every covering algorithm reasons about which byte strings tokens stand
//! for. For byte-level BPE that is the token string mapped back through the
//! GPT-2 alphabet; for SentencePiece-style vocabularies it is the UTF-8 of the
//! piece (with `▁` kept, since the normalized text contains `▁` too), and
//! byte-fallback pieces `<0xAB>` stand for the single byte `0xAB`.

use crate::trie::ByteTrie;
use crate::TokenId;

/// How token strings in a vocabulary map to bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceKind {
    /// GPT-2 byte-level alphabet.
    ByteLevel,
    /// Plain UTF-8 strings; `<0xAB>` pieces are byte fallback.
    Utf8,
}

/// Parses a SentencePiece byte-fallback piece such as `<0x0A>`.
pub fn parse_byte_piece(s: &str) -> Option<u8> {
    let hex = s.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// The vocabulary of a tokenizer, viewed as byte strings.
#[derive(Clone, Debug)]
pub struct Vocab {
    strings: Vec<String>,
    surfaces: Vec<Vec<u8>>,
    special: Vec<bool>,
    trie: ByteTrie,
    max_surface_len: usize,
    kind: SurfaceKind,
}

impl Vocab {
    /// Builds a vocabulary from token strings indexed by id. `special[i]`
    /// marks control tokens (BOS, EOS, chat markers) that never appear inside
    /// a covering and get an empty surface.
    pub fn new(strings: Vec<String>, special: Vec<bool>, kind: SurfaceKind) -> Self {
        assert_eq!(strings.len(), special.len());
        let surfaces: Vec<Vec<u8>> = strings
            .iter()
            .zip(&special)
            .map(|(s, &sp)| {
                if sp {
                    Vec::new()
                } else {
                    match kind {
                        SurfaceKind::ByteLevel => {
                            crate::bytelevel::decode_str(s).unwrap_or_else(|| s.as_bytes().to_vec())
                        }
                        SurfaceKind::Utf8 => match parse_byte_piece(s) {
                            Some(b) => vec![b],
                            None => s.as_bytes().to_vec(),
                        },
                    }
                }
            })
            .collect();
        let trie = ByteTrie::from_tokens(
            surfaces
                .iter()
                .enumerate()
                .filter(|(i, _)| !special[*i])
                .map(|(i, s)| (s.as_slice(), i as TokenId)),
        );
        let max_surface_len = surfaces.iter().map(Vec::len).max().unwrap_or(0);
        Self {
            kind,
            strings,
            surfaces,
            special,
            trie,
            max_surface_len,
        }
    }

    /// Number of token ids.
    pub fn len(&self) -> usize {
        self.surfaces.len()
    }

    /// Whether the vocabulary is empty.
    pub fn is_empty(&self) -> bool {
        self.surfaces.is_empty()
    }

    /// The bytes token `id` stands for in normalized text.
    pub fn surface(&self, id: TokenId) -> &[u8] {
        &self.surfaces[id as usize]
    }

    /// The token's string as stored in the tokenizer file.
    pub fn string(&self, id: TokenId) -> &str {
        &self.strings[id as usize]
    }

    /// Whether `id` is a SentencePiece byte-fallback token (`<0xAB>`).
    pub fn is_byte_fallback(&self, id: TokenId) -> bool {
        self.kind == SurfaceKind::Utf8 && parse_byte_piece(&self.strings[id as usize]).is_some()
    }

    /// Whether `id` is a special/control token.
    pub fn is_special(&self, id: TokenId) -> bool {
        self.special[id as usize]
    }

    /// Trie over the surfaces of non-special tokens.
    pub fn trie(&self) -> &ByteTrie {
        &self.trie
    }

    /// Length in bytes of the longest token surface.
    pub fn max_surface_len(&self) -> usize {
        self.max_surface_len
    }

    /// Concatenated surfaces of a token sequence.
    pub fn decode(&self, ids: &[TokenId]) -> Vec<u8> {
        let mut out = Vec::new();
        for &id in ids {
            out.extend_from_slice(self.surface(id));
        }
        out
    }

    /// Looks up a token id by its stored string (linear scan; for tests and setup).
    pub fn id_of(&self, s: &str) -> Option<TokenId> {
        self.strings
            .iter()
            .position(|x| x == s)
            .map(|i| i as TokenId)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_level_surfaces() {
        let v = Vocab::new(
            vec!["Ġhi".into(), "<|endoftext|>".into(), "Ċ".into()],
            vec![false, true, false],
            SurfaceKind::ByteLevel,
        );
        assert_eq!(v.surface(0), b" hi");
        assert_eq!(v.surface(1), b"");
        assert_eq!(v.surface(2), b"\n");
        assert_eq!(v.trie().get(b" hi"), &[0]);
        assert_eq!(v.decode(&[0, 2]), b" hi\n");
        assert_eq!(v.max_surface_len(), 3);
    }

    #[test]
    fn sentencepiece_surfaces() {
        let v = Vocab::new(
            vec!["▁the".into(), "<0x41>".into(), "A".into(), "<0x4G>".into()],
            vec![false; 4],
            SurfaceKind::Utf8,
        );
        assert_eq!(v.surface(0), "▁the".as_bytes());
        assert_eq!(v.surface(1), b"A");
        // Byte-fallback and ordinary pieces can share a surface.
        assert_eq!(v.trie().get(b"A"), &[1, 2]);
        assert_eq!(v.surface(3), b"<0x4G>");
        assert_eq!(parse_byte_piece("<0x0A>"), Some(10));
    }
}
