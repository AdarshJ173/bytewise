//! Unigram language-model tokenization (SentencePiece "unigram"), with the
//! Viterbi semantics of HuggingFace `tokenizers`.
//!
//! The best segmentation is found by dynamic programming over byte positions
//! (at character boundaries). For each start position, in increasing order,
//! every vocabulary piece that matches there extends the best path to its end
//! position if it scores *strictly* better than what is recorded, so ties go
//! to the earliest start and then the shortest piece. A character with no
//! single-character piece is covered by the unknown token with score
//! `min_score - 10`.
//!
//! **Optimal substructure.** `best[e]` depends only on the text up to `e`, and
//! back-tracking from any position yields the best path to that position.
//! Hence every prefix of a Viterbi segmentation is the Viterbi segmentation of
//! its own text: valid Unigram token sequences are *prefix-closed*. This
//! property is what makes exact covering possible (see
//! `docs/research/covering.md`).

use crate::trie::ByteTrie;
use crate::TokenId;

/// Penalty applied to the unknown token relative to the worst piece score.
pub const K_UNK_PENALTY: f64 = 10.0;

/// A Unigram model.
#[derive(Clone, Debug)]
pub struct Unigram {
    pieces: Vec<String>,
    scores: Vec<f64>,
    trie: ByteTrie,
    unk_id: Option<TokenId>,
    unk_score: f64,
    byte_fallback: bool,
    fallback_ids: Vec<Option<TokenId>>,
    fuse_unk: bool,
    max_piece_len: usize,
}

/// A precomputed Viterbi lattice (see [`Unigram::lattice_of`]).
#[derive(Clone, Debug)]
pub struct Lattice {
    best: Vec<Option<Best>>,
}

#[derive(Clone, Copy, Debug)]
struct Best {
    score: f64,
    start: Option<usize>,
    id: TokenId,
}

impl Unigram {
    /// Builds a model from `(piece, score)` pairs indexed by id.
    pub fn new(vocab: Vec<(String, f64)>, unk_id: Option<TokenId>, byte_fallback: bool) -> Self {
        let min_score = vocab.iter().map(|(_, s)| *s).fold(f64::INFINITY, f64::min);
        let trie = ByteTrie::from_tokens(
            vocab
                .iter()
                .enumerate()
                .filter(|(i, _)| Some(*i as TokenId) != unk_id)
                .map(|(i, (p, _))| (p.as_bytes(), i as TokenId)),
        );
        let fallback_ids = (0..256)
            .map(|b| {
                let name = format!("<0x{b:02X}>");
                vocab
                    .iter()
                    .position(|(p, _)| *p == name)
                    .map(|i| i as TokenId)
            })
            .collect();
        let max_piece_len = vocab
            .iter()
            .enumerate()
            .filter(|(i, _)| Some(*i as TokenId) != unk_id)
            .map(|(_, (p, _))| p.len())
            .max()
            .unwrap_or(0);
        let (pieces, scores): (Vec<_>, Vec<_>) = vocab.into_iter().unzip();
        Self {
            pieces,
            scores,
            trie,
            unk_id,
            unk_score: min_score - K_UNK_PENALTY,
            byte_fallback,
            fallback_ids,
            fuse_unk: true,
            max_piece_len,
        }
    }

    /// Number of pieces.
    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    /// Whether the model has no pieces.
    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// Score (log-probability) of a piece.
    pub fn score(&self, id: TokenId) -> f64 {
        self.scores[id as usize]
    }

    /// Piece string.
    pub fn piece(&self, id: TokenId) -> &str {
        &self.pieces[id as usize]
    }

    fn char_len(s: &[u8], pos: usize) -> usize {
        match s[pos] {
            b if b < 0x80 => 1,
            b if b >> 5 == 0b110 => 2,
            b if b >> 4 == 0b1110 => 3,
            b if b >> 3 == 0b11110 => 4,
            _ => 1,
        }
        .min(s.len() - pos)
    }

    /// Runs the Viterbi lattice and returns, for every byte position, the
    /// best-path entry ending there (`None` for unreachable positions).
    fn lattice(&self, s: &[u8]) -> Vec<Option<Best>> {
        let n = s.len();
        let mut best: Vec<Option<Best>> = vec![None; n + 1];
        best[0] = Some(Best {
            score: 0.0,
            start: None,
            id: 0,
        });
        let mut pos = 0;
        while pos < n {
            let mblen = Self::char_len(s, pos);
            if let Some(here) = best[pos] {
                let mut has_single = false;
                self.trie.prefixes_of(&s[pos..], |len, id| {
                    let end = pos + len;
                    let cand = here.score + self.scores[id as usize];
                    let slot = &mut best[end];
                    if slot.map_or(true, |b| cand > b.score) {
                        *slot = Some(Best {
                            score: cand,
                            start: Some(pos),
                            id,
                        });
                    }
                    if len == mblen {
                        has_single = true;
                    }
                });
                if !has_single {
                    if let Some(unk) = self.unk_id {
                        let end = pos + mblen;
                        let cand = here.score + self.unk_score;
                        let slot = &mut best[end];
                        if slot.map_or(true, |b| cand > b.score) {
                            *slot = Some(Best {
                                score: cand,
                                start: Some(pos),
                                id: unk,
                            });
                        }
                    }
                }
            }
            pos += mblen;
        }
        best
    }

    /// Encodes one piece of normalized text.
    pub fn encode_piece(&self, s: &[u8]) -> Vec<TokenId> {
        if s.is_empty() {
            return Vec::new();
        }
        let best = self.lattice(s);
        let mut spans: Vec<(usize, usize, TokenId)> = Vec::new();
        let mut end = s.len();
        while end > 0 {
            let Some(b) = best[end] else {
                return Vec::new();
            };
            let start = b.start.expect("non-initial position has a start");
            spans.push((start, end, b.id));
            end = start;
        }
        spans.reverse();
        let mut out = Vec::with_capacity(spans.len());
        let mut last_unk = false;
        for (a, b, id) in spans {
            if Some(id) == self.unk_id {
                if self.byte_fallback
                    && s[a..b]
                        .iter()
                        .all(|&x| self.fallback_ids[x as usize].is_some())
                {
                    out.extend(
                        s[a..b]
                            .iter()
                            .map(|&x| self.fallback_ids[x as usize].unwrap()),
                    );
                    last_unk = false;
                    continue;
                }
                if self.fuse_unk && last_unk {
                    continue;
                }
                last_unk = true;
            } else {
                last_unk = false;
            }
            out.push(id);
        }
        out
    }

    /// Precomputes the Viterbi lattice of `s` for [`Unigram::extends_with`].
    pub fn lattice_of(&self, s: &[u8]) -> Lattice {
        Lattice {
            best: self.lattice(s),
        }
    }

    /// Fast check that `encode(s[..i] · surface(t)) == encode(s[..i]) · [t]`,
    /// where `lat` is the lattice of `s`, `i` a char boundary of `s`, and
    /// `ext` the surface of the ordinary piece `t`. Only the lattice positions
    /// past `i` are recomputed: positions up to `i` depend only on `s[..i]`.
    /// Returns `None` when the fast path does not apply.
    pub fn extends_with(
        &self,
        s: &[u8],
        lat: &Lattice,
        i: usize,
        ext: &[u8],
        t: TokenId,
    ) -> Option<bool> {
        if ext.is_empty() || self.pieces[t as usize].as_bytes() != ext || Some(t) == self.unk_id {
            return None;
        }
        lat.best.get(i)?.as_ref()?;
        let m = ext.len();
        // nb[d] is the best entry ending at i + d, for d in 1..=m.
        let mut nb: Vec<Option<Best>> = vec![None; m + 1];
        let mut buf: Vec<u8> = Vec::with_capacity(self.trie_max_len() + m);
        let lo = i.saturating_sub(self.trie_max_len());
        // Starts before i: edges that cross i, in increasing start order.
        for k in lo..i {
            let Some(here) = lat.best[k] else { continue };
            buf.clear();
            buf.extend_from_slice(&s[k..i]);
            buf.extend_from_slice(ext);
            let cross = i - k;
            self.trie.prefixes_of(&buf, |len, id| {
                if len > cross {
                    let d = len - cross;
                    let cand = here.score + self.scores[id as usize];
                    if nb[d].map_or(true, |b| cand > b.score) {
                        nb[d] = Some(Best {
                            score: cand,
                            start: Some(k),
                            id,
                        });
                    }
                }
            });
        }
        // Starts at i and inside ext.
        let mut pos = 0;
        while pos < m {
            let here = if pos == 0 { lat.best[i] } else { nb[pos] };
            let mblen = Self::char_len(ext, pos);
            if let Some(here) = here {
                let mut has_single = false;
                self.trie.prefixes_of(&ext[pos..], |len, id| {
                    let d = pos + len;
                    let cand = here.score + self.scores[id as usize];
                    if nb[d].map_or(true, |b| cand > b.score) {
                        nb[d] = Some(Best {
                            score: cand,
                            start: Some(i + pos),
                            id,
                        });
                    }
                    if len == mblen {
                        has_single = true;
                    }
                });
                if !has_single {
                    if let Some(unk) = self.unk_id {
                        let d = pos + mblen;
                        let cand = here.score + self.unk_score;
                        if nb[d].map_or(true, |b| cand > b.score) {
                            nb[d] = Some(Best {
                                score: cand,
                                start: Some(i + pos),
                                id: unk,
                            });
                        }
                    }
                }
            }
            pos += mblen;
        }
        Some(nb[m].is_some_and(|b| b.start == Some(i) && b.id == t))
    }

    /// Length in bytes of the longest piece.
    fn trie_max_len(&self) -> usize {
        self.max_piece_len
    }

    /// Total score of a token sequence (sum of piece scores).
    pub fn sequence_score(&self, ids: &[TokenId]) -> f64 {
        ids.iter().map(|&i| self.score(i)).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy() -> Unigram {
        let v = vec![
            ("<unk>".to_string(), 0.0),
            ("a".to_string(), -1.0),
            ("b".to_string(), -1.0),
            ("ab".to_string(), -1.5),
            ("abc".to_string(), -4.0),
            ("c".to_string(), -1.0),
            ("bc".to_string(), -1.0),
        ];
        Unigram::new(v, Some(0), false)
    }

    #[test]
    fn viterbi_picks_best_total_score() {
        let m = toy();
        // ab|c = -2.5, a|bc = -2.0, abc = -4.0, a|b|c = -3.0
        assert_eq!(m.encode_piece(b"abc"), vec![1, 6]);
        assert_eq!(m.encode_piece(b"ab"), vec![3]);
    }

    #[test]
    fn unknown_characters_use_unk_and_fuse() {
        let m = toy();
        assert_eq!(m.encode_piece("aéé".as_bytes()), vec![1, 0]);
    }

    #[test]
    fn prefix_closure_on_random_strings() {
        // Every prefix of a Viterbi path is the Viterbi path of its text.
        let m = toy();
        let alphabet = [b'a', b'b', b'c'];
        let mut state = 12345u64;
        for _ in 0..2000 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let len = 1 + (state >> 33) as usize % 9;
            let s: Vec<u8> = (0..len)
                .map(|i| alphabet[((state >> (i * 3 + 7)) % 3) as usize])
                .collect();
            let ids = m.encode_piece(&s);
            let mut off = 0;
            for k in 0..ids.len() {
                off += m.piece(ids[k]).len();
                assert_eq!(m.encode_piece(&s[..off]), ids[..=k].to_vec(), "{s:?}");
            }
        }
    }
}
