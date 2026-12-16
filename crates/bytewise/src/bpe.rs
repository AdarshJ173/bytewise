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
use rustc_hash::FxHashMap;
use std::collections::HashMap;

/// A BPE model.
#[derive(Clone, Debug)]
pub struct Bpe {
    /// Token string -> id.
    vocab: HashMap<String, TokenId>,
    /// (left, right) -> (rank, merged).
    merges: FxHashMap<(TokenId, TokenId), (u32, TokenId)>,
    byte_level: bool,
    /// For byte-level models: id of each byte's base token.
    byte_ids: Vec<Option<TokenId>>,
    /// For byte fallback: id of `<0xAB>` for each byte.
    fallback_ids: Vec<Option<TokenId>>,
    byte_fallback: bool,
    unk: Option<TokenId>,
    fuse_unk: bool,
    ignore_merges: bool,
    /// Merge trees for [`Bpe::pair_valid`], built on first use.
    trees: std::sync::OnceLock<Option<MergeTrees>>,
}

/// Each token's place in the merge order and the merge that produced it.
#[derive(Clone, Debug)]
struct MergeTrees {
    /// Base symbols get `0..n_base`; a merged token gets `n_base + rank` of
    /// the last merge that builds it from its string; `u32::MAX` for tokens
    /// no merge produces. Only meaningful for tokens that encode to
    /// themselves, the only ones [`Bpe::pair_valid`] is defined for.
    key: Vec<u32>,
    /// The (left, right) halves of a merged token; a base symbol is its own
    /// halves.
    split: Vec<(TokenId, TokenId)>,
    n_base: u32,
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
        let mut m = FxHashMap::with_capacity_and_hasher(merges.len(), Default::default());
        for (rank, (a, b)) in merges.iter().enumerate() {
            let ia = *vocab
                .get(a)
                .ok_or_else(|| BpeError(format!("merge token {a:?} not in vocab")))?;
            let ib = *vocab
                .get(b)
                .ok_or_else(|| BpeError(format!("merge token {b:?} not in vocab")))?;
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
        // Some byte-level vocabularies (BLOOM, SmolLM2) omit bytes that never
        // occur in their training data, such as 0xC0 or 0xF5..=0xFF. As in the
        // reference implementation, such bytes become the unknown token, or are
        // dropped when there is none; see `represents_byte`.
        let fallback_ids = (0..256)
            .map(|b| vocab.get(&format!("<0x{b:02X}>")).copied())
            .collect::<Vec<_>>();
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
            trees: std::sync::OnceLock::new(),
        })
    }

    fn build_trees(&self) -> Option<MergeTrees> {
        let n = self.vocab.values().max().map_or(0, |&m| m as usize + 1);
        let mut key = vec![u32::MAX; n];
        let mut split: Vec<(TokenId, TokenId)> = (0..n as TokenId).map(|t| (t, t)).collect();
        // Base symbols: one per character of a vocabulary string (byte-level
        // strings spell bytes with one character each).
        let mut base: Vec<TokenId> = self
            .vocab
            .iter()
            .filter(|(s, _)| s.chars().count() == 1)
            .map(|(_, &t)| t)
            .collect();
        base.sort_unstable();
        for (k, &t) in base.iter().enumerate() {
            key[t as usize] = k as u32;
        }
        let n_base = base.len() as u32;
        // A merged token's halves are those of the last merge that builds it
        // from its own string. Most tokens are produced by one merge, which
        // must be that one; tokens produced by several (Llama 3, Qwen) are
        // merged from their string to find it.
        let mut producers = vec![0u8; n];
        let mut only: Vec<(u32, TokenId, TokenId)> = vec![(0, 0, 0); n];
        for (&(a, b), &(r, ab)) in &self.merges {
            let c = &mut producers[ab as usize];
            *c = c.saturating_add(1);
            only[ab as usize] = (r, a, b);
        }
        for t in 0..n {
            if key[t] == u32::MAX && producers[t] == 1 {
                let (r, a, b) = only[t];
                key[t] = n_base + r;
                split[t] = (a, b);
            }
        }
        let mut buf = [0u8; 4];
        for (string, &t) in &self.vocab {
            if key[t as usize] != u32::MAX || producers[t as usize] < 2 {
                continue;
            }
            let Some(mut syms) = string
                .chars()
                .map(|c| self.vocab.get(c.encode_utf8(&mut buf) as &str).copied())
                .collect::<Option<Vec<TokenId>>>()
            else {
                continue;
            };
            let mut last = None;
            loop {
                let mut best: Option<(u32, usize, TokenId)> = None;
                for i in 0..syms.len().saturating_sub(1) {
                    if let Some((rank, id)) = self.merge(syms[i], syms[i + 1]) {
                        if best.map_or(true, |(r, _, _)| rank < r) {
                            best = Some((rank, i, id));
                        }
                    }
                }
                let Some((rank, i, id)) = best else { break };
                last = Some((rank, syms[i], syms[i + 1]));
                syms[i] = id;
                syms.remove(i + 1);
            }
            if let (Some((rank, a, b)), [only]) = (last, syms.as_slice()) {
                if *only == t {
                    key[t as usize] = n_base + rank;
                    split[t as usize] = (a, b);
                }
            }
        }
        Some(MergeTrees { key, split, n_base })
    }

    /// Whether merging `surface(a) · surface(b)` gives `[a, b]`, for tokens
    /// that each encode to themselves alone, without re-merging bytes: walk
    /// down the right spine of `a` and the left spine of `b`, and fail if a
    /// merge across the boundary would come before the merges that built
    /// the halves (the check of GitHub's `bpe` crate, on merge ranks).
    /// `None` when the merge trees are unavailable or a token is not in them.
    pub fn pair_valid(&self, a: TokenId, b: TokenId) -> Option<bool> {
        let tr = self.trees.get_or_init(|| self.build_trees()).as_ref()?;
        let key = |t: TokenId| tr.key.get(t as usize).copied().filter(|&k| k != u32::MAX);
        let (mut a, mut b) = (a, b);
        key(a)?;
        key(b)?;
        let mut limit = u32::MAX;
        loop {
            if let Some(&(rank, _)) = self.merges.get(&(a, b)) {
                if tr.n_base + rank < limit {
                    return Some(false);
                }
            }
            let (ka, kb) = (key(a)?, key(b)?);
            if ka > kb {
                limit = ka;
                a = tr.split[a as usize].1;
                if key(a)? == limit {
                    limit = kb + 1;
                    b = tr.split[b as usize].0;
                    if key(b)? + 1 == limit {
                        return Some(true);
                    }
                }
            } else {
                limit = kb + 1;
                b = tr.split[b as usize].0;
                if key(b)? + 1 == limit {
                    limit = ka;
                    a = tr.split[a as usize].1;
                    if key(a)? == limit {
                        return Some(true);
                    }
                }
            }
        }
    }

    /// Whether the model uses the byte-level alphabet.
    pub fn is_byte_level(&self) -> bool {
        self.byte_level
    }

    /// Whether a byte has a base token of its own. A byte-level model without
    /// one cannot round-trip text containing that byte.
    pub fn represents_byte(&self, b: u8) -> bool {
        !self.byte_level || self.byte_ids[b as usize].is_some()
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
            let mut last_unk = false;
            for &b in piece {
                match self.byte_ids[b as usize] {
                    Some(id) => {
                        out.push(id);
                        last_unk = false;
                    }
                    None => self.push_unknown(&[b], &mut out, &mut last_unk),
                }
            }
            return out;
        }
        let mut buf = [0u8; 4];
        let mut last_unk = false;
        let mut rest = piece;
        while !rest.is_empty() {
            // Decode one char; bytes that do not form a valid char (e.g. the
            // incomplete last char of a prefix) fall back to byte tokens.
            let (valid, bad) = match std::str::from_utf8(rest) {
                Ok(s) => (s, 0),
                Err(e) => {
                    let v = std::str::from_utf8(&rest[..e.valid_up_to()]).expect("valid prefix");
                    (v, e.error_len().unwrap_or(rest.len() - e.valid_up_to()))
                }
            };
            for c in valid.chars() {
                let cs = c.encode_utf8(&mut buf);
                if let Some(&id) = self.vocab.get(&*cs) {
                    out.push(id);
                    last_unk = false;
                } else {
                    self.push_unknown(cs.as_bytes(), &mut out, &mut last_unk);
                }
            }
            let tail = &rest[valid.len()..valid.len() + bad];
            if !tail.is_empty() {
                self.push_unknown(tail, &mut out, &mut last_unk);
            }
            rest = &rest[valid.len() + bad..];
        }
        out
    }

    /// Emits byte-fallback tokens for `bytes`, or the unknown token.
    fn push_unknown(&self, bytes: &[u8], out: &mut Vec<TokenId>, last_unk: &mut bool) {
        if self.byte_fallback
            && bytes
                .iter()
                .all(|&b| self.fallback_ids[b as usize].is_some())
        {
            out.extend(
                bytes
                    .iter()
                    .map(|&b| self.fallback_ids[b as usize].unwrap()),
            );
            *last_unk = false;
        } else if let Some(u) = self.unk {
            if !(self.fuse_unk && *last_unk) {
                out.push(u);
            }
            *last_unk = true;
        }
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

    /// Encodes one piece with merges only, ignoring the `ignore_merges`
    /// whole-piece shortcut. Unlike [`Bpe::encode_piece`] this encoding is
    /// prefix-closed: every prefix of an encoding is the encoding of the text
    /// it covers.
    pub fn encode_piece_merges(&self, piece: &[u8]) -> Vec<TokenId> {
        self.apply_merges(self.initial_symbols(piece))
    }

    /// Whether whole pieces found in the vocabulary skip merging.
    pub fn ignores_merges(&self) -> bool {
        self.ignore_merges
    }

    /// Applies merges to a symbol sequence (lowest rank first, leftmost on ties).
    pub fn apply_merges(&self, syms: Vec<TokenId>) -> Vec<TokenId> {
        if syms.len() <= 24 {
            self.apply_merges_scan(syms)
        } else {
            self.apply_merges_heap(syms)
        }
    }

    /// Quadratic scan: best for short pieces.
    fn apply_merges_scan(&self, mut syms: Vec<TokenId>) -> Vec<TokenId> {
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

    /// `O(n log n)` merging with a priority queue over a linked list. Symbols
    /// keep their original start index, so "leftmost on ties" is "smallest
    /// index", as with the scan.
    fn apply_merges_heap(&self, syms: Vec<TokenId>) -> Vec<TokenId> {
        use std::cmp::Reverse;
        use std::collections::BinaryHeap;
        let n = syms.len();
        let mut sym = syms;
        let mut alive = vec![true; n];
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut next: Vec<usize> = (1..=n).collect();
        // (rank, left index, left id, right id)
        let mut heap = BinaryHeap::new();
        for i in 0..n.saturating_sub(1) {
            if let Some((rank, _)) = self.merge(sym[i], sym[i + 1]) {
                heap.push(Reverse((rank, i, sym[i], sym[i + 1])));
            }
        }
        while let Some(Reverse((rank, i, a, b))) = heap.pop() {
            let j = next[i];
            if !alive[i] || j >= n || sym[i] != a || sym[j] != b {
                continue;
            }
            let (r, id) = self.merge(a, b).expect("queued pair merges");
            debug_assert_eq!(r, rank);
            sym[i] = id;
            alive[j] = false;
            next[i] = next[j];
            if next[j] < n {
                prev[next[j]] = i;
            }
            let p = prev[i];
            if p < n {
                if let Some((r, _)) = self.merge(sym[p], id) {
                    heap.push(Reverse((r, p, sym[p], id)));
                }
            }
            if next[i] < n {
                if let Some((r, _)) = self.merge(id, sym[next[i]]) {
                    heap.push(Reverse((r, i, id, sym[next[i]])));
                }
            }
        }
        (0..n).filter(|&i| alive[i]).map(|i| sym[i]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy() -> Bpe {
        let toks = ["a", "b", "c", "ab", "bc", "abc", "aa"];
        let vocab: HashMap<String, TokenId> = toks
            .iter()
            .enumerate()
            .map(|(i, t)| (t.to_string(), i as TokenId))
            .collect();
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

    #[test]
    fn heap_merging_matches_scan() {
        let m = toy();
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..2000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let len = (x % 60) as usize;
            let mut syms = Vec::with_capacity(len);
            for k in 0..len {
                syms.push(((x >> (k % 60)) % 3) as TokenId);
            }
            assert_eq!(m.apply_merges_heap(syms.clone()), m.apply_merges_scan(syms));
        }
    }
}
