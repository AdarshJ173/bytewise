//! A byte trie over token byte strings.
//!
//! Two queries drive every covering algorithm in this crate:
//!
//! * [`ByteTrie::prefixes_of`]: all tokens whose bytes are a prefix of a given
//!   string (used to walk forward through a string token by token);
//! * [`ByteTrie::extensions_of`]: all tokens whose bytes *start with* a given
//!   string (used to find the final token that straddles the end of a prompt).
//!
//! Several token ids may share the same byte string (for example a
//! SentencePiece byte-fallback token `<0x41>` and the ordinary token `A`), so
//! each node stores a list of ids.

use crate::TokenId;

#[derive(Clone, Debug, Default)]
struct Node {
    /// Children sorted by edge byte.
    children: Vec<(u8, u32)>,
    /// Token ids whose byte string ends exactly at this node.
    tokens: Vec<TokenId>,
    /// Total number of token ids in this subtree (including this node).
    subtree_tokens: u32,
}

/// A trie mapping byte strings to token ids.
#[derive(Clone, Debug)]
pub struct ByteTrie {
    nodes: Vec<Node>,
}

impl Default for ByteTrie {
    fn default() -> Self {
        Self::new()
    }
}

impl ByteTrie {
    /// Creates an empty trie.
    pub fn new() -> Self {
        Self {
            nodes: vec![Node::default()],
        }
    }

    /// Builds a trie from `(bytes, id)` pairs. Empty byte strings are ignored.
    pub fn from_tokens<'a>(tokens: impl IntoIterator<Item = (&'a [u8], TokenId)>) -> Self {
        let mut t = Self::new();
        for (b, id) in tokens {
            t.insert(b, id);
        }
        t.finalize();
        t
    }

    fn child(&self, node: u32, byte: u8) -> Option<u32> {
        let ch = &self.nodes[node as usize].children;
        ch.binary_search_by_key(&byte, |&(b, _)| b)
            .ok()
            .map(|i| ch[i].1)
    }

    /// Inserts a token. Call [`ByteTrie::finalize`] after the last insertion.
    pub fn insert(&mut self, bytes: &[u8], id: TokenId) {
        if bytes.is_empty() {
            return;
        }
        let mut cur = 0u32;
        for &b in bytes {
            cur = match self.child(cur, b) {
                Some(n) => n,
                None => {
                    let n = self.nodes.len() as u32;
                    self.nodes.push(Node::default());
                    let ch = &mut self.nodes[cur as usize].children;
                    let pos = ch.partition_point(|&(x, _)| x < b);
                    ch.insert(pos, (b, n));
                    n
                }
            };
        }
        let toks = &mut self.nodes[cur as usize].tokens;
        if !toks.contains(&id) {
            toks.push(id);
            toks.sort_unstable();
        }
    }

    /// Recomputes subtree counts. Children are always created after their
    /// parent, so a reverse pass over node indices is a valid post-order.
    pub fn finalize(&mut self) {
        for i in (0..self.nodes.len()).rev() {
            let mut n = self.nodes[i].tokens.len() as u32;
            for &(_, c) in &self.nodes[i].children {
                n += self.nodes[c as usize].subtree_tokens;
            }
            self.nodes[i].subtree_tokens = n;
        }
    }

    /// Number of trie nodes.
    pub fn num_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Exact lookup.
    pub fn get(&self, bytes: &[u8]) -> &[TokenId] {
        match self.walk(bytes) {
            Some(n) => &self.nodes[n as usize].tokens,
            None => &[],
        }
    }

    fn walk(&self, bytes: &[u8]) -> Option<u32> {
        let mut cur = 0u32;
        for &b in bytes {
            cur = self.child(cur, b)?;
        }
        Some(cur)
    }

    /// Calls `f(len, id)` for every token whose bytes equal `s[..len]`, in
    /// increasing `len`.
    pub fn prefixes_of(&self, s: &[u8], mut f: impl FnMut(usize, TokenId)) {
        let mut cur = 0u32;
        for (i, &b) in s.iter().enumerate() {
            match self.child(cur, b) {
                Some(n) => cur = n,
                None => return,
            }
            for &id in &self.nodes[cur as usize].tokens {
                f(i + 1, id);
            }
        }
    }

    /// Calls `f(id, token_len)` for every token whose bytes start with `s`
    /// (including tokens equal to `s`). `s` must be non-empty.
    pub fn extensions_of(&self, s: &[u8], mut f: impl FnMut(TokenId, usize)) {
        debug_assert!(!s.is_empty());
        let Some(start) = self.walk(s) else { return };
        let mut stack = vec![(start, s.len())];
        while let Some((n, depth)) = stack.pop() {
            let node = &self.nodes[n as usize];
            for &id in &node.tokens {
                f(id, depth);
            }
            for &(_, c) in node.children.iter().rev() {
                stack.push((c, depth + 1));
            }
        }
    }

    /// Number of tokens whose bytes start with `s`.
    pub fn count_extensions(&self, s: &[u8]) -> usize {
        match self.walk(s) {
            Some(n) => self.nodes[n as usize].subtree_tokens as usize,
            None => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trie() -> ByteTrie {
        let toks: Vec<(&[u8], TokenId)> = vec![
            (b"a", 0),
            (b"ab", 1),
            (b"abc", 2),
            (b"b", 3),
            (b"abd", 4),
            (b"A", 5),
            (b"A", 6),
        ];
        ByteTrie::from_tokens(toks)
    }

    #[test]
    fn exact_lookup_handles_duplicates() {
        let t = trie();
        assert_eq!(t.get(b"A"), &[5, 6]);
        assert_eq!(t.get(b"ab"), &[1]);
        assert!(t.get(b"zz").is_empty());
    }

    #[test]
    fn prefixes_in_length_order() {
        let t = trie();
        let mut v = vec![];
        t.prefixes_of(b"abcx", |l, id| v.push((l, id)));
        assert_eq!(v, vec![(1, 0), (2, 1), (3, 2)]);
    }

    #[test]
    fn extensions_enumerate_subtree() {
        let t = trie();
        let mut v = vec![];
        t.extensions_of(b"ab", |id, l| v.push((id, l)));
        v.sort();
        assert_eq!(v, vec![(1, 2), (2, 3), (4, 3)]);
        assert_eq!(t.count_extensions(b"ab"), 3);
        assert_eq!(t.count_extensions(b"a"), 4);
        assert_eq!(t.count_extensions(b"q"), 0);
    }
}
