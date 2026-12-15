//! The normalization boundary: which normalized prefixes a raw prompt allows.
//!
//! A byte-level LM built from a tokenizer lives in the *normalized* space. For
//! a raw prompt `s` the event "the raw text starts with `s`" is
//! `{N(s·x) : x}`, and for most normalizers that is simply "the normalized
//! text starts with `N(s)`". Unicode NFC is the exception: text after the
//! prompt can compose with its last characters. `e` followed by U+0301
//! normalizes to `é`, so `N("caf") · "e"` is *not* a prefix of
//! `N("cafe\u{301}")`, and a Hangul leading consonant (L jamo) followed by a
//! vowel becomes a syllable.
//!
//! [`nfc_tail_alternatives`] gives, for an NFC-normalized prompt, a
//! prefix-free set of strings whose prefix events partition `{NFC(s·x)}`.
//! The cases handled exactly cover every prompt whose last normalization
//! segment composes to a single character with no combining marks in its
//! decomposition (letters, digits, CJK, Hangul syllables and jamo, ...).
//! Others get the single alternative `NFC(s)`, a lower bound.

use rustc_hash::FxHashMap;
use std::sync::OnceLock;
use unicode_normalization::char::{canonical_combining_class, decompose_canonical};
use unicode_normalization::{is_nfc_quick, IsNormalized, UnicodeNormalization};

/// Alternatives for the normalized continuation of a prompt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Alternatives {
    /// Prefix-free strings. The event "the raw text starts with the prompt"
    /// is the union of the events "the normalized text starts with `a`".
    pub alternatives: Vec<String>,
    /// Whether the union is exactly the prompt event. If false the single
    /// alternative is a subset of it (a lower bound on the probability).
    pub exact: bool,
}

/// Whether a normalization segment can start at `c`: nothing before `c` can
/// compose with or reorder around it.
pub fn is_nfc_boundary(c: char) -> bool {
    canonical_combining_class(c) == 0
        && matches!(is_nfc_quick(std::iter::once(c)), IsNormalized::Yes)
}

fn nfd_of(c: char) -> String {
    let mut s = String::new();
    decompose_canonical(c, |d| s.push(d));
    s
}

/// NFC-stable characters with a multi-character canonical decomposition,
/// keyed by the first character of the decomposition.
fn composites() -> &'static FxHashMap<char, Vec<(char, String)>> {
    static MAP: OnceLock<FxHashMap<char, Vec<(char, String)>>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut m: FxHashMap<char, Vec<(char, String)>> = FxHashMap::default();
        for u in 0..0x3_0000u32 {
            let Some(c) = char::from_u32(u) else { continue };
            let d = nfd_of(c);
            if d.chars().count() < 2 {
                continue;
            }
            // Composition exclusions and singletons never appear in NFC text.
            if !matches!(is_nfc_quick(std::iter::once(c)), IsNormalized::Yes) {
                continue;
            }
            let first = d.chars().next().unwrap();
            m.entry(first).or_default().push((c, d));
        }
        m
    })
}

/// The alternatives for an NFC prompt `s` (raw, not yet normalized).
///
/// Only the last normalization segment of `s` matters: `NFC(s·x) =
/// NFC(head) · NFC(tail·x)`, where `tail` starts at the last
/// [`is_nfc_boundary`] character. If `NFC(tail)` is one character `d` whose
/// decomposition has no combining marks, the first character of
/// `NFC(tail·x)` is `d` or a composite whose decomposition extends that of
/// `d`, and every such composite occurs for some `x`.
pub fn nfc_tail_alternatives(s: &str) -> Alternatives {
    let cut = s
        .char_indices()
        .filter(|&(_, c)| is_nfc_boundary(c))
        .map(|(i, _)| i)
        .next_back()
        .unwrap_or(0);
    let head: String = s[..cut].nfc().collect();
    let tail: String = s[cut..].nfc().collect();
    let mut chars = tail.chars();
    let (Some(d), None) = (chars.next(), chars.next()) else {
        let exact = tail.is_empty();
        return Alternatives {
            alternatives: vec![head + &tail],
            exact,
        };
    };
    let dd = nfd_of(d);
    if dd.chars().any(|c| canonical_combining_class(c) != 0) {
        return Alternatives {
            alternatives: vec![head + &tail],
            exact: false,
        };
    }
    let mut alternatives = vec![format!("{head}{d}")];
    if let Some(list) = composites().get(&dd.chars().next().unwrap()) {
        for (e, ed) in list {
            if ed.len() > dd.len() && ed.starts_with(&dd) {
                alternatives.push(format!("{head}{e}"));
            }
        }
    }
    Alternatives {
        alternatives,
        exact: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alts(s: &str) -> Alternatives {
        nfc_tail_alternatives(s)
    }

    #[test]
    fn plain_ascii_letter_extends_to_accented_letters() {
        let a = alts("cafe");
        assert!(a.exact);
        assert_eq!(a.alternatives[0], "cafe");
        for want in ["café", "cafè", "cafê", "cafë", "cafẹ", "cafế"] {
            assert!(a.alternatives.contains(&want.to_string()), "{want}");
        }
        assert!(!a.alternatives.contains(&"cafa".to_string()));
    }

    #[test]
    fn characters_nothing_composes_with_are_single() {
        for s in ["hello ", "a.", "数", "1"] {
            let a = alts(s);
            assert!(a.exact, "{s:?}");
            assert_eq!(a.alternatives, vec![s.to_string()], "{s:?}");
        }
    }

    #[test]
    fn hangul_jamo() {
        // L jamo: every LV and LVT syllable with that L.
        let a = alts("\u{1100}");
        assert!(a.exact);
        assert_eq!(a.alternatives.len(), 1 + 21 + 21 * 27);
        // L V composes to LV, which can still take a T.
        let a = alts("\u{1100}\u{1161}");
        assert!(a.exact);
        assert_eq!(a.alternatives[0], "가");
        assert_eq!(a.alternatives.len(), 28);
        // LVT is final.
        let a = alts("각");
        assert_eq!(a.alternatives, vec!["각".to_string()]);
    }

    #[test]
    fn marks_are_a_lower_bound() {
        let a = alts("cafe\u{301}");
        assert!(!a.exact);
        assert_eq!(a.alternatives, vec!["café".to_string()]);
        assert!(alts("").exact);
    }

    /// Brute force over a small alphabet of starters, marks and jamo: every
    /// `NFC(s·x)` starts with exactly one alternative, and every alternative
    /// is reached by some `x`.
    #[test]
    fn brute_force_partition() {
        let alphabet = [
            'a', 'e', 'o', ' ', '\u{301}', '\u{302}', '\u{323}', '\u{308}', '\u{1100}', '\u{1161}',
            '\u{11A8}', 'é', '가', 'ẹ', '\u{0B47}', '\u{0B3E}', '\u{0B57}',
        ];
        let mut strings = vec![String::new()];
        let mut frontier = vec![String::new()];
        for _ in 0..3 {
            let mut next = Vec::new();
            for s in &frontier {
                for &c in &alphabet {
                    next.push(format!("{s}{c}"));
                }
            }
            strings.extend(next.iter().cloned());
            frontier = next;
        }
        let mut exact = 0;
        for s in &strings {
            let a = alts(s);
            for (i, x) in a.alternatives.iter().enumerate() {
                for (j, y) in a.alternatives.iter().enumerate() {
                    assert!(
                        i == j || !y.starts_with(x.as_str()),
                        "{s:?}: not prefix-free"
                    );
                }
            }
            for x in strings.iter().filter(|x| x.chars().count() <= 2) {
                let t: String = format!("{s}{x}").nfc().collect();
                let hits = a
                    .alternatives
                    .iter()
                    .filter(|p| t.starts_with(p.as_str()))
                    .count();
                if a.exact {
                    assert_eq!(hits, 1, "{s:?} + {x:?} -> {t:?}: {:?}", a.alternatives);
                } else {
                    assert!(hits <= 1);
                }
            }
            if a.exact {
                exact += 1;
                // Reachability: NFC(s · rest of the alternative's NFD) starts with it.
                let n = alts(s).alternatives[0].clone();
                let base: String = n.nfd().collect();
                for alt in &a.alternatives {
                    let full: String = alt.nfd().collect();
                    let common = base.len().min(full.len());
                    let k = (0..=common)
                        .rev()
                        .find(|&k| base.is_char_boundary(k) && base[..k] == full[..k])
                        .unwrap();
                    let x = &full[k..];
                    let t: String = format!("{s}{x}").nfc().collect();
                    assert!(t.starts_with(alt.as_str()), "{s:?}: {alt:?} unreachable");
                }
            }
        }
        assert!(exact * 3 > strings.len(), "{exact} of {}", strings.len());
    }
}
