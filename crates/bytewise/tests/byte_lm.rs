//! End-to-end exactness of the byte-level model.
//!
//! A token model that only produces canonical encodings defines a proper
//! distribution over texts, so the byte-level view must be a proper
//! distribution too: for every prefix, the next-byte probabilities and the
//! end-of-text probability sum to one, and prefix probabilities follow the
//! chain rule. We build such a model by masking a pseudo-random token model
//! to canonical continuations (decided with covers), for each synthetic
//! tokenizer family, and check both identities.

mod common;

use bytewise::cover::Coverer;
use bytewise::lm::{logsumexp, ByteLm, TokenLm};
use bytewise::tokenizer::Tokenizer;
use bytewise::TokenId;
use common::synth::{byte_level_bpe, sp_bpe, unigram, Rng};
use std::collections::HashMap;

/// A pseudo-random token model restricted to canonical continuations. The
/// EOS token is `vocab.len()`.
struct CanonicalLm<'t> {
    tok: &'t Tokenizer,
    cov: Coverer<'t>,
    seed: u64,
}

impl<'t> CanonicalLm<'t> {
    fn eos(&self) -> TokenId {
        self.tok.vocab().len() as TokenId
    }

    fn logit(&self, ctx: &[TokenId], t: TokenId) -> f64 {
        let mut h = self.seed ^ 0x9E37_79B9_7F4A_7C15;
        for &c in ctx.iter().chain([t].iter()) {
            h = (h ^ c as u64).wrapping_mul(0x100_0000_01B3);
            h ^= h >> 29;
        }
        -3.0 * (h % 1000) as f64 / 1000.0
    }
}

impl TokenLm for CanonicalLm<'_> {
    fn vocab_size(&self) -> usize {
        self.tok.vocab().len() + 1
    }

    fn next_logprobs(&mut self, ctx: &[TokenId]) -> Vec<f32> {
        let v = self.tok.vocab();
        let text = v.decode(ctx);
        let mut allowed = vec![false; self.vocab_size()];
        // ctx·[t] is canonical iff it is in the cover of text·(first byte of t).
        let mut covers = HashMap::new();
        for t in 0..v.len() as TokenId {
            let s = v.surface(t);
            if v.is_special(t) || s.is_empty() {
                continue;
            }
            let cover = covers.entry(s[0]).or_insert_with(|| {
                let mut p = text.clone();
                p.push(s[0]);
                self.cov.cover_normalized(&p).ok()
            });
            let mut seq = ctx.to_vec();
            seq.push(t);
            allowed[t as usize] = cover.as_ref().is_some_and(|c| c.contains(&seq));
        }
        // EOS only after a complete encoding.
        if let Ok(s) = std::str::from_utf8(&text) {
            allowed[self.eos() as usize] = self.tok.encode_normalized(s) == ctx;
        }
        let logits: Vec<f64> = (0..self.vocab_size() as TokenId)
            .map(|t| {
                if allowed[t as usize] {
                    self.logit(ctx, t)
                } else {
                    f64::NEG_INFINITY
                }
            })
            .collect();
        let z = logsumexp(logits.iter().copied());
        assert!(z.is_finite(), "no canonical continuation after {ctx:?}");
        logits.iter().map(|&l| (l - z) as f32).collect()
    }
}

fn check(name: &str, cfg: serde_json::Value, alphabet: &[char], seed: u64) {
    let tok = Tokenizer::from_json(&cfg).unwrap();
    let lm = CanonicalLm {
        tok: &tok,
        cov: Coverer::new(&tok).unwrap(),
        seed,
    };
    let eos = lm.eos();
    let mut blm = ByteLm::new(Coverer::new(&tok).unwrap(), lm, Vec::new(), Some(eos));
    let mut rng = Rng(seed);
    let mut worst = 0f64;
    for _ in 0..12 {
        let len = 1 + rng.below(6);
        let raw: String = (0..len)
            .map(|_| alphabet[rng.below(alphabet.len())])
            .collect();
        let norm = tok.normalize(&raw).into_bytes();
        let mut chain = 0.0;
        for p in 0..=norm.len() {
            let prefix = &norm[..p];
            let lp = blm.prefix_logprob(prefix).unwrap();
            assert!(
                (lp - chain).abs() < 1e-4,
                "{name}: chain rule at {prefix:?}: {lp} vs {chain}"
            );
            let next = blm.next_byte_logprobs(prefix).unwrap();
            let slow = blm.next_byte_logprobs_reference(prefix).unwrap();
            for b in 0..257 {
                let (x, y) = (next[b].exp(), slow[b].exp());
                assert!(
                    (x - y).abs() < 1e-6,
                    "{name}: joint next-byte cover differs at {b}: {x} vs {y}"
                );
            }
            let total = logsumexp(next.iter().copied()).exp();
            worst = worst.max((total - 1.0).abs());
            assert!(
                (total - 1.0).abs() < 1e-4,
                "{name}: next-byte mass after {:?} is {total}",
                String::from_utf8_lossy(prefix)
            );
            if p < norm.len() {
                chain += next[norm[p] as usize];
            }
            check_healing(&tok, &mut blm, prefix, &next, eos);
        }
    }
    eprintln!(
        "{name}: max |Σ P(next byte) − 1| = {worst:.2e}, {} model calls",
        blm.lm().calls()
    );
}

/// Healing posterior: resuming from a cover sequence drawn ∝ q gives the
/// same next-byte distribution as the byte-level model.
fn check_healing(
    tok: &Tokenizer,
    blm: &mut ByteLm<'_, CanonicalLm<'_>>,
    prefix: &[u8],
    want: &[f64],
    eos: TokenId,
) {
    let cover = blm.coverer().cover_normalized(prefix).unwrap();
    let leaves = blm.leaf_logprobs(&cover);
    let z = logsumexp(leaves.iter().map(|l| l.1));
    let mut got = vec![0.0f64; 257];
    for (seq, lp) in leaves {
        let w = (lp - z).exp();
        let text = tok.vocab().decode(&seq);
        if text.len() > prefix.len() {
            got[text[prefix.len()] as usize] += w;
        } else {
            let next = blm.lm_mut().next_logprobs(&seq);
            for (t, &l) in next.iter().enumerate() {
                let pr = w * (l as f64).exp();
                if pr == 0.0 {
                    continue;
                }
                if t as TokenId == eos {
                    got[256] += pr;
                } else {
                    got[tok.vocab().surface(t as TokenId)[0] as usize] += pr;
                }
            }
        }
    }
    for b in 0..257 {
        let w = want[b].exp();
        assert!(
            (got[b] - w).abs() < 1e-5,
            "healing: byte {b} after {prefix:?}: {} vs {w}",
            got[b]
        );
    }
}

#[test]
fn byte_level_bpe_gpt2() {
    check(
        "bl-bpe/gpt2",
        byte_level_bpe(1, None, 30, false),
        &['a', 'b', ' ', 'é'],
        1,
    );
}

#[test]
fn byte_level_bpe_ignore_merges() {
    let cfg = byte_level_bpe(2, Some(r" ?\p{L}+|\s+(?!\S)|\s+"), 30, true);
    check("bl-bpe/ignore-merges", cfg, &['a', 'b', ' ', 'é'], 2);
}

#[test]
fn sentencepiece_bpe() {
    check("sp-bpe", sp_bpe(3, 25), &['a', 'b', 'c', ' ', 'é'], 3);
}

#[test]
fn unigram_metaspace() {
    check(
        "unigram/split",
        unigram(4, 25, true),
        &['a', 'b', ' ', 'é'],
        4,
    );
}

#[test]
fn unigram_whole_text() {
    check(
        "unigram/nosplit",
        unigram(5, 25, false),
        &['a', 'b', ' ', 'é'],
        5,
    );
}
