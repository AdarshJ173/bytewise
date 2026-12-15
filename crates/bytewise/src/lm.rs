//! Language models over tokens, and the exact byte-level view of them.
//!
//! A [`TokenLm`] gives next-token log-probabilities. [`ByteLm`] turns it into
//! a model over bytes of normalized text: the probability that the text
//! starts with a byte prefix is the total probability of the prefix's
//! [cover](crate::cover), and next-byte probabilities are ratios of prefix
//! probabilities. Model calls are memoized per context, so the token
//! sequences of a cover, which share long prefixes, cost one call per
//! distinct context.

use crate::cover::{Cover, CoverError, Coverer};
use crate::TokenId;
use std::collections::HashMap;
use std::rc::Rc;

/// A language model over token sequences.
pub trait TokenLm {
    /// Size of the output distribution (token ids are below this).
    fn vocab_size(&self) -> usize;

    /// Natural-log probabilities of the next token after `context`.
    fn next_logprobs(&mut self, context: &[TokenId]) -> Vec<f32>;
}

/// `log Σ exp(x)` over `xs`, stable; `-inf` for an empty input.
pub fn logsumexp(xs: impl IntoIterator<Item = f64>) -> f64 {
    let v: Vec<f64> = xs.into_iter().collect();
    let m = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if m == f64::NEG_INFINITY {
        return m;
    }
    m + v.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
}

/// Memoizes a [`TokenLm`] by context, and log-probabilities of token
/// sequences by prefix.
pub struct CachedLm<M> {
    lm: M,
    next: HashMap<Vec<TokenId>, Rc<[f32]>>,
    seq: HashMap<(usize, Vec<TokenId>), f64>,
    calls: usize,
}

impl<M: TokenLm> CachedLm<M> {
    /// Wraps `lm`.
    pub fn new(lm: M) -> Self {
        Self {
            lm,
            next: HashMap::new(),
            seq: HashMap::new(),
            calls: 0,
        }
    }

    /// The wrapped model.
    pub fn inner(&self) -> &M {
        &self.lm
    }

    /// Number of calls made to the wrapped model.
    pub fn calls(&self) -> usize {
        self.calls
    }

    /// Drops all memoized results.
    pub fn clear(&mut self) {
        self.next.clear();
        self.seq.clear();
    }

    /// Next-token log-probabilities after `context` (memoized).
    pub fn next_logprobs(&mut self, context: &[TokenId]) -> Rc<[f32]> {
        if let Some(v) = self.next.get(context) {
            return v.clone();
        }
        self.calls += 1;
        let v: Rc<[f32]> = self.lm.next_logprobs(context).into();
        assert_eq!(
            v.len(),
            self.lm.vocab_size(),
            "next_logprobs has the wrong length"
        );
        self.next.insert(context.to_vec(), v.clone());
        v
    }

    /// `log q(seq[start..] | seq[..start])`: the log-probability of the
    /// tokens after `start`, given the ones before. Memoized per prefix.
    pub fn seq_logprob(&mut self, seq: &[TokenId], start: usize) -> f64 {
        let mut j = seq.len();
        let mut acc = 0.0;
        while j > start {
            if let Some(&v) = self.seq.get(&(start, seq[..j].to_vec())) {
                acc = v;
                break;
            }
            j -= 1;
        }
        let j = j.max(start);
        for k in j..seq.len() {
            if acc == f64::NEG_INFINITY {
                break;
            }
            acc += self.next_logprobs(&seq[..k])[seq[k] as usize] as f64;
            self.seq.insert((start, seq[..=k].to_vec()), acc);
        }
        acc
    }
}

/// An exact byte-level language model over normalized text, built from a
/// token-level model and its tokenizer.
pub struct ByteLm<'t, M> {
    cov: Coverer<'t>,
    lm: CachedLm<M>,
    prompt: Vec<TokenId>,
    eos: Option<TokenId>,
}

impl<'t, M: TokenLm> ByteLm<'t, M> {
    /// Combines `cov` and `lm`. `prompt` is the token context every sequence
    /// starts from (usually the BOS token, or nothing); `eos` ends a text.
    pub fn new(cov: Coverer<'t>, lm: M, prompt: Vec<TokenId>, eos: Option<TokenId>) -> Self {
        Self {
            cov,
            lm: CachedLm::new(lm),
            prompt,
            eos,
        }
    }

    /// The memoizing model wrapper.
    pub fn lm(&self) -> &CachedLm<M> {
        &self.lm
    }

    /// The memoizing model wrapper, mutably.
    pub fn lm_mut(&mut self) -> &mut CachedLm<M> {
        &mut self.lm
    }

    /// The token context every sequence starts from.
    pub fn prompt(&self) -> &[TokenId] {
        &self.prompt
    }

    /// The cover engine.
    pub fn coverer(&self) -> &Coverer<'t> {
        &self.cov
    }

    fn with_prompt(&self, ctx: &[TokenId]) -> Vec<TokenId> {
        let mut v = self.prompt.clone();
        v.extend_from_slice(ctx);
        v
    }

    /// Log-probability, under the token model, of the sequences in `cover`.
    pub fn cover_logprob(&mut self, cover: &Cover) -> f64 {
        let mut terms = Vec::with_capacity(cover.branches.len() + 1);
        if cover.empty {
            terms.push(0.0);
        }
        let k = self.prompt.len();
        for b in &cover.branches {
            let ctx = self.with_prompt(&b.context);
            let lp_ctx = self.lm.seq_logprob(&ctx, k);
            if lp_ctx == f64::NEG_INFINITY {
                continue;
            }
            let next = self.lm.next_logprobs(&ctx);
            let lse = logsumexp(b.next.iter().map(|&t| next[t as usize] as f64));
            terms.push(lp_ctx + lse);
        }
        logsumexp(terms)
    }

    /// `log P(text starts with prefix)`, for normalized text.
    pub fn prefix_logprob(&mut self, prefix: &[u8]) -> Result<f64, CoverError> {
        let cover = self.cov.cover_normalized(prefix)?;
        Ok(self.cover_logprob(&cover))
    }

    /// `log P(text == prefix)`: the text ends right after `prefix`. Needs an
    /// EOS token.
    pub fn end_logprob(&mut self, prefix: &[u8]) -> Result<f64, CoverError> {
        let Some(eos) = self.eos else {
            return Ok(f64::NEG_INFINITY);
        };
        if std::str::from_utf8(prefix).is_err() {
            return Ok(f64::NEG_INFINITY);
        }
        // The only sequence for a complete text is its encoding.
        let ids = self
            .cov
            .tokenizer()
            .encode_normalized(std::str::from_utf8(prefix).unwrap());
        let ctx = self.with_prompt(&ids);
        let lp = self.lm.seq_logprob(&ctx, self.prompt.len());
        Ok(lp + self.lm.next_logprobs(&ctx)[eos as usize] as f64)
    }

    /// The sequences of `cover` with their log-probabilities `log q(t)`.
    pub fn leaf_logprobs(&mut self, cover: &Cover) -> Vec<(Vec<TokenId>, f64)> {
        let mut out = Vec::with_capacity(cover.len());
        if cover.empty {
            out.push((Vec::new(), 0.0));
        }
        let k = self.prompt.len();
        for b in &cover.branches {
            let ctx = self.with_prompt(&b.context);
            let lp_ctx = self.lm.seq_logprob(&ctx, k);
            if lp_ctx == f64::NEG_INFINITY {
                continue;
            }
            let next = self.lm.next_logprobs(&ctx);
            for &t in &b.next {
                let mut seq = b.context.clone();
                seq.push(t);
                out.push((seq, lp_ctx + next[t as usize] as f64));
            }
        }
        out
    }

    /// Samples where token-level generation should resume for text that must
    /// start with `prefix`: a sequence of the cover, drawn with probability
    /// proportional to `q`. Continuing it with ordinary token sampling from
    /// `q` yields exact samples of `q` conditioned on the text starting with
    /// `prefix`, with no prompt-boundary artifacts. `u` is a uniform draw in
    /// `[0, 1)`. Returns the tokens (without the model prompt) and the
    /// posterior probability of the chosen sequence.
    pub fn heal(&mut self, prefix: &[u8], u: f64) -> Result<(Vec<TokenId>, f64), CoverError> {
        let cover = self.cov.cover_normalized(prefix)?;
        let leaves = self.leaf_logprobs(&cover);
        let z = logsumexp(leaves.iter().map(|l| l.1));
        let mut acc = 0.0;
        let mut last = None;
        for (seq, lp) in leaves {
            let p = (lp - z).exp();
            acc += p;
            if u < acc {
                return Ok((seq, p));
            }
            last = Some((seq, p));
        }
        // Rounding: fall back to the last sequence with mass.
        last.ok_or(CoverError::Unsupported(
            "prefix has probability zero".into(),
        ))
    }

    /// Log-probabilities of each next byte after `prefix` (index 0..=255),
    /// and of the end of text (index 256), normalized by `P(prefix)`. Uses
    /// one joint cover of all one-byte extensions.
    pub fn next_byte_logprobs(&mut self, prefix: &[u8]) -> Result<Vec<f64>, CoverError> {
        let base = self.prefix_logprob(prefix)?;
        let cover = self.cov.cover_next_bytes(prefix)?;
        let mut terms: Vec<Vec<f64>> = vec![Vec::new(); 256];
        let k = self.prompt.len();
        for b in &cover.branches {
            let ctx = self.with_prompt(&b.context);
            let lp_ctx = self.lm.seq_logprob(&ctx, k);
            if lp_ctx == f64::NEG_INFINITY {
                continue;
            }
            let next = self.lm.next_logprobs(&ctx);
            let v = self.cov.tokenizer().vocab();
            let start: usize = b.context.iter().map(|&t| v.surface(t).len()).sum();
            for &t in &b.next {
                let byte = v.surface(t)[prefix.len() - start];
                terms[byte as usize].push(lp_ctx + next[t as usize] as f64);
            }
        }
        let mut out: Vec<f64> = terms.into_iter().map(|t| logsumexp(t) - base).collect();
        out.push(self.end_logprob(prefix)? - base);
        Ok(out)
    }

    /// Like [`ByteLm::next_byte_logprobs`], with one cover per byte (slow;
    /// for testing).
    pub fn next_byte_logprobs_reference(&mut self, prefix: &[u8]) -> Result<Vec<f64>, CoverError> {
        let base = self.prefix_logprob(prefix)?;
        let mut out = vec![f64::NEG_INFINITY; 257];
        let mut buf = prefix.to_vec();
        for b in 0..=255u8 {
            buf.push(b);
            if valid_utf8_prefix(&buf) {
                out[b as usize] = self.prefix_logprob(&buf)? - base;
            }
            buf.pop();
        }
        out[256] = self.end_logprob(prefix)? - base;
        Ok(out)
    }
}

/// Whether `b` is a prefix of some valid UTF-8 string.
pub fn valid_utf8_prefix(b: &[u8]) -> bool {
    match std::str::from_utf8(b) {
        Ok(_) => true,
        Err(e) => e.error_len().is_none(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logsumexp_basics() {
        assert_eq!(logsumexp([]), f64::NEG_INFINITY);
        assert!((logsumexp([0.0, 0.0]) - 2f64.ln()).abs() < 1e-12);
        assert!((logsumexp([-1000.0, -1000.0]) - (-1000.0 + 2f64.ln())).abs() < 1e-9);
    }
}
