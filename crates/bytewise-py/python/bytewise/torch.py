"""Exact byte-level language modeling on top of a PyTorch causal LM.

The probability that a text starts with a byte prefix ``p`` is the total
probability the token model assigns to the prefix's *cover*: for each branch
``(context, next)`` it is ``q(context) * sum_{t in next} q(t | context)``.
One forward pass over a context yields both factors, so a cover costs one
model call per branch (usually one or two).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ._bytewise import Coverer, Tokenizer

Text = Union[str, bytes]


def logsumexp(xs: Sequence[float]) -> float:
    xs = [x for x in xs if x != -math.inf]
    if not xs:
        return -math.inf
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


class ByteLM:
    """A causal LM viewed as an exact model over bytes of normalized text.

    Args:
        model: a ``transformers`` causal LM (anything returning ``.logits``).
        tokenizer: a :class:`bytewise.Tokenizer` matching the model.
        prompt: token ids every sequence starts from, e.g. ``[bos]``. Must be
            non-empty for models that cannot score a first token from nothing.
        eos: end-of-text token id (for :meth:`end_logprob`).
        batch_size: contexts per forward pass.
    """

    def __init__(
        self,
        model,
        tokenizer: Tokenizer,
        prompt: Sequence[int],
        eos: Optional[int] = None,
        batch_size: int = 8,
        device: Optional[Union[str, torch.device]] = None,
    ):
        if not prompt:
            raise ValueError("prompt must hold at least one token (e.g. BOS)")
        self.model = model
        self.tok = tokenizer
        self.cov = Coverer(tokenizer)
        self.prompt = list(prompt)
        self.eos = eos
        self.batch_size = batch_size
        self.device = device or next(model.parameters()).device
        self._memo: Dict[Tuple[int, ...], Tuple[float, np.ndarray]] = {}
        self.forward_tokens = 0

    # -- token-level scoring -------------------------------------------------

    @torch.no_grad()
    def score_contexts(self, contexts: Sequence[Sequence[int]]) -> List[Tuple[float, np.ndarray]]:
        """For each context (without the prompt): ``(log q(context),
        log q(. | context))``. Memoized."""
        keys = [tuple(c) for c in contexts]
        todo = sorted({k for k in keys if k not in self._memo}, key=len)
        for i in range(0, len(todo), self.batch_size):
            batch = todo[i : i + self.batch_size]
            seqs = [self.prompt + list(k) for k in batch]
            n = max(len(s) for s in seqs)
            ids = torch.zeros((len(seqs), n), dtype=torch.long)
            mask = torch.zeros((len(seqs), n), dtype=torch.long)
            for r, s in enumerate(seqs):
                ids[r, : len(s)] = torch.tensor(s)
                mask[r, : len(s)] = 1
            out = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device))
            logp = torch.log_softmax(out.logits.float(), dim=-1).cpu()
            self.forward_tokens += int(mask.sum())
            for r, (k, s) in enumerate(zip(batch, seqs)):
                p = len(self.prompt)
                tgt = torch.tensor(s[p:], dtype=torch.long)
                lp = float(logp[r, p - 1 : len(s) - 1].gather(1, tgt[:, None]).sum()) if len(tgt) else 0.0
                self._memo[k] = (lp, logp[r, len(s) - 1].numpy())
        return [self._memo[k] for k in keys]

    def clear_cache(self) -> None:
        self._memo.clear()

    # -- byte-level probabilities -------------------------------------------

    def _norm(self, text: Text) -> bytes:
        if isinstance(text, bytes):
            return text
        return self.tok.normalize(text).encode("utf-8")

    def cover_logprob(self, branches, empty: bool = False) -> float:
        terms = [0.0] if empty else []
        scored = self.score_contexts([c for c, _ in branches])
        for (ctx, nxt), (lp, logq) in zip(branches, scored):
            terms.append(lp + logsumexp(logq[nxt].astype(np.float64).tolist()))
        return logsumexp(terms)

    def prefix_logprob(self, prefix: Text) -> float:
        """``log P(text starts with prefix)``. ``str`` prefixes are normalized
        first; ``bytes`` are taken as already normalized."""
        empty, branches = self.cov.cover(self._norm(prefix))
        return self.cover_logprob(branches, empty)

    def end_logprob(self, text: Text) -> float:
        """``log P(text is exactly this)``; needs ``eos``."""
        if self.eos is None:
            return -math.inf
        try:
            norm = self._norm(text).decode("utf-8")
        except UnicodeDecodeError:  # a text cannot end inside a character
            return -math.inf
        ids = self.tok.encode_normalized(norm)
        ((lp, logq),) = self.score_contexts([ids])
        return lp + float(logq[self.eos])

    def conditional_logprob(self, prompt: str, continuation: str) -> float:
        """``log P(text starts with prompt + continuation | starts with prompt)``,
        exact at any prompt boundary."""
        p = self._norm(prompt)
        pc = self._norm(prompt + continuation)
        if not pc.startswith(p):
            raise ValueError("normalization of prompt is not a prefix of prompt + continuation")
        return self.prefix_logprob(pc) - self.prefix_logprob(p)

    def next_byte_logprobs(self, prefix: Text) -> np.ndarray:
        """Log-probabilities of the 256 next bytes and of the end of text
        (index 256), given the prefix."""
        p = self._norm(prefix)
        base = self.prefix_logprob(p)
        branches = self.cov.cover_next_bytes(p)
        scored = self.score_contexts([c for c, _ in branches])
        terms: List[List[float]] = [[] for _ in range(256)]
        for (ctx, nxt), (lp, logq) in zip(branches, scored):
            start = len(self.tok.decode_bytes(ctx))
            for t in nxt:
                b = self.tok.token_bytes(t)[len(p) - start]
                terms[b].append(lp + float(logq[t]))
        out = np.array([logsumexp(t) - base for t in terms] + [self.end_logprob(p) - base])
        return out

    def heal(self, prefix: Text, rng: Optional[np.random.Generator] = None) -> List[int]:
        """Samples a cover sequence with probability proportional to ``q``.
        Continuing token-level sampling from ``prompt + result`` samples the
        model conditioned on the text starting with ``prefix``."""
        rng = rng or np.random.default_rng()
        empty, branches = self.cov.cover(self._norm(prefix))
        seqs, lps = ([[]], [0.0]) if empty else ([], [])
        for (ctx, nxt), (lp, logq) in zip(branches, self.score_contexts([c for c, _ in branches])):
            for t in nxt:
                seqs.append(list(ctx) + [t])
                lps.append(lp + float(logq[t]))
        z = logsumexp(lps)
        w = np.exp(np.array(lps) - z)
        return seqs[int(rng.choice(len(seqs), p=w / w.sum()))]


def naive_conditional_logprob(model, tokenizer: Tokenizer, prompt_ids: Sequence[int], prompt: str, continuation: str) -> float:
    """The usual (biased) estimate: tokenize prompt and continuation
    separately and score the continuation's tokens after the prompt's."""
    p = tokenizer.encode(prompt)
    c = tokenizer.encode(continuation) if continuation else []
    ids = torch.tensor([list(prompt_ids) + p + c])
    with torch.no_grad():
        logp = torch.log_softmax(model(input_ids=ids).logits.float(), dim=-1)[0]
    k = len(prompt_ids) + len(p)
    return float(sum(logp[k + j - 1, t] for j, t in enumerate(c)))
