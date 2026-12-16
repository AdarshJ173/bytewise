"""Exact byte-level language modeling on top of a PyTorch causal LM.

The probability that a text starts with a byte prefix ``p`` is the total
probability the token model assigns to the prefix's *cover*: for each branch
``(context, next)`` it is ``q(context) * sum_{t in next} q(t | context)``.
One forward pass over a context yields both factors, so a cover costs one
model call per branch (usually one or two).
"""

from __future__ import annotations

import copy
import inspect
import math
import os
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


def _truncated(cache, n: int):
    """A cache holding the first ``n`` positions of ``cache``, which stays
    unchanged. Shares tensor storage when the cache exposes its layers."""
    layers = getattr(cache, "layers", None)
    if layers is not None and all(hasattr(l, "keys") for l in layers):
        new = copy.copy(cache)
        new.layers = []
        for l in layers:
            l2 = copy.copy(l)
            if getattr(l2, "keys", None) is not None and l2.keys.numel():
                l2.keys = l2.keys[..., :n, :]
                l2.values = l2.values[..., :n, :]
            new.layers.append(l2)
        return new
    new = copy.deepcopy(cache)
    # A negative argument removes that many positions, in every
    # transformers version that has `crop`.
    drop = new.get_seq_length() - n
    if drop > 0:
        new.crop(-drop)
    return new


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
        self._primed: Optional[Tuple[Tuple[int, ...], object]] = None
        self._surfaces: Optional[List[bytes]] = None
        # transformers 5 renamed `past_key_values` to `cache`.
        params = inspect.signature(model.forward).parameters
        self._cache_kw = "cache" if "cache" in params else "past_key_values"
        self.forward_tokens = 0

    # -- token-level scoring -------------------------------------------------

    @torch.no_grad()
    def prime(self, ids: Sequence[int]) -> None:
        """Scores every prefix of ``ids`` (without the prompt) and keeps the
        KV cache. Later contexts that share a prefix with ``ids`` cost only
        their extra tokens. Prime with the canonical encoding of a text
        before asking about its prefixes. Priming again reuses the cache for
        the part shared with the previous ``ids``, so priming step by step
        during generation costs one pass over the text in total."""
        ids = tuple(ids)
        p = len(self.prompt)
        j, cache = 0, None
        if self._primed is not None:
            old, cache = self._primed
            while j < min(len(old), len(ids)) and old[j] == ids[j]:
                j += 1
            if j == 0:
                cache = None
        if cache is None:
            x = torch.tensor([self.prompt + list(ids)], device=self.device)
            out = self.model(input_ids=x, use_cache=True)
            logp = torch.log_softmax(out.logits[0, p - 1 :].float(), dim=-1).cpu()
            self.forward_tokens += x.shape[1]
            # logp[k]: next-token distribution after ids[:k].
            self._memo.setdefault((), (0.0, logp[0].numpy()))
            first = 0
        else:
            drop = cache.get_seq_length() - (p + j)
            if drop > 0:
                cache.crop(-drop)
            if j == len(ids):
                self._primed = (ids, cache)
                return
            x = torch.tensor([list(ids[j:])], device=self.device)
            out = self.model(input_ids=x, use_cache=True, **{self._cache_kw: cache})
            # logp[k - j - 1]: next-token distribution after ids[:k], k > j.
            logp = torch.log_softmax(out.logits[0].float(), dim=-1).cpu()
            self.forward_tokens += x.shape[1]
            first = j
        lp, nxt = self._memo[ids[:first]]
        for k in range(first + 1, len(ids) + 1):
            lp = lp + float(nxt[ids[k - 1]])
            nxt = logp[k if cache is None else k - j - 1].numpy()
            self._memo.setdefault(ids[:k], (lp, nxt))
        self._primed = (ids, getattr(out, "cache", None) or out.past_key_values)

    @torch.no_grad()
    def _extend(self, key: Tuple[int, ...], j: int) -> None:
        """Scores ``key`` from the primed cache, which matches its first
        ``j`` tokens."""
        base_lp, base_next = self._memo[key[:j]]
        cache = _truncated(self._primed[1], len(self.prompt) + j)
        extra = list(key[j:])
        x = torch.tensor([extra], device=self.device)
        out = self.model(input_ids=x, use_cache=True, **{self._cache_kw: cache})
        logp = torch.log_softmax(out.logits[0].float(), dim=-1).cpu()
        self.forward_tokens += len(extra)
        lp = base_lp + float(base_next[extra[0]])
        lp += float(sum(logp[i - 1, extra[i]] for i in range(1, len(extra))))
        self._memo[key] = (lp, logp[-1].numpy())

    @torch.no_grad()
    def score_contexts(self, contexts: Sequence[Sequence[int]]) -> List[Tuple[float, np.ndarray]]:
        """For each context (without the prompt): ``(log q(context),
        log q(. | context))``. Memoized."""
        keys = [tuple(c) for c in contexts]
        todo = sorted({k for k in keys if k not in self._memo}, key=len)
        if self._primed is not None:
            path, rest = self._primed[0], []
            for k in todo:
                j = 0
                while j < min(len(k), len(path)) and k[j] == path[j]:
                    j += 1
                if j > 0:
                    self._extend(k, j)
                else:
                    rest.append(k)
            todo = rest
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
        self._primed = None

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

    def prefix_set_logprob(self, prefixes: Sequence[bytes]) -> float:
        """``log P(text starts with one of prefixes)`` for a prefix-free set of
        normalized byte strings. Walks the set's trie: one next-byte
        distribution per branching node instead of one cover per prefix."""
        prefixes = list(prefixes)
        if not prefixes:
            return -math.inf
        if len(prefixes) == 1:
            return self.prefix_logprob(prefixes[0])
        common = os.path.commonprefix(prefixes)
        if any(len(p) == len(common) for p in prefixes):
            raise ValueError("prefixes are not prefix-free")
        groups: Dict[int, List[bytes]] = {}
        for p in prefixes:
            groups.setdefault(p[len(common)], []).append(p)
        nb = self.next_byte_logprobs(common)
        base = self.prefix_logprob(common)
        terms = []
        for b, ps in groups.items():
            if len(ps) == 1 and len(ps[0]) == len(common) + 1:
                terms.append(base + float(nb[b]))
            else:
                terms.append(self.prefix_set_logprob(ps))
        return logsumexp(terms)

    def prompt_logprob(self, prompt: str) -> Tuple[float, bool]:
        """``log P(the raw text starts with prompt)`` and whether it is exact.

        Differs from ``prefix_logprob(prompt)`` only when the tokenizer's
        normalizer lets later text change the prompt's normalization: under
        NFC a prompt ending in ``e`` also allows ``é``, ``ẹ``, ... and a
        Hangul leading jamo allows every syllable it starts. When not exact,
        the value is a lower bound.

        This is the right event when the raw text may be in any Unicode form
        (decomposed input, mixed sources). If the raw text is known to be
        NFC already, its continuation cannot recompose the prompt, and
        ``prefix_logprob(prompt)`` is exact."""
        alts, exact = self.tok.prompt_prefixes(prompt)
        return self.prefix_set_logprob([a.encode("utf-8") for a in alts]), exact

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

    def _surface(self, t: int) -> bytes:
        if self._surfaces is None:
            self._surfaces = [self.tok.token_bytes(i) for i in range(self.tok.vocab_size)]
        return self._surfaces[t]

    def next_byte_logprobs(self, prefix: Text) -> np.ndarray:
        """Log-probabilities of the 256 next bytes and of the end of text
        (index 256), given the prefix."""
        p = self._norm(prefix)
        base = self.prefix_logprob(p)
        branches = self.cov.cover_next_bytes(p)
        scored = self.score_contexts([c for c, _ in branches])
        if not branches:
            return np.array([-math.inf] * 256 + [self.end_logprob(p) - base])
        vals, byts = [], []
        for (ctx, nxt), (lp, logq) in zip(branches, scored):
            off = len(p) - sum(len(self._surface(t)) for t in ctx)
            nxt = np.asarray(nxt, dtype=np.int64)
            vals.append(lp + logq[nxt].astype(np.float64))
            byts.append(np.fromiter((self._surface(t)[off] for t in nxt), dtype=np.int64, count=len(nxt)))
        v, b = np.concatenate(vals), np.concatenate(byts)
        m = v.max()
        acc = np.zeros(256)
        np.add.at(acc, b, np.exp(v - m))
        with np.errstate(divide="ignore"):
            out = np.log(acc) + m - base
        return np.append(out, self.end_logprob(p) - base)

    def generate(
        self,
        prefix: Text,
        max_bytes: int = 64,
        temperature: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> bytes:
        """Samples a continuation byte by byte from the exact byte-level
        distribution (normalized text). Stops at end of text (needs
        ``eos``) or after ``max_bytes``. Returns the continuation."""
        return sample_bytes(self, self._norm(prefix), max_bytes, temperature, rng)

    def prime_text(self, text: bytes) -> None:
        """Primes with the canonical encoding of the longest complete-UTF-8
        prefix of ``text`` (normalized bytes)."""
        for cut in range(len(text), max(len(text) - 4, -1), -1):
            try:
                s = text[:cut].decode("utf-8")
            except UnicodeDecodeError:
                continue
            self.prime(self.tok.encode_normalized(s))
            return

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


def sample_bytes(
    model,
    prefix: bytes,
    max_bytes: int = 64,
    temperature: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> bytes:
    """Samples bytes after ``prefix`` from anything with
    ``next_byte_logprobs(bytes) -> 257 log-probs`` (index 256 = end of
    text) and ``prime_text(bytes)``. Temperature applies per byte."""
    rng = rng or np.random.default_rng()
    p = bytes(prefix)
    out = bytearray()
    for _ in range(max_bytes):
        model.prime_text(p)
        lp = np.asarray(model.next_byte_logprobs(p), dtype=np.float64)
        if temperature == 0:
            b = int(np.argmax(lp))
        else:
            z = lp / temperature
            z = np.exp(z - z.max())
            b = int(rng.choice(257, p=z / z.sum()))
        if b == 256:
            break
        out.append(b)
        p += bytes([b])
    return bytes(out)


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
