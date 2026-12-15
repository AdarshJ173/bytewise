"""Byte-level ensembles of language models with different tokenizers.

Token-level ensembling needs a shared vocabulary. Exact byte-level
probabilities (:class:`bytewise.torch.ByteLM`) put every model on the same
alphabet, so any models can be mixed:

* ``mode="bayes"``: the Bayesian mixture ``Σ_i w_i P_i(text)``. Its
  next-byte distribution weighs each model by its posterior ``w_i P_i(prefix)``.
* ``mode="linear"``: a fixed mixture of next-byte distributions,
  ``Σ_i w_i p_i(b | prefix)``.

Models must agree on the byte space: their normalizers must leave the text
unchanged (true for byte-level BPE models such as GPT-2, Llama 3, Qwen and
SmolLM2).
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from .torch import ByteLM, sample_bytes


class ByteMixture:
    def __init__(self, lms: Sequence[ByteLM], weights: Optional[Sequence[float]] = None, mode: str = "bayes"):
        if mode not in ("bayes", "linear"):
            raise ValueError("mode must be 'bayes' or 'linear'")
        self.lms: List[ByteLM] = list(lms)
        w = np.asarray(weights if weights is not None else [1.0] * len(self.lms), dtype=np.float64)
        self.log_w = np.log(w / w.sum())
        self.mode = mode

    def _check(self, prefix: bytes) -> None:
        try:
            s = prefix.decode("utf-8")
        except UnicodeDecodeError:
            return
        for lm in self.lms:
            if lm.tok.normalize(s) != s:
                raise ValueError("a model's normalizer changes the text; byte spaces differ")

    def prime_text(self, prefix: bytes) -> None:
        for lm in self.lms:
            lm.prime_text(prefix)

    def posterior(self, prefix: bytes) -> np.ndarray:
        """Log posterior weights of the models given the prefix."""
        lp = self.log_w + np.array([lm.prefix_logprob(prefix) for lm in self.lms])
        return lp - np.logaddexp.reduce(lp)

    def next_byte_logprobs(self, prefix: bytes) -> np.ndarray:
        """Log-probabilities of the 256 next bytes and end of text."""
        prefix = bytes(prefix)
        self._check(prefix)
        each = np.stack([lm.next_byte_logprobs(prefix) for lm in self.lms])
        w = self.posterior(prefix) if self.mode == "bayes" else self.log_w
        return np.logaddexp.reduce(each + w[:, None], axis=0)

    def generate(
        self,
        prefix: bytes,
        max_bytes: int = 64,
        temperature: float = 1.0,
        rng: Optional[np.random.Generator] = None,
    ) -> bytes:
        """Samples a continuation byte by byte from the mixture."""
        return sample_bytes(self, bytes(prefix), max_bytes, temperature, rng)
