"""bytewise: exact byte-level probabilities from any tokenized language model.

Core objects (implemented in Rust):

* :class:`Tokenizer` loads a HuggingFace ``tokenizer.json`` (BPE or Unigram).
* :class:`Coverer` computes *covers*: the token sequences that can begin a
  text with a given byte prefix, grouped as ``(context, next_tokens)``
  branches.

:mod:`bytewise.torch` turns a causal LM into an exact byte-level model with
these covers.
"""

from ._bytewise import Coverer, Tokenizer, __version__

__all__ = ["Coverer", "Tokenizer", "__version__"]
