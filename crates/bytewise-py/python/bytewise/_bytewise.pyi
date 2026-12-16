"""Type stubs for the Rust extension module."""

from typing import Any, Dict, List, Optional, Sequence, Tuple

__version__: str

Branch = Tuple[List[int], List[int]]

class Tokenizer:
    """A HuggingFace ``tokenizer.json`` (BPE or Unigram) loaded in Rust."""

    @staticmethod
    def from_file(path: str) -> "Tokenizer": ...
    @staticmethod
    def from_str(json: str) -> "Tokenizer": ...
    def encode(self, text: str) -> List[int]:
        """Token ids of raw text, without special tokens."""
    def encode_normalized(self, text: str) -> List[int]:
        """Token ids of already-normalized text."""
    def normalize(self, text: str) -> str: ...
    def prompt_prefixes(self, prompt: str) -> Tuple[List[str], bool]:
        """Normalized prefixes a raw prompt allows (prefix-free), and whether
        their union is exactly the prompt event."""
    def audit(self) -> Dict[str, Any]:
        """Load-time report: unproducible bytes, normalizer and its boundary
        class, rewritten and lossy probe strings, textual added tokens."""
    def is_plain(self, text: str) -> bool:
        """Whether the text contains no added/special tokens."""
    def token_bytes(self, id: int) -> bytes: ...
    def decode_bytes(self, ids: Sequence[int]) -> bytes: ...
    @property
    def vocab_size(self) -> int: ...
    @property
    def bos(self) -> Optional[int]: ...
    @property
    def eos(self) -> Optional[int]: ...
    def token_to_id(self, s: str) -> Optional[int]: ...

class Coverer:
    """Computes exact covers of byte prefixes of normalized text."""

    def __init__(self, tok: Tokenizer) -> None: ...
    @property
    def tokenizer(self) -> Tokenizer: ...
    def cover(self, prefix: bytes) -> Tuple[bool, List[Branch]]:
        """``(empty, branches)``: ``empty`` if the prefix is empty; each branch
        ``(context, next)`` stands for ``context + [t]`` for ``t`` in ``next``."""
    def cover_next_bytes(self, prefix: bytes) -> List[Branch]:
        """Joint cover of all valid one-byte extensions of the prefix."""
