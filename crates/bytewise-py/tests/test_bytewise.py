"""Python tests. Run with ``pytest crates/bytewise-py/tests`` after
``maturin develop`` (or installing the wheel). Tokenizer files come from
``$BYTEWISE_TOKCACHE`` (see tools/fetch_tokenizers.py)."""

import math
import os
from pathlib import Path

import numpy as np
import pytest

import bytewise

CACHE = Path(os.environ.get("BYTEWISE_TOKCACHE", Path(__file__).parents[3] / "data" / "tokenizers"))


def load(name):
    p = CACHE / f"{name}.json"
    if not p.exists():
        pytest.skip(f"{p} missing")
    return bytewise.Tokenizer.from_file(str(p))


def test_cover_contains_true_prefix():
    tok = load("gpt2")
    cov = bytewise.Coverer(tok)
    text = "Hello world, this is bytewise."
    ids = tok.encode(text)
    for cut in range(1, len(text)):
        empty, branches = cov.cover(text[:cut].encode())
        # Minimal covering prefix of the true encoding.
        acc, k = 0, 0
        while acc < cut:
            acc += len(tok.token_bytes(ids[k]))
            k += 1
        ctx, last = ids[: k - 1], ids[k - 1]
        assert any(list(c) == ctx and last in n for c, n in branches), text[:cut]


def test_empty_prefix():
    cov = bytewise.Coverer(load("gpt2"))
    assert cov.cover(b"") == (True, [])


def test_invalid_utf8_rejected():
    cov = bytewise.Coverer(load("gpt2"))
    with pytest.raises(ValueError):
        cov.cover(b"\xff")


def test_byte_lm_with_random_gpt2():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from bytewise.torch import ByteLM

    tok = load("gpt2")
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(n_layer=1, n_head=2, n_embd=16, vocab_size=tok.vocab_size)
    model = transformers.GPT2LMHeadModel(cfg).eval()
    lm = ByteLM(model, tok, prompt=[50256], eos=50256)
    p = "The cap"
    nb = lm.next_byte_logprobs(p)
    # A random model puts mass on non-canonical sequences, so the total is
    # at most one; chain rule holds exactly.
    assert np.exp(nb).sum() <= 1 + 1e-4
    lp1 = lm.prefix_logprob(p)
    lp2 = lm.prefix_logprob(p + "i")
    assert math.isclose(lp2 - lp1, nb[ord("i")], abs_tol=1e-4)


def test_primed_scores_match_full_forward():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from bytewise.torch import ByteLM

    tok = load("gpt2")
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=tok.vocab_size)
    model = transformers.GPT2LMHeadModel(cfg).eval()
    plain = ByteLM(model, tok, prompt=[50256])
    primed = ByteLM(model, tok, prompt=[50256])
    text = "The capital of France is Paris."
    primed.prime(tok.encode(text))
    for cut in range(1, len(text)):
        a = plain.prefix_logprob(text[:cut])
        b = primed.prefix_logprob(text[:cut])
        assert math.isclose(a, b, abs_tol=1e-4), (text[:cut], a, b)
    # Contexts off the primed path (sharing no prefix) still work.
    ctx = tok.encode("Hello")
    (a,), (b,) = plain.score_contexts([ctx]), primed.score_contexts([ctx])
    assert math.isclose(a[0], b[0], abs_tol=1e-4)
    assert primed.forward_tokens < plain.forward_tokens


def test_incremental_priming_matches_fresh():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from bytewise.torch import ByteLM

    tok = load("gpt2")
    torch.manual_seed(1)
    cfg = transformers.GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=tok.vocab_size)
    model = transformers.GPT2LMHeadModel(cfg).eval()
    fresh = ByteLM(model, tok, prompt=[50256])
    inc = ByteLM(model, tok, prompt=[50256])
    texts = ["The cat", "The cat sat", "The dog", "A bird", "A bird flew"]
    for t in texts:
        inc.prime(tok.encode(t))
    primed_tokens = inc.forward_tokens
    for t in texts:
        fresh.clear_cache()
        fresh.prime(tok.encode(t))
        for k in range(1, len(t) + 1):
            a, b = fresh.prefix_logprob(t[:k]), inc.prefix_logprob(t[:k])
            assert math.isclose(a, b, abs_tol=1e-4), (t[:k], a, b)
    # Shared prefixes were not run again.
    assert primed_tokens < sum(len(tok.encode(t)) + 1 for t in texts)


def _tiny_gpt2(tok, seed):
    import torch
    import transformers

    torch.manual_seed(seed)
    cfg = transformers.GPT2Config(n_layer=1, n_head=2, n_embd=16, vocab_size=tok.vocab_size)
    return transformers.GPT2LMHeadModel(cfg).eval()


def test_next_byte_chain_rule_and_generation():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from bytewise.torch import ByteLM

    tok = load("gpt2")
    lm = ByteLM(_tiny_gpt2(tok, 2), tok, prompt=[50256], eos=50256)
    p = b"The capi"
    nb = lm.next_byte_logprobs(p)
    for b in b"tx ":
        want = lm.prefix_logprob(p + bytes([b])) - lm.prefix_logprob(p)
        assert math.isclose(nb[b], want, abs_tol=1e-4)
    out = lm.generate(p, max_bytes=6, rng=np.random.default_rng(0))
    assert len(out) <= 6


def test_bayes_mixture_is_a_mixture_of_whole_texts():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from bytewise.ensemble import ByteMixture
    from bytewise.torch import ByteLM

    tok = load("gpt2")
    a = ByteLM(_tiny_gpt2(tok, 3), tok, prompt=[50256])
    b = ByteLM(_tiny_gpt2(tok, 4), tok, prompt=[50256])
    mix = ByteMixture([a, b], weights=[0.3, 0.7])
    p, nxt = b"Hello w", ord("o")
    got = mix.next_byte_logprobs(p)[nxt]
    num = np.logaddexp(math.log(0.3) + a.prefix_logprob(p + b"o"), math.log(0.7) + b.prefix_logprob(p + b"o"))
    den = np.logaddexp(math.log(0.3) + a.prefix_logprob(p), math.log(0.7) + b.prefix_logprob(p))
    assert math.isclose(got, num - den, abs_tol=1e-4)


def test_prompt_logprob_nfc_boundary():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from bytewise.torch import ByteLM, logsumexp

    tok = load("qwen25")
    torch.manual_seed(0)
    cfg = transformers.GPT2Config(n_layer=1, n_head=2, n_embd=16, vocab_size=tok.vocab_size)
    lm = ByteLM(transformers.GPT2LMHeadModel(cfg).eval(), tok, prompt=[151643])
    # Nothing composes with a space: same as the plain prefix probability.
    lp, exact = lm.prompt_logprob("The cafe ")
    assert exact and lp == pytest.approx(lm.prefix_logprob("The cafe "), abs=1e-9)
    # "e" can become é, ẹ, ...: the trie walk equals the sum over alternatives.
    alts, exact = tok.prompt_prefixes("The cafe")
    assert exact and "The café" in alts and len(alts) > 10
    lp, _ = lm.prompt_logprob("The cafe")
    want = logsumexp([lm.prefix_logprob(a) for a in alts])
    assert lp == pytest.approx(want, abs=1e-6)
    assert lp > lm.prefix_logprob("The cafe")
    # A Hangul leading jamo allows all 588 syllables it starts.
    alts, exact = tok.prompt_prefixes("한ᄀ")
    assert exact and len(alts) == 1 + 21 + 21 * 27
    lp, _ = lm.prompt_logprob("한ᄀ")
    want = logsumexp([lm.prefix_logprob(a) for a in alts])
    assert lp == pytest.approx(want, abs=1e-6)


def test_audit():
    a = load("bloom").audit()
    assert a["unproducible_utf8"] == [0x0B]
    assert a["boundary"] == "stable"
    q = load("qwen25").audit()
    assert q["boundary"] == "nfc" and q["normalizer"] == "NFC"
    assert any("café" in i for i, _ in q["normalized"])
    assert q["unknown_alnum"] == 0 and q["unknown_examples"] == ""
