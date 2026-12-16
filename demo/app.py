"""bytewise demo: what a language model predicts after a prompt that ends
mid-word, with naive tokenization and with exact byte-level covers.

Runs GPT-2 on CPU. Locally: `pip install gradio` and `python demo/app.py`.
"""

from __future__ import annotations

import html
import time

import gradio as gr
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM

import bytewise
from bytewise.torch import ByteLM

MODEL = "openai-community/gpt2"
BOS = 50256

torch.set_num_threads(2)
tok = bytewise.Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json"))
model = AutoModelForCausalLM.from_pretrained(MODEL).eval()
blm = ByteLM(model, tok, prompt=[BOS], batch_size=8)
n_vocab = model.config.vocab_size
first_byte = np.full(n_vocab, -1)
for t in range(n_vocab):
    b = tok.token_bytes(t)
    if b:
        first_byte[t] = b[0]


def show(b: int) -> str:
    if b == 256:
        return "⟨end⟩"
    if b == 32:
        return "␣"
    if 33 <= b < 127:
        return chr(b)
    return f"0x{b:02X}"


def naive_next_byte(prompt: str) -> np.ndarray:
    ids = [BOS] + tok.encode(prompt)
    with torch.no_grad():
        p = torch.softmax(model(input_ids=torch.tensor([ids])).logits[0, -1], -1).numpy()
    out = np.zeros(257)
    m = first_byte >= 0
    np.add.at(out, first_byte[m], p[m])
    return out


def table(p: np.ndarray, k: int = 10) -> str:
    rows = "".join(
        f"<tr><td><code>{html.escape(show(int(b)))}</code></td><td>{p[b]:.1%}</td></tr>"
        for b in np.argsort(-p)[:k]
    )
    return f"<table><tr><th>next byte</th><th>probability</th></tr>{rows}</table>"


def predict(prompt: str):
    if not prompt:
        return "", "", ""
    naive = naive_next_byte(prompt)
    t0 = time.time()
    exact = np.exp(blm.next_byte_logprobs(prompt))
    dt = time.time() - t0
    ids = tok.encode(prompt)
    pieces = " · ".join(
        html.escape(repr(tok.token_bytes(t).decode("utf-8", "replace")), quote=False) for t in ids[-4:]
    )
    note = (
        f"Prompt tokens (last 4): {pieces}<br>"
        f"Exact distribution: {len(blm.cov.cover_next_bytes(tok.normalize(prompt).encode()))} model calls "
        f"(one per branch of the cover), {dt * 1e3:.0f} ms."
    )
    blm.clear_cache()
    return table(naive), table(exact), note


def complete(prompt: str, n: int, seed: int):
    if not prompt:
        return "", ""
    rng = np.random.default_rng(int(seed))
    exact = blm.generate(prompt, max_bytes=int(n), temperature=0.7, rng=rng)
    blm.clear_cache()
    torch.manual_seed(int(seed))
    ids = [BOS] + tok.encode(prompt)
    with torch.no_grad():
        out = model.generate(
            torch.tensor([ids]),
            max_new_tokens=int(n) // 3 + 1,
            do_sample=True,
            temperature=0.7,
            pad_token_id=BOS,
        )
    naive = b"".join(tok.token_bytes(t) for t in out[0, len(ids) :].tolist())[: int(n)]
    fmt = lambda c: f"<b>{html.escape(prompt)}</b>{html.escape(c.decode('utf-8', 'replace'))}"
    return fmt(naive), fmt(exact)


with gr.Blocks(title="bytewise: exact byte-level LM") as demo:
    gr.Markdown(
        "# bytewise\n"
        "Language models see tokens, so a prompt that stops in the middle of a word is tokenized "
        "as if the word ended there. **bytewise** turns a tokenized model into an exact model over "
        "bytes: it sums over every token sequence that could continue the prompt "
        "([code and paper-style report](https://github.com/AdarshJ173/bytewise)). "
        "Try a prompt that ends mid-word, such as `The capital of Fra` or `I like to eat app`."
    )
    prompt = gr.Textbox(label="Prompt", value="The capital of Fra")
    with gr.Tab("Next byte"):
        go = gr.Button("Predict the next byte", variant="primary")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Naive (tokenize the prompt)")
                naive_out = gr.HTML()
            with gr.Column():
                gr.Markdown("### Exact (bytewise)")
                exact_out = gr.HTML()
        note = gr.HTML()
        go.click(predict, prompt, [naive_out, exact_out, note])
    with gr.Tab("Complete"):
        with gr.Row():
            n = gr.Slider(8, 64, value=32, step=1, label="bytes")
            seed = gr.Number(value=0, label="seed")
        go2 = gr.Button("Complete", variant="primary")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Naive sampling")
                c_naive = gr.HTML()
            with gr.Column():
                gr.Markdown("### Exact byte-level sampling")
                c_exact = gr.HTML()
        go2.click(complete, [prompt, n, seed], [c_naive, c_exact])

if __name__ == "__main__":
    demo.launch()
