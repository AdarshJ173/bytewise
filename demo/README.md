---
title: bytewise
emoji: 🔤
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
short_description: Exact byte-level probabilities from a tokenized LM
---

# bytewise demo

A prompt that stops mid-word (`The capital of Fra`) is tokenized as if the
word ended there, so GPT-2 predicts `u` (Fraunhofer) with 89%. bytewise sums
over every token sequence that can continue the prompt and predicts `n`
(France) with 99%.

Source, tests and report: https://github.com/AdarshJ173/bytewise

The `Dockerfile` builds the library from source; `app.py` is the Gradio app.
Run it locally with `pip install gradio` and `python app.py` after installing
bytewise.
