# Hugging Face Space (Docker SDK): builds bytewise from source and serves
# demo/app.py on port 7860.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends curl build-essential git \
    && rm -rf /var/lib/apt/lists/*
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH=/root/.cargo/bin:$PATH

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir transformers gradio huggingface_hub numpy maturin

ARG BYTEWISE_REF=main
RUN git clone --depth 1 --branch ${BYTEWISE_REF} https://github.com/AdarshJ173/bytewise /opt/bytewise \
    && pip install --no-cache-dir /opt/bytewise/crates/bytewise-py

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user HF_HOME=/home/user/.cache/huggingface \
    GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860
WORKDIR /home/user/app
COPY --chown=user app.py .
EXPOSE 7860
CMD ["python", "app.py"]
