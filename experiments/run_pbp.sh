#!/usr/bin/env bash
# Runs the next-byte prompt-boundary experiment for one model over many
# languages, one torch thread per job so several jobs can share a machine.
#
#   experiments/run_pbp.sh NAME HF_MODEL TOKENIZER BOS [LANG...]
#   experiments/run_pbp.sh gpt2 openai-community/gpt2 data/tokenizers/gpt2.json 50256
set -euo pipefail
name=$1 model=$2 tok=$3 bos=$4
shift 4
langs=${*:-en de fr ru zh ja ko hi ar tr fi vi}
cd "$(dirname "$0")/.."
mkdir -p experiments/results
for l in $langs; do
  python3 experiments/pbp_next_byte.py --model "$model" --tokenizer "$tok" --bos "$bos" \
    --lang "$l" --n 60 --cuts 3 --threads 1 --out "experiments/results/${name}_$l.jsonl" > /dev/null
  echo "$name $l done"
done
