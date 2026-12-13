#!/usr/bin/env bash
# Qwen2.5-0.5B-Instruct: official fp16 GGUF vs the official safetensors, scored with llama.cpp.
# Reference logits come from my own convert_hf_to_gguf.py F16 conversion of the safetensors at
# Qwen/Qwen2.5-0.5B-Instruct@7ae5576 (bit-identical to the safetensors at every probe).
# Text: the first 120,000 bytes of Project Gutenberg #1342 (Pride and Prejudice), 40 chunks x 512 tokens.
# Needs work/qwen05i-own-{f16,Q8_0,Q4_K_M}.gguf (bench/own-quants.sh steps) and the official
# Qwen/Qwen2.5-0.5B-Instruct-GGUF@9217f5d qwen2.5-0.5b-instruct-fp16.gguf as work/qwen05i-official-f16.gguf.
set -euo pipefail
cd "$(dirname "$0")/../work"
[ -s text.txt ] || curl -sL https://www.gutenberg.org/cache/epub/1342/pg1342.txt | head -c 120000 > text.txt
llama-perplexity -m qwen05i-own-f16.gguf -f text.txt -c 512 --chunks 40 -t 4 --kl-divergence-base own-logits.bin 2>&1 | grep "Final estimate"
for m in qwen05i-own-Q8_0.gguf qwen05i-official-f16.gguf qwen05i-own-Q4_K_M.gguf; do
  echo "== $m"
  llama-perplexity -m "$m" -f text.txt -c 512 --chunks 40 -t 4 --kl-divergence-base own-logits.bin --kl-divergence 2>&1 | grep -E "Mean PPL\(Q\)/PPL|Mean +KLD|^Same top p"
done
