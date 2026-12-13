#!/usr/bin/env bash
# Ground truth I create myself: convert a pinned parent checkpoint with llama.cpp's convert_hf_to_gguf.py
# and quantize it to 9 types with llama-quantize; keep only fingerprints (bench/results/own/) and the
# raw-row hash of the Q8_0 file (used to gold-verify third-party uploads), then delete the GGUFs.
# Note: for GPT-NeoX with transformers>=5 the local llama.cpp checkout needs rotary_pct to fall back to
# partial_rotary_factor in conversion/gptneox.py (transformers renames the key).
# Needs: work/cv (python venv with llama.cpp gguf-py, torch, transformers), work/llama.cpp, llama-quantize.
set -euo pipefail
cd "$(dirname "$0")/.."
ID="$1"                      # e.g. HuggingFaceTB/SmolLM2-360M-Instruct
NAME="${ID//\//__}"
W="work/own/$NAME"; OUT="bench/results/own/$NAME"
mkdir -p "$W/hf" "$OUT"
SHA=$(curl -s "https://huggingface.co/api/models/$ID" | python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])')
FILES=$(curl -s "https://huggingface.co/api/models/$ID/revision/$SHA" | python3 -c 'import json,sys; print("\n".join(s["rfilename"] for s in json.load(sys.stdin)["siblings"] if not s["rfilename"].endswith((".bin",".pt",".pth",".gguf",".onnx",".msgpack",".h5")) and "/" not in s["rfilename"]))')
for f in $FILES; do [ -s "$W/hf/$f" ] || curl -sfL -o "$W/hf/$f" "https://huggingface.co/$ID/resolve/$SHA/$f"; done
work/cv/bin/python work/llama.cpp/convert_hf_to_gguf.py "$W/hf" --outtype f16 --outfile "$W/f16.gguf" > "$W/convert.log" 2>&1
TYPES="Q8_0 Q6_K Q5_K_M Q5_0 Q4_K_M Q4_0 IQ4_XS Q3_K_M Q2_K"
for q in $TYPES; do llama-quantize "$W/f16.gguf" "$W/$q.gguf" "$q" 4 > /dev/null 2>&1; done
node bench/own-fps.ts "$ID" "$SHA" "$W" "$OUT" F16:f16.gguf $(for q in $TYPES; do printf "%s:%s.gguf " "$q" "$q"; done)
rm -f "${W:?}"/*.gguf
echo "$ID@$SHA done"
