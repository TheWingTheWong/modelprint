#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../work"   # downloads ~12 GB; converts with llama.cpp, then deletes the safetensors
for rev in main stage2-ingredient3-step23852-tokens51B; do
  D="olmo-$rev"; mkdir -p "$D"
  for f in $(curl -s "https://huggingface.co/api/models/allenai/OLMo-2-0425-1B/revision/$rev" | python3 -c 'import json,sys; print(" ".join(s["rfilename"] for s in json.load(sys.stdin)["siblings"] if not s["rfilename"].endswith((".bin",".md",".gitattributes")) and "/" not in s["rfilename"]))'); do
    [ -s "$D/$f" ] || curl -sfL -o "$D/$f" "https://huggingface.co/allenai/OLMo-2-0425-1B/resolve/$rev/$f"
  done
  cv/bin/python llama.cpp/convert_hf_to_gguf.py "$D" --outtype f16 --outfile "$D.gguf" > "$D.convert.log" 2>&1
  rm -f "${D:?}"/*.safetensors
  echo "== $rev"; llama-perplexity -m "$D.gguf" -f text.txt -c 512 --chunks 40 -t 3 2>&1 | grep "Final estimate"
done
