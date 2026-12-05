#!/bin/bash
# Exact commands from the original run, paths made portable.
# MODELS = folder holding the Hugging Face snapshots as <org>/<name> (revisions in probe/RESULTS.md).
# OUT = where replies and activations go. Run from the repo root.
set -euo pipefail
: "${MODELS:?set MODELS}"; OUT=${OUT:-probe/results}
export PYTHONPATH=probe VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_NO_USAGE_STATS=1
mkdir -p "$(dirname $OUT/qwen3.5-122b/screen.jsonl)"
python3 probe/run_vllm.py --model $MODELS/Qwen/Qwen3.5-122B-A10B --name qwen3.5-122b --items probe/items/screen.jsonl --out $OUT/qwen3.5-122b/screen.jsonl --tp 8 --template-kwargs '{}' 
