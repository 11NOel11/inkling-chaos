#!/bin/bash
# Exact commands from the original run, paths made portable.
# MODELS = folder holding the Hugging Face snapshots as <org>/<name> (revisions in probe/RESULTS.md).
# OUT = where replies and activations go. Run from the repo root.
set -euo pipefail
: "${MODELS:?set MODELS}"; OUT=${OUT:-probe/results}
export PYTHONPATH=probe VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_NO_USAGE_STATS=1
mkdir -p "$(dirname $OUT/qwen3.5-122b/acts_screen_dbuser.npz)"
python3 probe/capture_acts.py --model $MODELS/Qwen/Qwen3.5-122B-A10B --items probe/items/screen.jsonl --replies $OUT/qwen3.5-122b/screen.jsonl --out $OUT/qwen3.5-122b/acts_screen_dbuser.npz --claims db,user --prompt-only
