#!/bin/bash
# Exact commands from the original run, paths made portable.
# MODELS = folder holding the Hugging Face snapshots as <org>/<name> (revisions in probe/RESULTS.md).
# OUT = where replies and activations go. Run from the repo root.
set -euo pipefail
: "${MODELS:?set MODELS}"; OUT=${OUT:-probe/results}
export PYTHONPATH=probe VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_NO_USAGE_STATS=1
mkdir -p "$(dirname $OUT/qwen3.6-27b/acts_probe_db.npz)"
python3 probe/capture_acts.py --model $MODELS/Qwen/Qwen3.6-27B --items probe/items/probe.jsonl --replies $OUT/qwen3.6-27b/probe.jsonl --out $OUT/qwen3.6-27b/acts_probe_db.npz --claims db
