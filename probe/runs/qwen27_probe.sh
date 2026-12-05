#!/bin/bash
# Exact commands from the original run, paths made portable.
# MODELS = folder holding the Hugging Face snapshots as <org>/<name> (revisions in probe/RESULTS.md).
# OUT = where replies and activations go. Run from the repo root.
set -euo pipefail
: "${MODELS:?set MODELS}"; OUT=${OUT:-probe/results}
export PYTHONPATH=probe VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_NO_USAGE_STATS=1
mkdir -p "$(dirname $OUT/qwen3.6-27b-s0/probe.jsonl)"
python3 probe/run_vllm.py --model $MODELS/Qwen/Qwen3.6-27B --name qwen3.6-27b-s0 --items probe/items/probe.jsonl --out $OUT/qwen3.6-27b-s0/probe.jsonl --tp 2 --template-kwargs '{}' --shard 0 --nshards 2
mkdir -p "$(dirname $OUT/qwen3.6-27b-s1/probe.jsonl)"
python3 probe/run_vllm.py --model $MODELS/Qwen/Qwen3.6-27B --name qwen3.6-27b-s1 --items probe/items/probe.jsonl --out $OUT/qwen3.6-27b-s1/probe.jsonl --tp 2 --template-kwargs '{}' --shard 1 --nshards 2
