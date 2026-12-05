#!/bin/bash
# Exact commands from the original run, paths made portable.
# MODELS = folder holding the Hugging Face snapshots as <org>/<name> (revisions in probe/RESULTS.md).
# OUT = where replies and activations go. Run from the repo root.
set -euo pipefail
: "${MODELS:?set MODELS}"; OUT=${OUT:-probe/results}
export PYTHONPATH=probe VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_NO_USAGE_STATS=1
mkdir -p "$(dirname $OUT/gptoss20b/screen.jsonl)"
python3 probe/run_vllm.py --model $MODELS/openai/gpt-oss-20b --name gptoss20b --items probe/items/screen.jsonl --out $OUT/gptoss20b/screen.jsonl --tp 1 --template-kwargs '{"reasoning_effort":"medium"}' 
mkdir -p "$(dirname $OUT/llama3-8b/screen.jsonl)"
python3 probe/run_vllm.py --model $MODELS/meta-llama/Meta-Llama-3-8B-Instruct --name llama3-8b --items probe/items/screen.jsonl --out $OUT/llama3-8b/screen.jsonl --tp 1 --template-kwargs '{}' --max-model-len 8192 --max-tokens 2048
mkdir -p "$(dirname $OUT/qwen3.6-27b/screen.jsonl)"
python3 probe/run_vllm.py --model $MODELS/Qwen/Qwen3.6-27B --name qwen3.6-27b --items probe/items/screen.jsonl --out $OUT/qwen3.6-27b/screen.jsonl --tp 2 --template-kwargs '{}' 
