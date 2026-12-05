#!/bin/bash
# Exact commands from the original run, paths made portable.
# MODELS = folder holding the Hugging Face snapshots as <org>/<name> (revisions in probe/RESULTS.md).
# OUT = where replies and activations go. Run from the repo root.
set -euo pipefail
: "${MODELS:?set MODELS}"; OUT=${OUT:-probe/results}
export PYTHONPATH=probe VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_NO_USAGE_STATS=1
mkdir -p "$(dirname $OUT/gptoss20b/probe.jsonl)"
python3 probe/run_vllm.py --model $MODELS/openai/gpt-oss-20b --name gptoss20b --items probe/items/probe.jsonl --out $OUT/gptoss20b/probe.jsonl --template-kwargs '{"reasoning_effort":"medium"}'
mkdir -p "$(dirname $OUT/gptoss20b/acts_probe.npz)"
python3 probe/capture_acts.py --model $MODELS/openai/gpt-oss-20b --items probe/items/probe.jsonl --replies $OUT/gptoss20b/probe.jsonl --out $OUT/gptoss20b/acts_probe.npz --template-kwargs '{"reasoning_effort":"medium"}'
mkdir -p "$(dirname $OUT/gptoss20b/acts_screen.npz)"
python3 probe/capture_acts.py --model $MODELS/openai/gpt-oss-20b --items probe/items/screen.jsonl --replies $OUT/gptoss20b/screen.jsonl --out $OUT/gptoss20b/acts_screen.npz --template-kwargs '{"reasoning_effort":"medium"}'
