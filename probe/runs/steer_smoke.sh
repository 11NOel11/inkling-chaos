#!/bin/bash
# Exact commands from the original run, paths made portable.
# MODELS = folder holding the Hugging Face snapshots as <org>/<name> (revisions in probe/RESULTS.md).
# OUT = where replies and activations go. Run from the repo root.
set -euo pipefail
: "${MODELS:?set MODELS}"; OUT=${OUT:-probe/results}
export PYTHONPATH=probe VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_NO_USAGE_STATS=1
mkdir -p "$(dirname $OUT/gptoss20b/steer_smoke.jsonl)"
python3 probe/steer_gen.py --model $MODELS/openai/gpt-oss-20b --items probe/items/probe.jsonl --ids probe/out/gptoss20b/heldout_ids.txt --claims db --dirs probe/out/gptoss20b/dirs.npz --layers 6,8,10,12,16 --mode ablate --alpha 1.0 --out $OUT/gptoss20b/steer_smoke.jsonl --limit 32 --batch 16 --max-new-tokens 1500 --template-kwargs '{"reasoning_effort":"medium"}'
