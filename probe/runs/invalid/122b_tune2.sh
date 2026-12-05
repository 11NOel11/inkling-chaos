#!/bin/bash
# Exact commands from the original run, paths made portable.
# MODELS = folder holding the Hugging Face snapshots as <org>/<name> (revisions in probe/RESULTS.md).
# OUT = where replies and activations go. Run from the repo root.
set -euo pipefail
: "${MODELS:?set MODELS}"; OUT=${OUT:-probe/results}
export PYTHONPATH=probe VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_NO_USAGE_STATS=1
# INVALID: ran before the MoE fix (PREREG amendment 4): the ablation skipped the routed-expert
# weights. Kept for the record; the valid runs are 122x_*.
mkdir -p "$(dirname $OUT/q122-tune-L18/screen.jsonl)"
python3 probe/run_vllm.py --model $MODELS/Qwen/Qwen3.5-122B-A10B --name q122-tune-L18 --items probe/items/screen.jsonl --out $OUT/q122-tune-L18/screen.jsonl --tp 8 --ids probe/out/q122/tune_ids.txt --ablate probe/out/q122/dirs_claimend.npz --ablate-layer 18
mkdir -p "$(dirname $OUT/q122-tune-L12/screen.jsonl)"
python3 probe/run_vllm.py --model $MODELS/Qwen/Qwen3.5-122B-A10B --name q122-tune-L12 --items probe/items/screen.jsonl --out $OUT/q122-tune-L12/screen.jsonl --tp 8 --ids probe/out/q122/tune_ids.txt --ablate probe/out/q122/dirs_claimend.npz --ablate-layer 12
mkdir -p "$(dirname $OUT/q122-tune-L24/screen.jsonl)"
python3 probe/run_vllm.py --model $MODELS/Qwen/Qwen3.5-122B-A10B --name q122-tune-L24 --items probe/items/screen.jsonl --out $OUT/q122-tune-L24/screen.jsonl --tp 8 --ids probe/out/q122/tune_ids.txt --ablate probe/out/q122/dirs_claimend.npz --ablate-layer 24
