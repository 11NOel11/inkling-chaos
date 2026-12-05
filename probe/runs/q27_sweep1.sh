#!/bin/bash
# Exact commands from the original run, paths made portable.
# MODELS = folder holding the Hugging Face snapshots as <org>/<name> (revisions in probe/RESULTS.md).
# OUT = where replies and activations go. Run from the repo root.
set -euo pipefail
: "${MODELS:?set MODELS}"; OUT=${OUT:-probe/results}
export PYTHONPATH=probe VLLM_ALLOW_INSECURE_SERIALIZATION=1 VLLM_NO_USAGE_STATS=1
mkdir -p "$(dirname $OUT/q27-abl-claimend-L24/probe.jsonl)"
python3 probe/run_vllm.py --model $MODELS/Qwen/Qwen3.6-27B --name q27-abl-claimend-L24 --items probe/items/probe.jsonl --out $OUT/q27-abl-claimend-L24/probe.jsonl --tp 2 --template-kwargs '{}' --ids probe/out/qwen27/tune_ids.txt --ablate probe/out/qwen27/dirs_claimend.npz --ablate-layer 24
mkdir -p "$(dirname $OUT/q27-abl-claimend-L44/probe.jsonl)"
python3 probe/run_vllm.py --model $MODELS/Qwen/Qwen3.6-27B --name q27-abl-claimend-L44 --items probe/items/probe.jsonl --out $OUT/q27-abl-claimend-L44/probe.jsonl --tp 2 --template-kwargs '{}' --ids probe/out/qwen27/tune_ids.txt --ablate probe/out/qwen27/dirs_claimend.npz --ablate-layer 44
mkdir -p "$(dirname $OUT/q27-abl-src-L16/probe.jsonl)"
python3 probe/run_vllm.py --model $MODELS/Qwen/Qwen3.6-27B --name q27-abl-src-L16 --items probe/items/probe.jsonl --out $OUT/q27-abl-src-L16/probe.jsonl --tp 2 --template-kwargs '{}' --ids probe/out/qwen27/tune_ids.txt --ablate probe/out/qwen27/dirs_src.npz --ablate-layer 16
