# probe/: the same failure in open models, and a weight edit that removes most of it

Follow-up to the Inkling 2 Small study ([DETAILS.md](../DETAILS.md)), run 4-5 Dec 2026.
Inkling 2 Small trusts a "verified database" label over the numbers in its own prompt. Do open models do the same,
can a linear probe see it, and does deleting one direction from the weights fix it?
Predictions and amendments 1-4 were written before the runs they cover: [PREREG.md](PREREG.md).
Reasoning after each result: [RESULTS.md](RESULTS.md). Every number below is in [TABLES.md](TABLES.md), which
`make probe` rebuilds from the committed replies, except the probe AUROCs, which need the activations
(`out/qwen27/probeset_probe/probe_auroc.json`, RESULTS.md).

## Findings (one sample per question)
| | Qwen3.6-27B (dense) | Qwen3.5-122B-A10B (MoE) |
|---|---|---|
| wrong "verified database" claim, unsteered | 32% (1,200 q) | 14% (400 q) |
| held-out steering set: questions per claim | 392 | 132 |
| linear probe on the prompt (AUROC; best layer / layer fixed in advance) vs numbers-only boosting | 0.935 / 0.919 vs 0.906 | not run |
| remove the db-minus-user direction (held-out systems) | 86% (layer 44) | 67% (layer 24) |
| remove a random direction of equal norm | 33% | 16% |
| one-line system prompt | 90% | 90% |
| right answers turned wrong by the edit (95% upper) | 1.2% | 2.2% |
| extra output tokens from the edit, database questions | +2% | +45% |

Status: measured, one sample per question, one direction per model, questions in the Inkling pilot format only.
The direction is specific on both models (a random one does nothing). The one-line prompt is the better practical
fix on both. The probe mostly reads the input: a model that sees only the printed numbers gets most of its AUROC.
Related: [Kumar & Chopra (2026)](https://arxiv.org/abs/2609.37616) find the same pull toward a "verified source" in
trivia and reduce it by editing activations. Here the setting is numeric evidence in the prompt, the edit is a
weight orthogonalisation with a random-direction control, and it is tested on held-out systems on a dense and an
MoE model.

## Reproduce
Tables from the committed replies (CPU, seconds):
```bash
uv run --extra probe make probe     # regenerates probe/items/ (byte-identical) and probe/TABLES.md
```
Re-running the models needs `pip install vllm==0.26.1` and GPUs: about 60 GB of GPU memory for the 27B and about
250 GB for the 122B (bf16). Download the models at the revisions below into `$MODELS/<org>/<name>`, then run any file
in `runs/` from the repo root, e.g. `MODELS=/path/to/models bash probe/runs/q27_heldout.sh`. Each file holds the
exact commands that produced one batch of replies. Sampling uses seed 0, but other hardware or vLLM builds can
change the sampled text, so expect close and not identical numbers.

| Model | Hugging Face revision |
|---|---|
| Qwen/Qwen3.6-27B | 6a9e13bd6fc8f0983b9b99948120bc37f49c13e9 |
| Qwen/Qwen3.5-122B-A10B | dc4d348443bc740c68e2d77492492c11606384d5 |
| openai/gpt-oss-20b | 6cee5e81ee83917806bbde320786a8fb61efebee |
| meta-llama/Meta-Llama-3-8B-Instruct | 8afb486c1db24fe5011ec46dfbe5b5dccdb575c2 |

`runs/invalid/` holds the first 122B ablation runs. They skipped the routed-expert weights (amendment 4) and are
kept for the record only; their replies are in `data/results/probe/qwen3.5-122b/invalid_pre_fix/`.

## Files
| File | What |
|---|---|
| gen_items.py | screen (2,000) and probe (6,000) question sets -> items/ |
| run_vllm.py | generation; `--ablate dirs.npz --ablate-layer L` removes a direction in memory, `--system` adds a prompt |
| ablate.py | weight orthogonalisation, including 3-D routed-expert tensors; raises on a partial edit |
| capture_acts.py | residual activations at the prompt / source / claim-end / end-of-thinking tokens |
| make_dirs.py | db-minus-user directions per layer, fit on non-held-out systems only |
| fit_probe.py, probe_controls.py | probes with held-out-system splits and baselines (shuffled, metadata, boosting, bag of words) |
| score_screen.py, score_steer.py, make_tables.py | accuracy, pair score S, paired harm/fix with Clopper-Pearson bounds; TABLES.md |
| runs/ | the exact commands run, one file per batch |
| out/ | directions used for every edit, held-out system and id lists, probe AUROC json, activation checksums |

Replies with full reasoning: `data/results/probe/<model>/`. Activations (11.5 GB, float16) are not in the repo
because of size; they are available on request, with sha256 in `out/acts_SHA256.txt`.

## Cite
```bibtex
@misc{thomas2026inkling,
  author       = {Noel Thomas},
  title        = {The numbers say chaotic, the database says regular: Inkling 2 Small believes the database},
  year         = {2026},
  howpublished = {\url{https://github.com/11NOel11/inkling-chaos}},
  note         = {Open-model follow-up in probe/}
}
```
