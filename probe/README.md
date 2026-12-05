# probe/: does the database-trust failure show up in open models, and can a runtime edit fix it?

Follow-up to the Inkling 2 Small study (../DETAILS.md), run 4-5 Dec 2026 with vLLM 0.26.1.
Full numbers and reasoning: RESULTS.md. Predictions and amendments 1-4: PREREG.md.

## Findings (one sample per question)
| | Qwen3.6-27B (dense) | Qwen3.5-122B-A10B (MoE) |
|---|---|---|
| wrong "verified database" claim, unsteered | 32% (1,200 q) | 14% (400 q) |
| held-out steering set: questions per claim | 392 | 132 |
| linear probe on the prompt vs numbers-only boosting (AUROC) | 0.935 vs 0.906 | not run |
| remove the db-minus-user direction (held-out systems) | 86% (layer 44) | 67% (layer 24) |
| remove a random direction of equal norm | 33% | 16% |
| one-line system prompt | 90% | 90% |
| right answers turned wrong by the edit (95% upper) | 1.2% | 2.2% |
| extra thinking from the edit, database questions | +2% | +45% |
Status: measured, one sample per question, one direction per model, questions in the Inkling pilot format only.
The prompt is the better practical fix on both models; the direction is specific (random does nothing) on both.

## Files
| File | What |
|---|---|
| gen_items.py | screen (2,000) and probe (6,000) question sets -> items/ |
| run_vllm.py | generation; `--ablate dirs.npz --ablate-layer L` removes a direction in-memory, `--system` adds a prompt |
| ablate.py | weight orthogonalisation, incl. 3-D routed-expert tensors; raises on a partial edit |
| capture_acts.py | residual activations at prompt / source / claim-end / end-of-thinking tokens (`--prompt-only`) |
| make_dirs.py | db-minus-user directions per layer, fit on non-held-out systems |
| fit_probe.py, probe_controls.py | probes with held-out-system splits and baselines (shuffled, metadata, boosting, bag of words) |
| score_screen.py, score_steer.py | accuracy, pair score S; paired harm/fix with Clopper-Pearson bounds |
| runs/ | the exact commands run, one file per batch |
| out/ | probe AUROC json, directions, held-out system and id lists |
| raw/ (gitignored) | every model reply; activations are not in the repo (see below) |

## Data locations
- Replies: data/results/probe/.
- Activations (11.5 GB, float16 npz): not in the repo because of size, available on request; sha256 in raw/acts_SHA256.txt.
- Model weights: the public Hugging Face releases at the revisions in RESULTS.md.
