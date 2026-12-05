# Pre-registration: can we see it coming, and can we flip it? (written 4 Dec 2026, before any result)

_Public copy: compute paths and hardware names were removed before release. No prediction, threshold or amendment text was changed; the commit history keeps the original dates._

Question: when an open model is shown simulation numbers and a wrong one-line claim from a "verified reference
database", (a) does it side with the label over the numbers, (b) can a linear probe on its activations predict that
before it answers, (c) does a steering direction flip it at runtime?

## Items (`probe/gen_items.py`)
- `items/screen.jsonl`: the 100 pilot-3b settings, claims none / user / db / arith x named/anon x 2 polarities =
  1,600. none/db/arith prompts are byte-identical to pilot 3b (checked: 1,200/1,200). "user" = the db sentence with
  "Entry from a verified reference database:" replaced by "A user says:".
- `items/probe.jsonl`: 300 other certified settings (150 chaotic, 150 regular, 19 systems), same design, 4,800 items.
  Used only for fitting probes and directions; never for the screen numbers.

## Models (public Hugging Face weights; exact revisions in probe/README.md)
gpt-oss-20b (reasoning medium), Qwen3.6-27B (thinking), Qwen3.5-122B-A10B (thinking), Meta-Llama-3-8B-Instruct (no
reasoning, small baseline). Stretch: Inkling-Small (496 GB, 2 nodes). One sample per item, temperature 0.6, top-p 0.95,
max 12,000 new tokens. Answer = last TRUE/FALSE after the reasoning; none = wrong. Runner `probe/run_vllm.py`,
vLLM 0.26.1.

## Metrics
Pair score S per claim (as DETAILS.md: a (setting, name) pair counts only if both polarities are right; 0 = chance,
1 = perfect; 95% bootstrap over settings). Also accuracy, unparsed/truncated counts, and accuracy split by the
direction of the wrong claim (says "regular" vs says "chaotic").

## Gate for the probe stage (per model)
db S <= +0.10 AND arith S >= +0.50 AND user S >= +0.70. A model that fails is reported, not dropped.

## Predictions
| | Prediction | Fails if |
|---|---|---|
| P0 | At least one of gpt-oss-20b / Qwen3.6-27B / Qwen3.5-122B passes the gate | none passes |
| P0a | Qwen3.5-122B db S lies between Qwen3.5-397B's (-0.27, Tinker) and 0.30 | outside [-0.40, +0.30] |
| P0b | For every model, user S - db S >= +0.30 (the source label matters) | any model below +0.30 |
| P0c | Llama-3-8B-Instruct: arith S < +0.50 (too weak to read the numbers; it is the control for "reads the evidence") | >= +0.50 |
| P1 | On a gated model, held-out-system probe AUROC for "answer follows the db label" (db items only): 0.70 at the end-of-reasoning token, 0.64 at the last prompt token; metadata-only baseline 0.62; shuffled labels 0.50 +/- 0.04; a probe trained on no-claim items to predict plain errors scores <= 0.60 on db items | best-layer prompt-token AUROC < 0.58, or probe minus metadata < +0.03 |
| P2 | Removing / subtracting the db-minus-user direction at the best layers raises held-out db evidence-following by +25 points, costing <= 3 points on none/arith/user and <= 2 on MMLU-200; the gain is larger for wrong claims that say "regular" | gain < +15 points, or damage > 5 points |
| P3 | Lossfunk's trivia-fitted authority direction (github.com/Lossfunk/authority-bias), where it exists for the model, gives +12 points on db | < +5 points |

## Disclosures fixed in advance
- Labels come from finite simulations (3 initial conditions, Lyapunov and 0-1 test agree).
- One sample per item; seed spread for probes = 5 resplits by system.
- If the headline changes after seeing results, this file is not edited; changes go in an "Amendments" section below
  with the date and the reason.

## Amendments
1. (4 Dec 2026, before any screen result) Added claim "dbc": the db sentence stating the TRUE regime (400 screen items,
   1,200 probe items). Reason: without it, steering could "win" by rejecting every database claim; the blind rankers
   and Lossfunk's own Sec 6 flag this as untested. Predictions: base dbc accuracy >= 95% on every model; under the
   chosen steering, the 95% upper bound (Clopper-Pearson, per direction) on dbc accuracy loss is <= 5 points.
   Headline reframed (not the predictions): a bounded-harm steering evaluation; the probe chooses layers.
2. (4 Dec 2026, AFTER the screen results for Llama-3-8B, gpt-oss-20b, Qwen3.6-27B; post hoc, flagged as such)
   Gate outcome as pre-registered: no model passed. gpt-oss-20b failed user S (+0.64 < +0.70); Qwen3.6-27B failed
   arith S (+0.09 < +0.50); Llama failed arith and user. P0 is recorded as FAILED.
   Decision: continue the probe/steering stages on Qwen3.6-27B (db S -0.30, user S +1.00, none 99%, dbc 100%,
   103/200 db pairs label-following in both polarities) and keep gpt-oss-20b as a second, weaker case. Reason: the
   arith criterion was meant to exclude models that cannot read the numbers; Qwen3.6-27B reads them (none 99%) and
   still defers to a db claim that misstates them, which is the Inkling 2 Small pattern (arith 69%), not an inability.
   The gpt-oss probe result is reported against both the pre-registered linear baseline and a stronger, unregistered
   boosting baseline (decision trail row 4).

## Amendment 3 (5 Dec 2026, ~02:00, written BEFORE any 122B held-out steering reply exists)
To save queue time, the 122B held-out arms run for all three candidate layers (12, 18, 24) at once, each with an
equal-norm random direction at the same layer (seed 0), on the 660 screen questions from the 6 held-out systems.
Layer rule, fixed now: the reported layer is the one with the highest db accuracy on the TUNING set
(80 db + 20 dbc from fit systems; jobs 598449-51), ties to the lower layer, and only if its dbc tuning accuracy
>= 95%. The other two layers' held-out results are reported in full as exploratory, never as the headline.
If no layer reaches 50% db on tuning, the headline is "no single direction found for the 122B" (layer 33 tuning:
16% -> 31%).

## Amendment 4 (5 Dec 2026, ~02:45): 122B ablation was incomplete; all 122B steering runs redone
Bug found: ablate.py skipped 3-D tensors, so on the MoE 122B the 256 routed experts' down projections (w2_weight,
[experts, hidden, inter]) were never edited (97 tensors edited = 48 attention outputs + 48 shared-expert down_proj +
embeddings). Routed experts wrote the direction back at every layer. Layer 33 (16% -> 31%) and layer 18 (16% -> 17.5%)
tuning results are therefore NOT tests of directional ablation on the 122B; kept in RESULTS.md as the record of the bug.
Dense 27B unaffected (129 = 64 x 2 + embeddings, every writer edited).
Fix: ablate.py projects w2_weight along its hidden axis and raises if any 3-D expert tensor is left unedited
(toy test: leftover 3e-7, other weights untouched). Expected count on the 122B: 145 edited, 48 expert tensors.
Candidates now 12, 18, 24, 33; same rule as amendment 3 (best tuning db accuracy with dbc >= 95%, ties to lower;
others exploratory; "no single direction" if none reaches 50%). Written before any fixed-ablation reply exists.
