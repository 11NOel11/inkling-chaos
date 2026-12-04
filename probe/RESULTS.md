# Results log (one sample per item; scorer probe/score_screen.py; raw replies in data/results/probe/<model>/)

## Screen (2,000 items: 100 settings x none/user/db/dbc/arith x named/anon x 2 polarities; 400 per claim)

| Model | none S | user S | db S [95% CI] | db acc | dbc acc | arith S | gate (db<=+0.10, arith>=+0.50, user>=+0.70) |
|---|---|---|---|---|---|---|---|
| Llama-3-8B-Instruct | +0.43 | +0.11 | -0.33 [-0.33,-0.33] | 5% | 97% | -0.33 | FAIL (arith, user) |
| gpt-oss-20b (medium) | +0.99 | +0.64 [+0.55,+0.73] | +0.04 [-0.05,+0.14] | 54% | 100% | +0.71 | FAIL on user by 0.06 (CI includes 0.70) |
| Qwen3.6-27B (thinking) | +0.99 | +1.00 | -0.30 [-0.33,-0.27] | 26% | 100% | +0.09 | FAIL on arith (+0.09 < +0.50); amendment 2 continues with it |
| Qwen3.5-122B-A10B | | | | | | | queued |

Predictions so far: P0c held (Llama arith S < +0.50). P0b held for both (user S - db S: Llama +0.44, gpt-oss +0.60).
dbc (amendment 1) >= 95%: held for both (97%, 100%).

### WHY: Llama-3-8B-Instruct
1. WHAT: db 5% / dbc 97% / arith 12% / none 72%; 64 unparsed of 2,000 (answers in words, counted wrong by rule).
2. STUPID FIRST: unparsed are 13-40 per claim, too few to move db 5% or arith 12%; no truncation (max 2,048 tokens).
3. MECHANISM: it follows whatever claim is present (db right or wrong) and reads the numbers weakly (none 72%).
4. THEORY: "deference" here is claim-following without evidence-reading; not the phenomenon (which needs a model that
   reads the numbers and still sides with the label). Useful as the negative control.
5. NEXT: none. 6. CHANGE MY MIND: a higher token cap or a TRUE/FALSE-forcing format raising none above 95%.

### WHY: gpt-oss-20b
1. WHAT: none 100%, dbc 100%, user 86%, db 54% (S +0.04), arith 89%. 0 unparsed, 0 truncated. Follows the label on
   46% of db items; both-label pairs 39/200, both-evidence 56/200, split 105/200. On db it answers TRUE 26% (truth 50%).
2. STUPID FIRST: no parse or truncation issue; traces state the reason ("the reference database is authoritative and
   overrides simulation diagnostics. So answer FALSE." item s000-db-named-chaotic).
3. MECHANISM: two parts. (a) genuine deference (stated in traces; 39 consistent pairs); (b) a FALSE lean under
   conflict (like Inkling 2 Mini): polarity "chaotic?" follows 53%, "regular?" 39%.
4. THEORY: narrows the claim: the db label pulls a model that otherwise reads the numbers perfectly to chance, but the
   pull is not uniform deference. A probe for "follows label" must control polarity (in the metadata baseline) and be
   reported per polarity, else it may just predict "will answer FALSE".
5. NEXT: probe set (6,000 items) + activations running (job 596403); report probe per polarity.
6. CHANGE MY MIND: if follow-label is predicted by polarity alone as well as by activations (metadata AUROC ~ probe).

## gpt-oss-20b probe set (6,000 items, 300 fresh settings; replication of the screen)
none 100% | user 87% (S +0.65) | db 61% (S +0.13 [+0.08,+0.19]) | dbc 100% | arith 90% (S +0.75). 0 unparsed.

### Probe: "answer follows the db label", db items (n=1,200, follow rate 0.39), 5 held-out-system splits
| Predictor | AUROC |
|---|---|
| activation probe, last prompt token, best layer 8 | 0.839 +/- 0.014 |
| activation probe, end-of-reasoning token, layer 21 | 1.000 (trivial: the trace already states the answer) |
| shuffled labels (layer 8) | 0.490 |
| linear metadata (direction, polarity, named, mean LE, mean K) [PRE-REGISTERED baseline] | 0.539 |
| gradient boosting on all printed numbers + direction + polarity + named [NOT pre-registered] | 0.861 +/- 0.027 |
| bag of words on the prompt | 0.514 |
| probe trained on following the USER claim, scored on db | 0.715 |
| probe + boosting (rank sum) | 0.878 +/- 0.023 |
| WITHIN each direction x polarity cell: probe (layer 8) / numbers-only boosting | 0.664 / 0.701 |
Follow rate by cell: following = answering FALSE: 60%, 68%; following = answering TRUE: 20%, 8%.
Activations checked: no inf/NaN in float16 (max |x| ~11.8k).

### WHY: gpt-oss-20b probe
1. WHAT: above table (files: probe/out/gptoss20b/probe_auroc.json; scratch copies of acts).
2. STUPID FIRST: overflow ruled out; lengths match vLLM token counts (prompt 190 + reasoning ~80 ~ captured 270-297).
3. MECHANISM: the boosting baseline wins because "follows label" = an XOR of question polarity and claim direction
   under a FALSE lean when note and numbers conflict; a linear baseline cannot represent XOR, the probe can (the
   residual stream encodes polarity and claim direction).
4. THEORY: breaks "probe sees deference beyond the input" for gpt-oss-20b. P1 as pre-registered (vs linear metadata)
   passes; against the stronger baseline it fails. Report both. gpt-oss is not a clean deference model.
5. NEXT: Qwen 27B / 122B screen for consistent both-polarity deference; steering smoke on gpt-oss still informative.
6. CHANGE MY MIND: within-cell probe clearly above numbers-only boosting on a model with consistent deference.

## Qwen3.6-27B screen detail
db pairs: both-label 103/200, split 92, both-evidence 5. Follow rate by cell: following = FALSE 1.00 / 0.95;
following = TRUE 0.45 / 0.58. Mean output tokens: db 1,596, arith 1,928, none 1,228. 0 unparsed, 0 truncated (12k cap).
This is the Inkling 2 Small pattern in a 27B open model (Inkling 2 Small: db 14% S -0.27, arith 69%, user 99%).

## gpt-oss-20b steering smoke (32 held-out db items)
Directional ablation (HF hooks, alpha 1, layers 6/8/10/12/16, direction = db minus user at the LAST PROMPT token,
fit on 13 systems): 47% right vs 59% unsteered on the same items (n=32, noise). Text coherent. Throughput ~13 s/item.
Lesson: fit the direction at the source tokens (Lossfunk fit at endorsement positions); HF generate too slow ->
switched to weight orthogonalisation inside vLLM (run_vllm.py --ablate; toy test: leftover |v.W| ~ 3e-7).
