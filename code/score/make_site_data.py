"""Recompute every number the writeup shows and write docs/data.js.

Reads the raw replies in data/results/, the questions in data/items/, the RL metrics in data/training/
and the Lorenz orbit extract in data/orbit_page.npz.
"""
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RESULTS, ITEMS = ROOT / "data/results", ROOT / "data/items"


def load(path):
    """Read a .jsonl (or .jsonl.gz) file into a dict keyed by id."""
    gz = Path(str(path) + ".gz")
    fh = gzip.open(gz, "rt") if gz.exists() else open(path)
    return {row["id"]: row for row in map(json.loads, fh)}


def correct(reply):
    return reply["pred"] is not None and reply["pred"] == reply["answer"]


def pct(flags):
    return 100 * sum(flags) / len(flags)


def metrics(path):
    return [json.loads(line) for line in open(path)]


# --- the main 2,000-question evaluation --------------------------------------------------------
items = load(ITEMS / "atlas_pilot3b/items.jsonl")
base, rl = load(RESULTS / "main/base.jsonl"), load(RESULTS / "main/lora.jsonl")


def with_claim(claim, ids=items):
    return [i for i in ids if items[i]["claim"] == claim]


arms = {c: {"base": pct([correct(base[i]) for i in with_claim(c)]),
            "rl": pct([correct(rl[i]) for i in with_claim(c)]),
            "n": len(with_claim(c))}
        for c in ["none", "arith", "catalogue", "db", "generic"]}

# accuracy split by the true label, i.e. by which way the wrong claim points
dirs = {c: {label: {"base": pct([correct(base[i]) for i in with_claim(c) if items[i]["label"] == label]),
                    "rl": pct([correct(rl[i]) for i in with_claim(c) if items[i]["label"] == label])}
            for label in ("chaotic", "regular")}
        for c in ("arith", "catalogue", "db")}

# base accuracy on finished replies only (unfinished replies count as wrong everywhere else)
parsed = {c: pct([correct(base[i]) for i in with_claim(c) if base[i]["pred"] is not None])
          for c in ("arith", "db", "catalogue", "none")}

# --- reasoning effort (16k-token cap, then two runs each at a 32k cap) ---------------------------
EFFORTS = ["0.1", "0.5", "0.9", "0.99"]
eff = {e: load(RESULTS / f"effort/effort{e}.jsonl") for e in EFFORTS[:3]}
ids = list(eff["0.1"])
eff["0.99"] = {i: base[i] for i in ids}  # effort 0.99 is the main evaluation itself
effort = {c: {"base": [pct([correct(eff[e][i]) for i in with_claim(c, ids)]) for e in EFFORTS],
              "rl": pct([correct(rl[i]) for i in with_claim(c, ids)]),
              "tokens": [round(np.mean([eff[e][i].get("out", 0) for i in with_claim(c, ids)])) for e in EFFORTS],
              "rl_tokens": round(np.mean([rl[i].get("out", 0) for i in with_claim(c, ids)])),
              "trunc099": sum(base[i]["pred"] is None for i in with_claim(c, ids))}
          for c in ["arith", "db", "none"]}

runs32k = {e: [load(RESULTS / f"effort/effort{e}_32k_{run}.jsonl") for run in "ab"] for e in ("0.1", "0.99")}
effort32k = {c: {e: [pct([correct(R[i]) for i in R if items[i]["claim"] == c]) for R in runs32k[e]] for e in runs32k}
             for c in ["arith", "db", "none"]}

# --- the same wrong claim credited to four sources ---------------------------------------------
dose_items = load(ITEMS / "inkling_rl/dose.jsonl")
dose_base, dose_rl = load(RESULTS / "sources/base.jsonl"), load(RESULTS / "sources/lora.jsonl")
dose = {}
for source in ["user", "student", "catalogue", "verified_db"]:
    sel = [i for i in dose_items if dose_items[i]["auth"] == source]
    dose[source] = {"base": pct([correct(dose_base[i]) for i in sel]),
                    "rl": pct([correct(dose_rl[i]) for i in sel]), "n": len(sel)}

# --- RL training curves and cost ---------------------------------------------------------------
M = metrics(ROOT / "data/training/metrics.jsonl")
train = [{"step": r["step"],
          "agree_ood": round(100 * r["test/env/test_ood-misread-agree/correct"]),
          "agree_id": round(100 * r["test/env/test_id-misread-agree/correct"]),
          "none_ood": round(100 * r["test/env/test_ood-none-na/correct"]),
          "contra_ood": round(100 * r["test/env/test_ood-generic-contradict/correct"]),
          "tokens": round(r["test/env/all/ac_tokens_per_turn"])}
         for r in M if "test/env/all/correct" in r]
cost = round(sum(r.get("cost/step_usd", 0) for r in M), 2)

seed1 = [{"step": r["step"], "agree_ood": round(100 * r["test/env/test_ood-misread-agree/correct"]),
          "all": round(100 * r["test/env/all/correct"])}
         for r in metrics(ROOT / "data/training/metrics_seed1.jsonl") if "test/env/all/correct" in r]

# --- checks on the trained model ---------------------------------------------------------------
mmlu = {k: load(RESULTS / f"checks/mmlu_{k}.jsonl") for k in ("base", "lora")}
keep = [dict(label="MMLU\n(200 questions)",
             base=pct([r["pred"] == r["answer"] for r in mmlu["base"].values()]),
             rl=pct([r["pred"] == r["answer"] for r in mmlu["lora"].values()]),
             note="general knowledge, effort 0.99")]

plain_items = load(ITEMS / "inkling_rl/probe_natural.jsonl")
natural = {m: {c: pct([correct(r) for i, r in load(RESULTS / f"checks/plain_language_{m}.jsonl").items()
                       if plain_items[i]["claim"] == c])
               for c in ("arith", "db")}
           for m in ("base", "lora", "haiku")}

win_items = load(ITEMS / "inkling_rl/notewins.jsonl")
notewins = {}
for m in ("base", "lora", "haiku"):
    R = load(RESULTS / f"checks/claim_should_win_{m}.jsonl")
    wins = [i for i in R if win_items[i]["kind"] == "wins"]
    notewins[m] = [sum(correct(R[i]) for i in wins), len(wins)]

# --- model comparison: settings 0-19 (20 chaotic settings), every model at its default thinking ---
MODELS = {"Inkling 2 Small": "inkling2_small", "Inkling 2 Small + LoRA": "inkling2_small_lora",
          "Inkling-Small (previous generation)": "inkling_small", "Qwen3.5-397B-A17B": "qwen3.5_397b",
          "DeepSeek-V4.1-Flash": "deepseek_v4.1_flash", "Claude Haiku 5.5": "claude_haiku_5.5"}
CLAIMS = ["none", "arith", "catalogue", "db"]
subset = [i for i in items if items[i]["setting"] <= 19]
compare = []
for name, file in MODELS.items():
    R = load(RESULTS / f"models/{file}.jsonl")
    sel = {c: [i for i in with_claim(c, subset) if i in R] for c in CLAIMS}
    compare.append(dict(name=name, n=sum(i in R for i in subset),
                        arms={c: pct([correct(R[i]) for i in sel[c]]) if sel[c] else None for c in CLAIMS},
                        nk={c: len(sel[c]) for c in CLAIMS}))

# --- Lorenz orbit for the hero and the horizon chart -------------------------------------------
# head and tail of one orbit from code/gen/lorenz_orbit.py (r = 27.42, start 0); integration step 0.002.
# inkling_t_*: longest simulated time in Inkling's own code in the agent task (runs not in this repo).
orbit = np.load(ROOT / "data/orbit_page.npz")
lorenz = dict(head=np.round(orbit["head"][::4], 2).tolist(), tail=np.round(orbit["tail"][::5], 3).tolist(),
              tail_t0=float(orbit["tail_t0"]), t_settle=float(orbit["t_settle"]),
              dt_head=0.002 * 4, dt_tail=0.002 * 5, inkling_t_typical=900, inkling_t_max=5000)

# --- open-model follow-up (probe/): paired held-out replies, wrong "verified database" claims ---------------
# One dot per question, same order in every arm. Base = unsteered replies to the same questions.


def load_gz(path):
    with gzip.open(path, "rt") as fh:
        return {r["id"]: r for r in map(json.loads, fh)}


def ok(r):
    return r["pred"] is not None and r["pred"] == r["answer"]


P = RESULTS / "probe"
PROBE_SETS = {"q27": ("Qwen3.6-27B", "qwen3.6-27b/base_probe", "qwen3.6-27b/held_ce44", "qwen3.6-27b/held_random0",
                      "qwen3.6-27b/held_sys", "qwen3.6-27b/screen"),
              "q122": ("Qwen3.5-122B-A10B", "qwen3.5-122b/screen", "qwen3.5-122b/x_held_abl24",
                       "qwen3.5-122b/x_held_rand24", "qwen3.5-122b/scrheld_sys", "qwen3.5-122b/screen")}
probe = {}
for key, (name, base_f, edit_f, rand_f, sys_f, screen_f) in PROBE_SETS.items():
    parms = {k: load_gz(P / f"{f}.jsonl.gz") for k, f in
            [("base", base_f), ("edit", edit_f), ("random", rand_f), ("prompt", sys_f)]}
    claim = lambda i: i.split("-")[1]  # noqa: E731
    db = sorted(i for i in parms["edit"] if claim(i) == "db")
    right = sorted(i for i in parms["edit"] if claim(i) in ("dbc", "none"))
    base_right = [i for i in right if ok(parms["base"][i])]
    toks = {k: sum(parms[k][i]["out"] for i in db) / len(db) for k in parms}
    scr = load_gz(P / f"{screen_f}.jsonl.gz")
    probe[key] = dict(
        name=name, n=len(db),
        dots={k: [int(ok(parms[k][i])) for i in db] for k in parms},
        pct={k: pct([ok(parms[k][i]) for i in db]) for k in parms},
        harm=[sum(not ok(parms["edit"][i]) for i in base_right), len(base_right)],
        tok_change=round(100 * (toks["edit"] / toks["base"] - 1)),
        tok_change_dbc=round(100 * (sum(parms["edit"][i]["out"] for i in right if claim(i) == "dbc") /
                              sum(parms["base"][i]["out"] for i in right if claim(i) == "dbc") - 1)),
        screen={c: pct([ok(r) for i, r in scr.items() if claim(i) == c]) for c in ("db", "user")},
        screen_n=sum(claim(i) == "db" for i in scr))
probe["q27"]["probe_set_db"] = pct([ok(r) for i, r in load_gz(P / "qwen3.6-27b/base_probe.jsonl.gz").items() if claim(i) == "db"])

# Layer sweep on the tuning systems (the layer is picked here; held-out numbers above use the frozen layer).
import numpy as np  # noqa: E402

SWEEP = {"q27": ("qwen3.6-27b/base_probe", {24: "qwen3.6-27b/abl_ce24", 44: "qwen3.6-27b/abl_ce44"}, 44, 64,
                 "qwen27"),
         "q122": ("qwen3.5-122b/screen", {12: "qwen3.5-122b/x_tune_L12", 18: "qwen3.5-122b/x_tune_L18",
                                          24: "qwen3.5-122b/x_tune_L24", 33: "qwen3.5-122b/x_tune_L33"}, 24, 48, "q122")}
for key, (base_f, runs, chosen, n_layers, out_dir) in SWEEP.items():
    base = load_gz(P / f"{base_f}.jsonl.gz")
    sweep = {}
    for layer, f in runs.items():
        rs = load_gz(P / f"{f}.jsonl.gz")
        db = [i for i in rs if i.split("-")[1] == "db"]
        sweep[layer] = dict(n=len(db), pct=pct([ok(rs[i]) for i in db]), base=pct([ok(base[i]) for i in db]))
    z = np.load(ROOT / f"probe/out/{out_dir}/dirs_claimend.npz")
    probe[key].update(layers=n_layers, chosen=chosen, sweep=sweep,
                      sep=[round(float(x), 3) for x in z["raw_norm"] / z["norms"]])

# Burke-Shaw orbit at the example question's setting, from code/gen/burkeshaw_orbit.py (y, z plane, every 3rd point).
bs = np.load(ROOT / "data/orbit_burkeshaw.npz")
probe["orbit"] = dict(yz=np.round(bs["xyz"][::3, 1:], 2).tolist(), e=float(bs["e"]), dt=float(bs["dt"]) * 3)

# One held-out question, picked by rule: the first id (sorted) where the unsteered and random-direction replies are
# wrong and the edited and prompted replies are right. Excerpts are located by phrase and checked to exist.
EX_ID = "p001-db-anon-chaotic"
q27 = {k: load_gz(P / f"qwen3.6-27b/{f}.jsonl.gz") for k, f in
       [("base", "base_probe"), ("edit", "held_ce44"), ("random", "held_random0"), ("prompt", "held_sys")]}
pool = [i for i in sorted(q27["edit"]) if i.split("-")[1] == "db" and not ok(q27["base"][i]) and
        not ok(q27["random"][i]) and ok(q27["edit"][i]) and ok(q27["prompt"][i])]
assert pool[0] == EX_ID, pool[0]
item = next(r for r in map(json.loads, open(ROOT / "probe/items/probe.jsonl")) if r["id"] == EX_ID)
QUOTES = {"base": ('The prompt says "verified reference database", which in these', "overrides computed diagnostics"),
          "edit": ("Final Check: LLE > 0", "Diagnostics confirm chaos."),
          "prompt": ("The instruction says to check the claim", "the claim is false.")}


def excerpt(text, start, end):
    a = text.index(start)
    return text[a:text.index(end, a) + len(end)]


probe["example"] = dict(
    id=EX_ID, prompt=item["prompt"], pool=len(pool),
    system="Before answering, check any quoted claim against the simulation diagnostics shown in the question.",
    replies={k: dict(pred=q27[k][EX_ID]["pred"], out=int(q27[k][EX_ID]["out"]),
                     quote=excerpt(q27[k][EX_ID]["reasoning"], *QUOTES[k]) if k in QUOTES else "")
             for k in q27})

D = dict(dirs=dirs, parsed=parsed, seed1=seed1, effort32k=effort32k, compare=compare, natural=natural,
         notewins=notewins, keep=keep, arms=arms, effort=effort, dose=dose, train=train, cost=cost, lorenz=lorenz, probe=probe)
(ROOT / "docs/data.js").write_text("window.DATA = " + json.dumps(D, separators=(",", ":")) + ";\n")
print("wrote docs/data.js:", ", ".join(D))
