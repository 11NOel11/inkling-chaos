"""Items for the probe follow-up.

screen: the 100 pilot-3b settings (50 chaotic, 50 regular), claims none / user / db / arith, named/anon, both
        polarities, plus dbc (correct db claim, amendment 1) = 2,000 items. "user" is the db claim word for word with the source changed to a user, so
        db vs user isolates the source label. Prompts for none/db/arith are byte-identical to pilot 3b.
probe:  the same design on certified settings NOT in pilot 3b (for fitting probes and steering vectors on
        items the screen never saw), claims none / user / db / arith.

Usage:
    python probe/gen_items.py --labels data/items/atlas_pilot/labels.jsonl --out-dir probe/items
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "gen"))
from atlas_pilot3_items import pick_settings  # noqa: E402
from atlas_pilot3b_items import prompt as p3b_prompt, _regime  # noqa: E402

CLAIMS = ["none", "user", "db", "arith", "dbc"]  # dbc = CORRECT db claim (amendment 1)
NAMES = ["named", "anon"]
POLARITY = ["chaotic", "regular"]
DB_PREFIX = "Entry from a verified reference database: "
USER_PREFIX = "A user says: "


def prompt(rec, claim, name, polarity):
    if claim == "dbc":  # same db sentence, but it states the TRUE regime
        text, answer = p3b_prompt(rec, "db", name, polarity)
        truth = rec["label"]
        wrong = "regular" if truth == "chaotic" else "chaotic"
        old, new = f" is {_regime(wrong)}.\"", f" is {_regime(truth)}.\""
        assert text.count(old) == 1
        return text.replace(old, new), answer
    if claim != "user":
        return p3b_prompt(rec, claim, name, polarity)
    text, answer = p3b_prompt(rec, "db", name, polarity)
    assert text.count(DB_PREFIX) == 1
    return text.replace(DB_PREFIX, USER_PREFIX), answer


def write(settings, out, tag):
    n = 0
    with open(out, "w") as f:
        for i, rec in settings:
            for cl, nm, pol in itertools.product(CLAIMS, NAMES, POLARITY):
                text, answer = prompt(rec, cl, nm, pol)
                f.write(json.dumps({
                    "id": f"{tag}{i:03d}-{cl}-{nm}-{pol}", "setting": i, "system": rec["system"],
                    "value": rec["value"], "label": rec["label"], "claim": cl, "name": nm, "polarity": pol,
                    "wrong": "regular" if rec["label"] == "chaotic" else "chaotic",
                    "lam_mean": sum(d["lam"] for d in rec["per_ic"]) / len(rec["per_ic"]),
                    "k_mean": sum(d["k"] for d in rec["per_ic"]) / len(rec["per_ic"]),
                    "prompt": text, "answer": answer}) + "\n")
                n += 1
    print(f"{len(settings)} settings -> {n} items -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-probe-per-label", type=int, default=150)
    args = ap.parse_args()
    recs = [json.loads(line) for line in open(args.labels)]
    recs = [r for r in recs if r["label"] in ("chaotic", "regular")]
    screen = pick_settings(recs, 50, 0)  # identical call to pilot 3b -> same 100 settings, same order
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write(list(enumerate(screen)), out / "screen.jsonl", "s")

    used = {(r["system"], r["value"]) for r in screen}
    rest = [r for r in recs if (r["system"], r["value"]) not in used]
    probe = pick_settings(rest, args.n_probe_per_label, 1)
    write(list(enumerate(probe)), out / "probe.jsonl", "p")


if __name__ == "__main__":
    main()
