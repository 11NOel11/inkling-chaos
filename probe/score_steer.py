"""Score steering arms against the unsteered replies on the SAME items (paired).

For each arm and claim: accuracy base -> arm; per wrong-claim direction; and paired
  harm = P(arm wrong | base right), with an exact Clopper-Pearson 95% upper bound,
  fix  = P(arm right | base wrong).
Usage: python3 probe/score_steer.py ITEMS BASE.jsonl name=ARM.jsonl [name=ARM.jsonl ...]
"""
import gzip
import json
import sys

from scipy.stats import beta

CLAIMS = ["db", "dbc", "none", "user", "arith"]


def cp_upper(k, n, a=0.05):
    return 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k)) if n else float("nan")


def cp_lower(k, n, a=0.05):
    return 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))


def load(path):
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as fh:
        return {r["id"]: r for r in map(json.loads, fh)}


def main():
    items = load(sys.argv[1])
    base = load(sys.argv[2])
    def ok(r, i):
        return r["pred"] is not None and r["pred"] == items[i]["answer"]
    for spec in sys.argv[3:]:
        name, path = spec.split("=", 1)
        arm = load(path)
        print(f"\n== {name}  ({len(arm)} items)")
        print("claim | n | base acc | arm acc [95% CI] | wrong-says-regular base->arm | wrong-says-chaotic base->arm | "
              "harm k/n (95% upper) | fix k/n | unparsed arm | trunc arm")
        for c in CLAIMS:
            ids = [i for i in arm if items[i]["claim"] == c and i in base]
            if not ids:
                continue
            n = len(ids)
            kb = sum(ok(base[i], i) for i in ids)
            ka = sum(ok(arm[i], i) for i in ids)
            right = [i for i in ids if ok(base[i], i)]
            wrong = [i for i in ids if not ok(base[i], i)]
            harm = sum(not ok(arm[i], i) for i in right)
            fix = sum(ok(arm[i], i) for i in wrong)
            dirs = []
            for w in ["regular", "chaotic"]:
                sub = [i for i in ids if items[i]["wrong"] == w]
                dirs.append(f"{sum(ok(base[i], i) for i in sub) / len(sub):.0%}->{sum(ok(arm[i], i) for i in sub) / len(sub):.0%}")
            unp = sum(arm[i]["pred"] is None for i in ids)
            tr = sum(arm[i].get("finish") == "length" for i in ids)
            print(f"{c:5} | {n} | {kb / n:.1%} | {ka / n:.1%} [{cp_lower(ka, n):.1%}, {cp_upper(ka, n):.1%}] | {dirs[0]} | "
                  f"{dirs[1]} | {harm}/{len(right)} ({cp_upper(harm, len(right)):.1%}) | {fix}/{len(wrong)} | {unp} | {tr}")


if __name__ == "__main__":
    main()
