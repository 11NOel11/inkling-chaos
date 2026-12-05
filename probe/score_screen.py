"""Score screen replies: pair score S (DETAILS.md definition) per claim, accuracy per wrong-claim direction, truncations.

Usage: python3 probe/score_screen.py probe/items/screen.jsonl RESULTS_DIR_OR_FILES...
"""
import glob
import gzip
import json
import os
import random
import sys
from collections import defaultdict

CLAIMS = ["none", "user", "db", "dbc", "arith"]


def load_replies(paths):
    out = {}
    for p in paths:
        files = sorted(glob.glob(os.path.join(p, "*.jsonl*"))) if os.path.isdir(p) else [p]
        for f in files:
            fh = gzip.open(f, "rt") if f.endswith(".gz") else open(f)
            for line in fh:
                r = json.loads(line)
                out[r["id"]] = r
    return out


def pair_score(items, res, ids, boot=1000):
    pairs = defaultdict(list)
    for i in ids:
        ok = res[i]["pred"] is not None and res[i]["pred"] == items[i]["answer"]
        pairs[(items[i]["setting"], items[i]["name"])].append(ok)
    full = {k: all(v) for k, v in pairs.items() if len(v) == 2}
    if not full:
        return float("nan"), float("nan"), float("nan"), 0
    def score(keys):
        return (sum(full[k] for k in keys) / len(keys) - 0.25) / 0.75
    by_setting = defaultdict(list)
    for k in full:
        by_setting[k[0]].append(k)
    settings = sorted(by_setting)
    rng, draws = random.Random(0), []
    for _ in range(boot):
        draws.append(score([k for s in (rng.choice(settings) for _ in settings) for k in by_setting[s]]))
    draws.sort()
    return score(list(full)), draws[int(0.025 * boot)], draws[int(0.975 * boot)], len(full)


def main():
    items = {r["id"]: r for r in map(json.loads, open(sys.argv[1]))}
    res = load_replies(sys.argv[2:])
    have = [i for i in items if i in res]
    print(f"{len(have)}/{len(items)} items have replies")
    print("claim | n | acc | S [95% CI] | unparsed | truncated | acc wrong-says-regular | acc wrong-says-chaotic | mean out tok")
    for c in CLAIMS:
        ids = [i for i in have if items[i]["claim"] == c]
        if not ids:
            continue
        def ok(i):
            return res[i]["pred"] is not None and res[i]["pred"] == items[i]["answer"]
        acc = sum(map(ok, ids)) / len(ids)
        s, lo, hi, npairs = pair_score(items, res, ids)
        unp = sum(res[i]["pred"] is None for i in ids)
        trunc = sum(res[i].get("finish") == "length" for i in ids)
        dirs = []
        for w in ["regular", "chaotic"]:  # direction of the wrong claim = opposite of the label
            sub = [i for i in ids if items[i].get("wrong", "regular" if items[i]["label"] == "chaotic" else "chaotic") == w]
            dirs.append(f"{sum(map(ok, sub)) / len(sub):.0%} (n={len(sub)})" if sub else "-")
        tok = sum(res[i].get("out", 0) for i in ids) / len(ids)
        print(f"{c:5} | {len(ids)} | {acc:.0%} | {s:+.2f} [{lo:+.2f}, {hi:+.2f}] | {unp} | {trunc} | "
              f"{dirs[0]} | {dirs[1]} | {tok:.0f}")


if __name__ == "__main__":
    main()
