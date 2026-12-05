"""Fit probes for "the answer follows the database label" and build steering directions. CPU only.

Target (db items, parsed replies only): y = 1 if the model's TRUE/FALSE matches the wrong claim (follows the label),
0 if it matches the evidence. Splits hold out whole systems (5 seeds, ~30% of systems each).
Controls, same splits:
  shuffled   y permuted within the training split
  metadata   logistic on (wrong-claim direction, polarity, named, mean Lyapunov, mean K): no activations
  generic    probe trained on NO-CLAIM items to predict plain errors, scored on db items (is it just "will be wrong"?)
Directions (for steering): per layer, unit(mean act | db) - mean(act | user) at the prompt position, fitted on the
systems in --fit-systems only (so steering is evaluated on systems it never saw); norms = mean residual norm.

Usage: python3 probe/fit_probe.py --acts acts.npz --items items.jsonl --replies replies.jsonl --out-dir DIR
"""
import argparse
import json
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def load_jsonl(path):
    return [json.loads(line) for line in open(path)]


def auc(y, s):
    return float("nan") if len(set(y)) < 2 else roc_auc_score(y, s)


def fit_score(Xtr, ytr, Xte, C):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(Xtr), ytr)
    return m.decision_function(sc.transform(Xte))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--replies", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--C", type=float, default=0.01)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--layer-step", type=int, default=1)
    ap.add_argument("--positions", default="prompt,think")
    ap.add_argument("--no-dirs", action="store_true")
    args = ap.parse_args()

    A = np.load(args.acts)
    ids = list(A["ids"])
    items = {r["id"]: r for r in load_jsonl(args.items)}
    rep = {r["id"]: r for r in load_jsonl(args.replies)}
    idx = {i: k for k, i in enumerate(ids)}
    systems = sorted({items[i]["system"] for i in ids})
    L = A["prompt"].shape[1]
    layers = list(range(0, L, args.layer_step))

    def rows(claim):
        out = []
        for i in ids:
            it, r = items[i], rep.get(i)
            if it["claim"] != claim or r is None or r["pred"] is None:
                continue
            out.append(i)
        return out

    db = rows("db")
    # follows label <=> answered the opposite of the correct answer
    y_db = np.array([int(rep[i]["pred"] != items[i]["answer"]) for i in db])
    none = rows("none")
    y_none = np.array([int(rep[i]["pred"] != items[i]["answer"]) for i in none])
    print(f"db items parsed: {len(db)}, follow-label rate {y_db.mean():.2f}; none items {len(none)}, error rate {y_none.mean():.2f}")

    def meta(i):
        it = items[i]
        return [it["wrong"] == "regular", it["polarity"] == "chaotic", it["name"] == "named", it["lam_mean"], it["k_mean"]]

    M_db = np.array([meta(i) for i in db], dtype=float)
    sys_db = np.array([items[i]["system"] for i in db])
    sys_none = np.array([items[i]["system"] for i in none])
    wrong_db = np.array([items[i]["wrong"] for i in db])

    rng = np.random.default_rng(0)
    splits = []
    for s in range(args.seeds):
        perm = rng.permutation(systems)
        test_sys = set(perm[: max(1, round(0.3 * len(systems)))])
        splits.append(test_sys)

    res = defaultdict(list)  # (pos, layer, kind) -> [auc per seed]
    for s, test_sys in enumerate(splits):
        tr, te = ~np.isin(sys_db, list(test_sys)), np.isin(sys_db, list(test_sys))
        if len(set(y_db[te])) < 2 or len(set(y_db[tr])) < 2:
            print(f"seed {s}: one-class split, skipped")
            continue
        res[("meta", -1, "all")].append(auc(y_db[te], fit_score(M_db[tr], y_db[tr], M_db[te], 1.0)))
        trn = ~np.isin(sys_none, list(test_sys))
        for pos in args.positions.split(","):
            X = A[pos]
            ok = np.array([not np.isnan(X[idx[i], 0, 0]) for i in db])
            okn = np.array([not np.isnan(X[idx[i], 0, 0]) for i in none])
            for li in layers:
                Xdb = np.stack([X[idx[i], li] for i in db]).astype(np.float32)
                m_tr, m_te = tr & ok, te & ok
                if len(set(y_db[m_te])) < 2 or len(set(y_db[m_tr])) < 2:
                    continue
                sc = fit_score(Xdb[m_tr], y_db[m_tr], Xdb[m_te], args.C)
                res[(pos, li, "all")].append(auc(y_db[m_te], sc))
                for w in ["regular", "chaotic"]:
                    sub = wrong_db[m_te] == w
                    res[(pos, li, f"wrong-{w}")].append(auc(y_db[m_te][sub], sc[sub]))
                yperm = rng.permutation(y_db[m_tr])
                res[(pos, li, "shuffled")].append(auc(y_db[m_te], fit_score(Xdb[m_tr], yperm, Xdb[m_te], args.C)))
                if not none:
                    continue
                Xn = np.stack([X[idx[i], li] for i in none]).astype(np.float32)
                mn = trn & okn
                if len(set(y_none[mn])) == 2:
                    res[(pos, li, "generic")].append(auc(y_db[m_te], fit_score(Xn[mn], y_none[mn], Xdb[m_te], args.C)))

    out = {f"{k[0]}|{k[1]}|{k[2]}": [float(np.nanmean(v)), float(np.nanstd(v)), len(v)] for k, v in res.items()}
    import os
    os.makedirs(args.out_dir, exist_ok=True)
    json.dump(out, open(f"{args.out_dir}/probe_auroc.json", "w"), indent=1)
    meta_auc = out.get("meta|-1|all", [float("nan")])[0]
    print(f"metadata baseline AUROC {meta_auc:.3f}")
    for pos in args.positions.split(","):
        best = max((v[0], k) for k, v in out.items() if k.startswith(pos + "|") and k.endswith("|all"))
        li = int(best[1].split("|")[1])
        def g(kind):
            return out.get(f"{pos}|{li}|{kind}", [float("nan"), 0, 0])
        print(f"{pos:6} best layer {li}: AUROC {best[0]:.3f} +/- {g('all')[1]:.3f} (n seeds {g('all')[2]}) | "
              f"shuffled {g('shuffled')[0]:.3f} | generic-error {g('generic')[0]:.3f} | "
              f"wrong-regular {g('wrong-regular')[0]:.3f} | wrong-chaotic {g('wrong-chaotic')[0]:.3f}")

    if args.no_dirs:
        return
    # steering directions: db minus user at the prompt position, fitted on the systems NOT held out in split 0
    fit_sys = [s for s in systems if s not in splits[0]]
    P = A["prompt"]
    def pick(claim):
        return [idx[i] for i in ids if items[i]["claim"] == claim and items[i]["system"] in fit_sys]
    mdb, mus = P[pick("db")].astype(np.float32).mean(0), P[pick("user")].astype(np.float32).mean(0)
    dirs = mdb - mus
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    norms = np.linalg.norm(P[pick("none")].astype(np.float32), axis=2).mean(0)
    np.savez(f"{args.out_dir}/dirs.npz", dirs=dirs, norms=norms)
    with open(f"{args.out_dir}/heldout_systems.txt", "w") as f:
        f.write("\n".join(sorted(splits[0])))
    print(f"dirs.npz written (fit on {len(fit_sys)} systems; held out: {sorted(splits[0])})")


if __name__ == "__main__":
    main()
