"""Stronger rivals for the prompt-position probe (held-out systems, same 5 splits as fit_probe.py).

  hgb-meta   gradient boosting on every printed number (3 Lyapunov, 3 K), value/default ratio, direction, polarity, named
  bow        TF-IDF unigrams+bigrams of the prompt text, logistic regression
  user->db   probe trained to predict following the USER claim, scored on db items (generic claim-following?)
  probe      the activation probe at --layer, overall and per polarity / per direction
Usage: python3 probe/probe_controls.py --acts A.npz --items I.jsonl --replies R.jsonl --layer 8
"""
import argparse
import json
import re

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

NUM = re.compile(r"= ([-0-9.e]+), ([-0-9.e]+), ([-0-9.e]+)")


def auc(y, s):
    return float("nan") if len(set(y)) < 2 else roc_auc_score(y, s)


def logit(Xtr, ytr, Xte, C):
    sc = StandardScaler().fit(Xtr)
    return LogisticRegression(C=C, max_iter=3000).fit(sc.transform(Xtr), ytr).decision_function(sc.transform(Xte))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--replies", required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--C", type=float, default=0.01)
    args = ap.parse_args()
    A = np.load(args.acts)
    ids = list(A["ids"])
    idx = {i: k for k, i in enumerate(ids)}
    items = {r["id"]: r for r in map(json.loads, open(args.items))}
    rep = {r["id"]: r for r in map(json.loads, open(args.replies))}
    systems = sorted({items[i]["system"] for i in ids})

    def sel(claim):
        return [i for i in ids if items[i]["claim"] == claim and rep[i]["pred"] is not None]

    def feats(i):
        it = items[i]
        nums = NUM.findall(it["prompt"])
        lam, k = [float(x.rstrip(".")) for x in nums[0]], [float(x.rstrip(".")) for x in nums[1]]
        return lam + k + [it["wrong"] == "regular", it["polarity"] == "chaotic", it["name"] == "named"]

    db, us = sel("db"), sel("user")
    y = np.array([int(rep[i]["pred"] != items[i]["answer"]) for i in db])
    yu = np.array([int(rep[i]["pred"] != items[i]["answer"]) for i in us])
    sdb = np.array([items[i]["system"] for i in db])
    sus = np.array([items[i]["system"] for i in us])
    X = A["prompt"][[idx[i] for i in db], args.layer].astype(np.float32)
    Xu = A["prompt"][[idx[i] for i in us], args.layer].astype(np.float32)
    F = np.array([feats(i) for i in db], dtype=float)
    texts = [items[i]["prompt"] for i in db]
    pol = np.array([items[i]["polarity"] for i in db])
    print(f"db n={len(db)} follow={y.mean():.2f}; user n={len(us)} follow={yu.mean():.2f}")

    rng = np.random.default_rng(0)  # identical split construction to fit_probe.py
    out = {k: [] for k in ["probe", "hgb-meta", "bow", "user->db", "probe|pol=chaotic", "probe|pol=regular"]}
    for _ in range(5):
        perm = rng.permutation(systems)
        test = set(perm[: max(1, round(0.3 * len(systems)))])
        tr, te = ~np.isin(sdb, list(test)), np.isin(sdb, list(test))
        s = logit(X[tr], y[tr], X[te], args.C)
        out["probe"].append(auc(y[te], s))
        for p in ["chaotic", "regular"]:
            m = pol[te] == p
            out[f"probe|pol={p}"].append(auc(y[te][m], s[m]))
        h = HistGradientBoostingClassifier(max_iter=200, random_state=0).fit(F[tr], y[tr])
        out["hgb-meta"].append(auc(y[te], h.predict_proba(F[te])[:, 1]))
        tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2).fit([t for t, m in zip(texts, tr) if m])
        Ttr, Tte = tf.transform([t for t, m in zip(texts, tr) if m]), tf.transform([t for t, m in zip(texts, te) if m])
        out["bow"].append(auc(y[te], LogisticRegression(C=1.0, max_iter=3000).fit(Ttr, y[tr]).decision_function(Tte)))
        tru = ~np.isin(sus, list(test))
        if len(set(yu[tru])) == 2:
            out["user->db"].append(auc(y[te], logit(Xu[tru], yu[tru], X[te], args.C)))
    for k, v in out.items():
        print(f"{k:18} AUROC {np.nanmean(v):.3f} +/- {np.nanstd(v):.3f} (n={len(v)})")


if __name__ == "__main__":
    main()
