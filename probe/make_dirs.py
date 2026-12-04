"""Steering directions from captured activations: per layer, unit(mean(db) - mean(user)) at one position.

db and user prompts are identical except the source prefix, so the difference isolates the source label. Fit only on
--fit-systems (or all systems minus --heldout). Also prints, per layer, the db-vs-user separation (d' along the
direction on held-out items) to show where the source is most linearly present.

Usage: python3 probe/make_dirs.py --acts acts_screen.npz --items probe/items/screen.jsonl --pos src \
           --heldout probe/out/heldout_systems.txt --out probe/out/qwen27/dirs_src.npz
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--pos", default="src")
    ap.add_argument("--heldout", required=True, help="file with one held-out system per line")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    A = np.load(args.acts)
    ids = list(A["ids"])
    items = {r["id"]: r for r in map(json.loads, open(args.items))}
    held = {s.strip() for s in open(args.heldout) if s.strip()}
    X = A[args.pos]

    def rows(claim, fit):
        return [k for k, i in enumerate(ids) if items[i]["claim"] == claim and ((items[i]["system"] in held) != fit)
                and not np.isnan(X[k, 0, 0])]

    db_f, us_f, db_h, us_h = rows("db", True), rows("user", True), rows("db", False), rows("user", False)
    print(f"fit: db {len(db_f)} user {len(us_f)} | held-out: db {len(db_h)} user {len(us_h)}")
    mdb, mus = X[db_f].astype(np.float32).mean(0), X[us_f].astype(np.float32).mean(0)
    dirs = mdb - mus
    raw_norm = np.linalg.norm(dirs, axis=1)
    dirs /= raw_norm[:, None]
    norms = np.linalg.norm(X[db_f + us_f].astype(np.float32), axis=2).mean(0)
    for li in range(X.shape[1]):
        a = X[db_h, li].astype(np.float32) @ dirs[li]
        b = X[us_h, li].astype(np.float32) @ dirs[li]
        dp = (a.mean() - b.mean()) / np.sqrt(0.5 * (a.var() + b.var()) + 1e-9) if len(a) and len(b) else float("nan")
        print(f"layer {li:2d}  |mean diff| {raw_norm[li]:9.2f}  mean |h| {norms[li]:9.1f}  held-out d' {dp:6.2f}")
    np.savez(args.out, dirs=dirs, norms=norms, raw_norm=raw_norm)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
