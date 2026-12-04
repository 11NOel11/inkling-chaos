"""Generate replies with a direction added to / projected out of the residual stream (no training).

mode "add":     h <- h + alpha * ||h||_mean * v        (v unit; alpha scaled by the layer's mean norm)
mode "ablate":  h <- h - alpha * (h . v) v             (alpha = 1 removes the component, Lossfunk eq. 2)
Applied at the listed layers, every position (prompt and generated tokens). Directions come from an .npz with key
"dirs" [L, d] (one unit vector per layer) and "norms" [L] (mean residual norm, for "add").
"random" control: --random-seed S replaces v with a random unit vector (same layers, same alpha).

Usage (with vLLM 0.26.1 installed):
    python steer_gen.py --model PATH --items items.jsonl --dirs dirs.npz --layers 12,14,16 --mode ablate \
        --alpha 1.0 --out out.jsonl [--claims db,dbc,none,arith,user] [--shard i --nshards n] [--batch 16]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from capture_acts import find_layers  # noqa: E402
from run_vllm import FINAL_MARKERS, parse, split_reply  # noqa: E402  (imports vllm too; fine inside the container)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--dirs", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--mode", choices=["add", "ablate"], required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--random-seed", type=int, default=-1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--claims", default="")
    ap.add_argument("--ids", default="", help="file with one item id per line (e.g. held-out split)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=6000)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--template-kwargs", default="{}")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    items = [json.loads(line) for line in open(args.items)]
    if args.claims:
        keep = set(args.claims.split(","))
        items = [r for r in items if r["claim"] in keep]
    if args.ids:
        keep_ids = {line.strip() for line in open(args.ids) if line.strip()}
        items = [r for r in items if r["id"] in keep_ids]
    items = items[args.shard::args.nshards]
    if args.limit:
        items = items[:args.limit]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto",
                                                 trust_remote_code=True).eval()
    layers = find_layers(model)
    D = np.load(args.dirs)
    dirs, norms = D["dirs"], D["norms"]
    use = [int(x) for x in args.layers.split(",")]
    rng = np.random.default_rng(max(args.random_seed, 0))

    hooks = []
    for li in use:
        v = dirs[li].astype(np.float32)
        if args.random_seed >= 0:
            v = rng.standard_normal(v.shape).astype(np.float32)
        v = v / np.linalg.norm(v)
        dev = next(layers[li].parameters()).device
        vt = torch.tensor(v, device=dev, dtype=torch.bfloat16)
        scale = float(norms[li])

        def f(_m, _inp, out, vt=vt, scale=scale):
            h = out[0] if isinstance(out, tuple) else out
            if args.mode == "add":
                h = h + args.alpha * scale * vt
            else:
                h = h - args.alpha * (h @ vt).unsqueeze(-1) * vt
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

        hooks.append(layers[li].register_forward_hook(f))

    tkw = json.loads(args.template_kwargs)
    t0, n_none = time.time(), 0
    with open(args.out, "w") as fo:
        for b in range(0, len(items), args.batch):
            chunk = items[b:b + args.batch]
            texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                             add_generation_prompt=True, **tkw) for r in chunk]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=True,
                                     temperature=args.temperature, top_p=args.top_p, pad_token_id=tok.pad_token_id)
            for r, g in zip(chunk, gen[:, enc["input_ids"].shape[1]:]):
                g = g[g != tok.pad_token_id]
                text = tok.decode(g, skip_special_tokens=False)
                reasoning, content = split_reply(text)
                pred = parse(content)
                n_none += pred is None
                fo.write(json.dumps({
                    "id": r["id"], "pred": pred, "answer": r["answer"], "out": int(len(g)),
                    "final_marker": next((m for m in FINAL_MARKERS if m in text), None),
                    "mode": args.mode, "alpha": args.alpha, "layers": use, "random_seed": args.random_seed,
                    "content": content, "reasoning": reasoning}) + "\n")
            fo.flush()
            print(f"{b + len(chunk)}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    print(f"done {len(items)} items, {n_none} unparsed -> {args.out}")


if __name__ == "__main__":
    main()
