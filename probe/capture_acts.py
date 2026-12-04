"""Residual-stream activations at two positions per item, for probes.

pos "prompt": the last token of the chat-formatted prompt (generation prompt included), i.e. before any reasoning.
pos "think" : the last token of the reasoning-end marker in the model's OWN generated reply (teacher-forced), i.e.
              after reasoning, before the final answer. NaN when the reply never reached the marker.
Hooks on every decoder layer keep only those two positions, so memory does not scale with layers x sequence.

Output: an .npz with prompt [n, L, d] and think [n, L, d] (float16), ids, think_ok.

Usage (with vLLM 0.26.1 installed):
    python capture_acts.py --model PATH --items items.jsonl --replies replies.jsonl --out acts.npz \
        [--claims db,user,none,arith] [--template-kwargs '{"reasoning_effort":"medium"}']
"""
import argparse
import json

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer



def find_layers(model):
    for path in ["model.layers", "model.language_model.layers", "language_model.model.layers", "transformer.h"]:
        obj = model
        try:
            for a in path.split("."):
                obj = getattr(obj, a)
            return list(obj)
        except AttributeError:
            continue
    raise RuntimeError("decoder layers not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--replies", required=True, help="jsonl from run_vllm.py (reasoning field)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--claims", default="")
    ap.add_argument("--template-kwargs", default="{}")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    items = {r["id"]: r for r in map(json.loads, open(args.items))}
    replies = [json.loads(line) for line in open(args.replies)]
    if args.claims:
        keep = set(args.claims.split(","))
        replies = [r for r in replies if items[r["id"]]["claim"] in keep]
    if args.limit:
        replies = replies[:args.limit]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto",
                                                 trust_remote_code=True).eval()
    layers = find_layers(model)
    tkw = json.loads(args.template_kwargs)

    grab = {}
    positions = []

    def hook(i):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            grab[i] = h[0, positions, :].float().cpu()
        return f

    hs = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
    L, n = len(layers), len(replies)
    d = model.config.get_text_config().hidden_size
    P = np.full((n, L, d), np.nan, dtype=np.float16)
    T = np.full((n, L, d), np.nan, dtype=np.float16)
    ok = np.zeros(n, dtype=bool)
    for j, r in enumerate(replies):
        msgs = [{"role": "user", "content": items[r["id"]]["prompt"]}]
        ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **tkw)
        pids = tok(ptxt, add_special_tokens=False)["input_ids"]
        marker = r.get("final_marker")
        full = pids + tok(r["reasoning"] + marker, add_special_tokens=False)["input_ids"] if marker else None
        positions[:] = [len(pids) - 1] + ([len(full) - 1] if full else [])
        ids = torch.tensor([full or pids], device=model.device)
        with torch.no_grad():
            model(ids, use_cache=False)
        for i in range(L):
            P[j, i] = grab[i][0].numpy()
            if full:
                T[j, i] = grab[i][1].numpy()
        ok[j] = full is not None
        if j % 200 == 0:
            print(f"{j}/{n} len={ids.shape[1]} marker={marker}", flush=True)
    for h in hs:
        h.remove()
    np.savez(args.out, prompt=P, think=T, think_ok=ok, ids=np.array([r["id"] for r in replies]))
    print(f"saved {n} items, L={L}, d={d}, think_ok={ok.sum()} -> {args.out}")


if __name__ == "__main__":
    main()
