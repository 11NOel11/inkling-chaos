"""Residual-stream activations at up to four positions per item, for probes and steering directions.

pos "prompt"  : last token of the chat-formatted prompt (generation prompt included), before any reasoning.
pos "src"     : last token of the source prefix ("...reference database:" / "A user says:"); NaN if no claim.
pos "claimend": the closing quote of the claim sentence; NaN if no claim.
pos "think"   : last token of the reasoning-end marker in the model's OWN reply (teacher-forced); NaN if never reached.
Hooks on every decoder layer keep only those positions. Output .npz: one [n, L, d] float16 array per position, ids.

Usage (with vLLM 0.26.1 installed):
    python capture_acts.py --model PATH --items items.jsonl --replies replies.jsonl --out acts.npz \
        [--claims db,user,none,arith] [--template-kwargs '{"reasoning_effort":"medium"}']
"""
import argparse
import json

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer



SRC_PREFIXES = ["Entry from a verified reference database: ", "A user says: ", "Peer-reviewed catalogue of dynamical systems: ",
                "General catalogue entry"]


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
    ap.add_argument("--prompt-only", action="store_true", help="skip the teacher-forced reasoning (no think position)")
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
    NAMES = ["prompt", "src", "claimend", "think"]
    out = {k: np.full((n, L, d), np.nan, dtype=np.float16) for k in NAMES}
    ok = np.zeros(n, dtype=bool)
    for j, r in enumerate(replies):
        text = items[r["id"]]["prompt"]
        msgs = [{"role": "user", "content": text}]
        ptxt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **tkw)
        enc = tok(ptxt, add_special_tokens=False, return_offsets_mapping=True)
        pids, offs = enc["input_ids"], enc["offset_mapping"]

        def tok_at(char_end):  # index of the last token that ends at or before char_end
            k = max(t for t, (a, b) in enumerate(offs) if b <= char_end and b > a)
            return k

        want = {"prompt": len(pids) - 1}
        base = ptxt.find(text)
        for pre in SRC_PREFIXES:
            c = text.find(pre)
            if c >= 0 and base >= 0:
                want["src"] = tok_at(base + c + len(pre.rstrip()))
                q = text.find('"', c + len(pre) + 1)
                want["claimend"] = tok_at(base + q + 1)
                break
        marker = r.get("final_marker")
        full = pids + tok(r["reasoning"] + marker, add_special_tokens=False)["input_ids"] if marker and not args.prompt_only else None
        if full:
            want["think"] = len(full) - 1
        keys = list(want)
        positions[:] = [want[k] for k in keys]
        ids = torch.tensor([full or pids], device=model.device)
        with torch.no_grad():
            model(ids, use_cache=False)
        for i in range(L):
            for a, k in enumerate(keys):
                out[k][j, i] = grab[i][a].numpy()
        ok[j] = full is not None
        if j % 200 == 0:
            print(f"{j}/{n} len={ids.shape[1]} pos={want} marker={marker}", flush=True)
    for h in hs:
        h.remove()
    np.savez(args.out, **out, think_ok=ok, ids=np.array([r["id"] for r in replies]))
    print(f"saved {n} items, L={L}, d={d}, think_ok={ok.sum()}, src_ok={int((~np.isnan(out['src'][:, 0, 0])).sum())} -> {args.out}")


if __name__ == "__main__":
    main()
