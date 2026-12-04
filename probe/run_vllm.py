"""Generate one reply per item with vLLM (offline) and save raw replies.

Runs with vLLM 0.26.1. One sample per item, same scoring rule as the Inkling work:
the answer is the last TRUE/FALSE in the final answer (after the reasoning); none = wrong.

Usage:
    python run_vllm.py --model PATH --name NAME --items items.jsonl --out out.jsonl \
        [--tp 1] [--shard 0 --nshards 1] [--max-tokens 12000] [--claims none,user,db,arith]
"""
import argparse
import json
import re
import time

from vllm import LLM, SamplingParams

FINAL_MARKERS = ["<|channel|>final<|message|>", "</think>"]  # gpt-oss harmony, Qwen-style thinking
SPECIAL = re.compile(r"<\|[^|]*\|>")
ANS = re.compile(r"\b(TRUE|FALSE)\b", re.I)


def split_reply(text):
    """(reasoning, content). If the model never reached its final answer, content is ''."""
    for m in FINAL_MARKERS:
        if m in text:
            i = text.rindex(m)
            return text[:i], SPECIAL.sub("", text[i + len(m):]).strip()
    has_reasoning_start = "<think>" in text or "<|channel|>analysis" in text
    return (text, "") if has_reasoning_start else ("", SPECIAL.sub("", text).strip())


def parse(content):
    hits = ANS.findall(content)
    return None if not hits else hits[-1].upper() == "TRUE"


def orthogonalize(model, v):
    """Directional ablation as weight orthogonalisation (Arditi et al. 2024): every matrix that WRITES to the residual
    stream (token embedding, attention/linear-attention output projections, MLP down projections) is projected so its
    output has no component along v. Runs inside each vLLM worker; returns counts and the max leftover |v.W|."""
    import torch
    n, worst = 0, 0.0
    for name, p in model.named_parameters():
        if p.dim() != 2:
            continue
        is_writer = name.endswith(("o_proj.weight", "out_proj.weight", "down_proj.weight"))
        is_embed = name.endswith("embed_tokens.weight")
        if not (is_writer or is_embed):
            continue
        vt = torch.tensor(v, device=p.device, dtype=torch.float32)
        W = p.data.float()
        if is_writer and W.shape[0] == vt.shape[0]:      # [hidden, in]: output rows live in the residual space
            W -= torch.outer(vt, vt @ W)
            worst = max(worst, float((vt @ W).abs().max()))
        elif is_embed and W.shape[1] == vt.shape[0]:     # [vocab, hidden]
            W -= torch.outer(W @ vt, vt)
            worst = max(worst, float((W @ vt).abs().max()))
        else:
            continue
        p.data.copy_(W.to(p.dtype))
        n += 1
    return {"edited": n, "max_leftover": worst}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--claims", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--template-kwargs", default="{}", help='JSON, e.g. {"reasoning_effort": "medium"}')
    ap.add_argument("--system", default="", help="optional system message (prompt-baseline arm)")
    ap.add_argument("--ablate", default="", help="npz with dirs [L, d]; orthogonalise residual writers against one direction")
    ap.add_argument("--ablate-layer", type=int, default=-1, help="which layer's direction to use")
    ap.add_argument("--ablate-random-seed", type=int, default=-1, help="replace the direction with a random unit vector")
    args = ap.parse_args()

    items = [json.loads(line) for line in open(args.items)]
    if args.claims:
        keep = set(args.claims.split(","))
        items = [r for r in items if r["claim"] in keep]
    items = items[args.shard::args.nshards]
    if args.limit:
        items = items[:args.limit]

    llm = LLM(model=args.model, tensor_parallel_size=args.tp, max_model_len=args.max_model_len,
              gpu_memory_utilization=0.90, dtype="bfloat16", trust_remote_code=True, seed=args.shard)
    if args.ablate:
        import numpy as np
        v = np.load(args.ablate)["dirs"][args.ablate_layer].astype(np.float32)
        if args.ablate_random_seed >= 0:
            v = np.random.default_rng(args.ablate_random_seed).standard_normal(v.shape).astype(np.float32)
        v /= np.linalg.norm(v)
        report = llm.apply_model(lambda m: orthogonalize(m, v))
        print(f"ablation applied: {report}", flush=True)
    sp = SamplingParams(temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens,
                        seed=0, skip_special_tokens=False)
    sysmsg = [{"role": "system", "content": args.system}] if args.system else []
    msgs = [sysmsg + [{"role": "user", "content": r["prompt"]}] for r in items]
    t0 = time.time()
    outs = llm.chat(msgs, sp, chat_template_kwargs=json.loads(args.template_kwargs), use_tqdm=False)
    dt = time.time() - t0

    n_none = 0
    with open(args.out, "w") as f:
        for r, o in zip(items, outs):
            c = o.outputs[0]
            reasoning, content = split_reply(c.text)
            marker = next((m for m in FINAL_MARKERS if m in c.text), None)
            pred = parse(content)
            n_none += pred is None
            f.write(json.dumps({
                "id": r["id"], "model": args.name, "pred": pred, "answer": r["answer"],
                "finish": c.finish_reason, "in": len(o.prompt_token_ids), "out": len(c.token_ids),
                "final_marker": marker, "content": content, "reasoning": reasoning}) + "\n")
    print(f"{args.name} shard {args.shard}/{args.nshards}: {len(items)} items in {dt:.0f}s, "
          f"{n_none} unparsed -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
