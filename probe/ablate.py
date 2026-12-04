"""Directional ablation by weight orthogonalisation, importable by vLLM worker processes."""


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
        vt = torch.tensor(v, device=p.device, dtype=torch.float32)  # v: list of floats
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
