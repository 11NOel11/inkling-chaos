"""Directional ablation by weight orthogonalisation, importable by vLLM worker processes."""


def orthogonalize(model, v):
    """Directional ablation as weight orthogonalisation (Arditi et al. 2024): every matrix that WRITES to the residual
    stream (token embedding, attention/linear-attention output projections, dense or shared-expert MLP down
    projections, AND routed-expert down projections stored as 3-D [experts, hidden, inter] tensors named w2_weight)
    is projected so its output has no component along v. Runs inside each vLLM worker; returns counts and the max
    leftover |v.W|. Raises if the model has 3-D expert weights and none were edited (a silent partial ablation)."""
    import torch
    n, n_exp, worst, seen_exp = 0, 0, 0.0, 0
    for name, p in model.named_parameters():
        vt = None
        if p.dim() == 3 and name.endswith("w2_weight"):
            seen_exp += 1
            vt = torch.tensor(v, device=p.device, dtype=torch.float32)
            W = p.data.float()
            if W.shape[1] == vt.shape[0]:                 # [E, hidden, inter]
                W -= vt[None, :, None] * torch.einsum("h,ehi->ei", vt, W)[:, None, :]
                worst = max(worst, float(torch.einsum("h,ehi->ei", vt, W).abs().max()))
            elif W.shape[2] == vt.shape[0]:               # [E, inter, hidden] (transposed kernel layout)
                W -= torch.einsum("eih,h->ei", W, vt)[:, :, None] * vt[None, None, :]
                worst = max(worst, float(torch.einsum("eih,h->ei", W, vt).abs().max()))
            else:
                raise RuntimeError(f"expert weight {name} shape {tuple(W.shape)} has no hidden-size axis")
            p.data.copy_(W.to(p.dtype))
            n += 1
            n_exp += 1
            continue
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
    if seen_exp and n_exp != seen_exp:
        raise RuntimeError(f"edited {n_exp} of {seen_exp} expert tensors")
    return {"edited": n, "experts_edited": n_exp, "max_leftover": worst}
