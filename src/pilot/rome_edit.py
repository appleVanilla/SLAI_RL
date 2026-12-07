"""Transient per-sample ROME edits for LLaVA-Med (P2: Edit-Guided Policy Optimization).

Edit site: MLP down_proj of layer l (W: d_ff -> d). Key k = down_proj input at the LAST PROMPT TOKEN
(the position that emits the first answer token). Value z = W k + delta, delta optimised so that the model
generates the ground-truth answer (MEMIT eq. 16 style, with L2 decay). Rank-one closed form (ROME eq. 2 with
damping): dW = r u^T,  u = A^{-1} k / (k^T A^{-1} k),  r = z - W k,  A = C + lam*I  (C: uncentered key covariance).
The edit is applied transiently through a forward hook: out += (x @ u) * r, so no weight copy is needed.
"""
import os, json, math, argparse, random
import torch
from common import (load_model, prompt_ids, answer_ids, load_image_tensor, completion_logprobs, load_json,
                    generate_batch, vqa_score, seed_all, AFS)


class EditHook:
    """Holds a batch of per-row rank-one edits for one down_proj module; row i gets (x_i @ u_i) * r_i."""

    def __init__(self, module):
        self.module, self.u, self.r, self.h = module, None, None, None
        self.only_pos = None  # optional: restrict to positions (list of index tensors per row)

    def set(self, u, r):  # u: [B, d_ff], r: [B, d]
        self.u, self.r = u, r
        if self.h is None:
            self.h = self.module.register_forward_hook(self._hook)

    def clear(self):
        if self.h is not None:
            self.h.remove(); self.h = None
        self.u = self.r = None

    def _hook(self, mod, inp, out):
        if self.u is None:
            return out
        x = inp[0]
        B = x.shape[0]
        u, r = self.u, self.r
        if u.shape[0] != B:  # generation with num_return_sequences expands the batch
            rep = B // u.shape[0]
            u, r = u.repeat_interleave(rep, 0), r.repeat_interleave(rep, 0)
        coef = torch.einsum("btf,bf->bt", x.float(), u.float())  # [B,T]
        return out + (coef[..., None] * r.float()[:, None, :]).to(out.dtype)


@torch.no_grad()
def key_covariance(model, tok, ip, items, image_folder, layer, n=600, bs=8):
    """Uncentered covariance of down_proj inputs at `layer` over image-conditioned prompts (all positions)."""
    mod = model.get_model().layers[layer].mlp.down_proj
    d_ff = mod.in_features
    C = torch.zeros(d_ff, d_ff, device="cuda", dtype=torch.float32)
    cnt = [0]

    def hook(m, inp):
        x = inp[0].reshape(-1, d_ff).float()
        C.add_(x.T @ x); cnt[0] += x.shape[0]
    h = mod.register_forward_pre_hook(hook)
    sub = random.sample(items, min(n, len(items)))
    for s in range(0, len(sub), bs):
        ch = sub[s:s + bs]
        P = [prompt_ids(tok, it["question"]) for it in ch]
        Cs = [answer_ids(tok, it["answer"]) for it in ch]
        I = torch.stack([load_image_tensor(os.path.join(image_folder, it["image"]), ip, model.config) for it in ch])
        completion_logprobs(model, P, Cs, I)
    h.remove()
    return C / max(cnt[0], 1)


def last_prompt_key(model, layer, P, imgs):
    """down_proj input at the last prompt position (expanded sequence) for each row."""
    mod = model.get_model().layers[layer].mlp.down_proj
    store = {}
    h = mod.register_forward_pre_hook(lambda m, inp: store.__setitem__("x", inp[0].detach()))
    dummy = [torch.tensor([2]) for _ in P]  # one eos token as completion; we read position len(prompt)-1
    with torch.no_grad():
        completion_logprobs(model, P, dummy, imgs)
    h.remove()
    x = store["x"]
    keys = []
    for i, p in enumerate(P):
        n_exp = len(p) - 1 + 576 if imgs is not None else len(p)
        keys.append(x[i, n_exp - 1].float())
    return torch.stack(keys)  # [B, d_ff]


def compute_edits(model, tok, layer, Ainv, P, C_ans, imgs, steps=25, lr=0.5, decay=0.5, clamp=4.0):
    """Optimise delta (added to down_proj output at last prompt pos) so log p(GT) is high; return (u, r, k)."""
    mod = model.get_model().layers[layer].mlp.down_proj
    k = last_prompt_key(model, layer, P, imgs)  # [B, d_ff]
    B, d = k.shape[0], mod.out_features
    with torch.no_grad():
        Wk = (k.to(mod.weight.dtype) @ mod.weight.T).float()  # [B, d]
    delta = torch.zeros(B, d, device="cuda", requires_grad=True)
    pos = [(len(p) - 1 + 576 if imgs is not None else len(p)) - 1 for p in P]
    norm_ref = Wk.norm(dim=-1, keepdim=True)

    def hook(m, inp, out):
        out = out.clone()
        for i, t in enumerate(pos):
            out[i, t] = out[i, t] + delta[i].to(out.dtype)
        return out
    h = mod.register_forward_hook(hook)
    opt = torch.optim.Adam([delta], lr=lr)
    for _ in range(steps):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lps = completion_logprobs(model, P, C_ans, imgs)
        nll = torch.stack([-lp.mean() for lp in lps])
        loss = nll.sum() + decay * (delta.norm(dim=-1) / norm_ref.squeeze(-1)).pow(2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():  # clamp delta norm (ROME clamp_norm_factor)
            n = delta.norm(dim=-1, keepdim=True)
            delta.mul_(torch.clamp(clamp * norm_ref / (n + 1e-8), max=1.0))
    h.remove()
    r = delta.detach()  # z - Wk = delta
    Ak = k @ Ainv.T  # [B, d_ff]  (Ainv symmetric)
    u = Ak / (Ak * k).sum(-1, keepdim=True)
    return u, r, k, nll.detach()


if __name__ == "__main__":
    # Pilot: edit reliability / locality / log-ratio of edited rollouts on VQA-RAD wrong train samples.
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="vqa-rad")
    ap.add_argument("--warmup", required=True)
    ap.add_argument("--layer", type=int, default=15)
    ap.add_argument("--lam", type=float, default=1e-2, help="damping as fraction of mean diag(C)")
    ap.add_argument("--n_edit", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seed_all(0)
    tok, model, ip = load_model()
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.warmup).merge_and_unload().eval()
    d = f"{AFS}/data_proc/{a.dataset}"
    train = load_json(f"{d}/train.json")
    imgdir = f"{d}/images"
    C = key_covariance(model, tok, ip, train, imgdir, a.layer)
    lam = a.lam * C.diagonal().mean()
    Ainv = torch.linalg.inv(C + lam * torch.eye(C.shape[0], device="cuda"))
    # find wrong samples (greedy) on a train subset
    sub = random.sample(train, 600)
    wrong = []
    for s in range(0, len(sub), 32):
        ch = sub[s:s + 32]
        P = [prompt_ids(tok, it["question"]) for it in ch]
        I = torch.stack([load_image_tensor(os.path.join(imgdir, it["image"]), ip, model.config) for it in ch])
        _, texts = generate_batch(model, tok, P, I, max_new_tokens=32, do_sample=False)
        for it, t in zip(ch, texts):
            sc = vqa_score(t, it["answer"], it["answer_type"])
            ok = sc.get("closed_hit", sc.get("recall", 0) >= 0.999)
            if not ok:
                wrong.append(it)
    wrong = wrong[:a.n_edit]
    probe = random.sample(train, 64)  # locality probe set
    hk = EditHook(model.get_model().layers[a.layer].mlp.down_proj)
    stats = {"n_wrong": len(wrong), "rel": [], "loc_change": [], "logratio_gt": []}
    for s in range(0, len(wrong), 8):
        ch = wrong[s:s + 8]
        P = [prompt_ids(tok, it["question"]) for it in ch]
        Ca = [answer_ids(tok, it["answer"]) for it in ch]
        I = torch.stack([load_image_tensor(os.path.join(imgdir, it["image"]), ip, model.config) for it in ch])
        u, r, k, _ = compute_edits(model, tok, a.layer, Ainv, P, Ca, I)
        # reliability: greedy answer under edit
        hk.set(u, r)
        _, texts = generate_batch(model, tok, P, I, max_new_tokens=32, do_sample=False)
        with torch.no_grad():
            lp_edit = [x.sum().item() for x in completion_logprobs(model, P, Ca, I)]
        hk.clear()
        with torch.no_grad():
            lp_base = [x.sum().item() for x in completion_logprobs(model, P, Ca, I)]
        for it, t, le, lb in zip(ch, texts, lp_edit, lp_base):
            sc = vqa_score(t, it["answer"], it["answer_type"])
            stats["rel"].append(float(sc.get("closed_hit", sc.get("recall", 0))))
            stats["logratio_gt"].append(le - lb)
        # locality: mean |delta log p| of probe GT answers when edit of row 0 is applied to all probe rows
        Pp = [prompt_ids(tok, it["question"]) for it in probe[:16]]
        Cp = [answer_ids(tok, it["answer"]) for it in probe[:16]]
        Ip = torch.stack([load_image_tensor(os.path.join(imgdir, it["image"]), ip, model.config) for it in probe[:16]])
        with torch.no_grad():
            base = torch.tensor([x.mean().item() for x in completion_logprobs(model, Pp, Cp, Ip)])
            hk.set(u[:1].repeat(16, 1), r[:1].repeat(16, 1))
            ed = torch.tensor([x.mean().item() for x in completion_logprobs(model, Pp, Cp, Ip)])
            hk.clear()
        stats["loc_change"].append((ed - base).abs().mean().item())
        print(json.dumps({"done": s + len(ch), "rel_so_far": sum(stats["rel"]) / len(stats["rel"]),
                          "loc": stats["loc_change"][-1]}), flush=True)
    summ = {"layer": a.layer, "lam": a.lam, "n_wrong": len(wrong),
            "reliability": sum(stats["rel"]) / max(1, len(stats["rel"])),
            "mean_locality_abs_dlogp_per_token": sum(stats["loc_change"]) / max(1, len(stats["loc_change"])),
            "median_logratio_gt": sorted(stats["logratio_gt"])[len(stats["logratio_gt"]) // 2] if stats["logratio_gt"] else None}
    os.makedirs(a.out, exist_ok=True)
    json.dump({"summary": summ, "stats": stats}, open(f"{a.out}/rome_pilot.json", "w"), indent=1)
    print(json.dumps(summ))
    open(f"{a.out}/DONE", "w").close()
