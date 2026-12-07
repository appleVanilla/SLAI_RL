"""Collect image-free ("blind": text-only + gray-image) key covariances for every LLM linear-module input group of
theta_0, eigendecompose, and measure how much image-conditioned key energy lies outside the blind span.
Groups per layer l: attn_in.l (q/k/v input), o_in.l (o_proj input), mlp_in.l (gate/up input). Backend-agnostic,
per-sample passes (no padding)."""
import os, json, argparse, random
import torch
from common import load_json, seed_all, AFS
from backend import get_backend

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="llava", choices=["llava", "qwen"])
ap.add_argument("--model_path", default=None)
ap.add_argument("--no_suffix", action="store_true")
ap.add_argument("--dataset", default="vqa-rad")
ap.add_argument("--warmup", default=None, help="LoRA dir to merge into theta_0 (none = base model)")
ap.add_argument("--n_items", type=int, default=2000, help="train questions used for blind statistics")
ap.add_argument("--n_blind_samples", type=int, default=2)
ap.add_argument("--n_diag", type=int, default=200)
ap.add_argument("--taus", default="0.99,0.999,0.9999")
ap.add_argument("--save_tau", type=float, default=0.9999)
ap.add_argument("--gray", type=int, default=1)
ap.add_argument("--out", required=True)
a = ap.parse_args()
seed_all(0)

be = get_backend(a.backend, a.model_path, suffix=not a.no_suffix)
model = be.model
if a.warmup and a.warmup != "none":
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.warmup).merge_and_unload()
    be.model = model
model.eval()
layers = be.layers(model)
groups = {}
for l, lay in enumerate(layers):
    groups[f"attn_in.{l}"] = lay.self_attn.q_proj
    groups[f"o_in.{l}"] = lay.self_attn.o_proj
    groups[f"mlp_in.{l}"] = lay.mlp.gate_proj
dims = {g: m.in_features for g, m in groups.items()}
import common as _C
CDT = torch.float32 if _C.SMALL_GPU else torch.float64
C = {g: torch.zeros(dims[g], dims[g], device="cuda", dtype=CDT) for g in groups}
mode = {"collect": None}
diag = {}


def mk(g):
    def hook(mod, inp):
        if mode["collect"] is None:
            return
        x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
        if mode["collect"]:
            C[g] += (x.T @ x).to(CDT)
        else:
            diag[g] = x
    return hook


for g, m in groups.items():
    m.register_forward_pre_hook(mk(g))
d = f"{AFS}/data_proc/{a.dataset}"
img = f"{d}/images"
items = load_json(f"{d}/train.json")
random.shuffle(items)
items = items[:a.n_items]

n_tok = 0
with torch.no_grad():
    for s in range(0, len(items), 16):
        chunk = items[s:s + 16]
        passes = []
        for m_ in (["blind", "gray"] if a.gray else ["blind"]):
            its = [be.make(it, img, m_) for it in chunk]
            passes += [(i, be.answer_ids(it["answer"])) for i, it in zip(its, chunk)]
            if a.n_blind_samples:
                seqs, _ = be.generate(model, its, max_new_tokens=32, do_sample=True, temperature=1.0,
                                      num_return_sequences=a.n_blind_samples)
                passes += [(its[k // a.n_blind_samples], sq) for k, sq in enumerate(seqs)]
        mode["collect"] = True
        for it_, comp in passes:
            be.logprobs(model, [it_], [comp])
            n_tok += len(it_.ids) + len(comp)
        mode["collect"] = None
        if s % 320 == 0:
            print("progress", s, "tokens", n_tok, flush=True)
print("blind+gray tokens", n_tok, flush=True)

taus = [float(t) for t in a.taus.split(",")]
eig, stats = {}, {}
for g in groups:
    ev, U = torch.linalg.eigh(C[g].double())
    ev, U = ev.flip(0).clamp_min(0), U.flip(1)
    cum = torch.cumsum(ev, 0) / ev.sum()
    stats[g] = {"rank": {t: int((cum < t).sum().item()) + 1 for t in taus}}
    eig[g] = (ev, U)
    del C[g]

kinds_names = ["answer", "visual", "text"]
outside = {g: {k: {t: [0.0, 0.0] for t in taus} for k in kinds_names} for g in groups}
mode["collect"] = False
with torch.no_grad():
    for it in random.sample(items, min(a.n_diag, len(items))):
        i_ = be.make(it, img, "image")
        comp = be.answer_ids(it["answer"])
        be.logprobs(model, [i_], [comp])
        kinds = be.kinds(i_, comp).cuda()
        for g in groups:
            K = diag[g][-len(kinds):]
            ev, U = eig[g]
            tot = (K ** 2).sum(-1)
            for t in taus:
                Ut = U[:, :stats[g]["rank"][t]].float()
                pr = ((K @ Ut) ** 2).sum(-1)
                for ki, kn in enumerate(kinds_names):
                    msk = kinds == ki
                    outside[g][kn][t][0] += (tot[msk] - pr[msk]).sum().item()
                    outside[g][kn][t][1] += tot[msk].sum().item()
mode["collect"] = None
res = {g: {"rank": stats[g]["rank"],
           "outside_frac": {kn: {str(t): v[0] / max(v[1], 1e-12) for t, v in outside[g][kn].items()}
                            for kn in kinds_names}} for g in groups}
os.makedirs(a.out, exist_ok=True)
json.dump(res, open(f"{a.out}/blind_key_stats.json", "w"), indent=1)
torch.save({"tau": a.save_tau,
            "basis": {g: eig[g][1][:, :res[g]["rank"][a.save_tau]].half().cpu() for g in groups},
            "eigvals": {g: eig[g][0].float().cpu() for g in groups}}, f"{a.out}/blind_basis.pt")
L = len(layers)
for l in [L // 4, L // 2, 3 * L // 4]:
    for gn in ["attn_in", "mlp_in"]:
        g = f"{gn}.{l}"
        print(g, res[g]["rank"], {k: round(v["0.99"], 3) for k, v in res[g]["outside_frac"].items()})
open(f"{a.out}/DONE", "w").close()
