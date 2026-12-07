"""Evidence-response diagnostic (paper Tab. 1): relevance ratio rho of the decision state (and of the expert) on a test set.
rho = d(R_rel) / (d(R_rel) + d(R_ctl)), d = relative change of the decision-layer hidden state at the answer-predicting
position when the expert-relevant region (top-kappa UniMed-CLIP [CLS]-attention patches) or an equal-size disjoint random
control region is removed. Same computation as the ERA training loss, without gradients.
usage: python diag_rho.py --backend llava --dataset SLAKE [--adapter DIR] --out OUT.json [--limit 300] [--layer 28]
"""
import os, json, argparse, statistics as st
import torch
from common import load_json, seed_all, AFS


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="llava", choices=["llava", "huatuo"])
    ap.add_argument("--dataset", default="SLAKE")
    ap.add_argument("--split", default="test")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--layer", type=int, default=None, help="decision layer (default 28 llava / 24 huatuo)")
    ap.add_argument("--region_frac", type=float, default=0.15)
    a = ap.parse_args()
    seed_all(0)
    from backend import get_backend, Item
    from align import LlavaAligner, region_removed, control_removed, era_loss
    be = get_backend(a.backend)
    model = be.model
    W = None
    if a.adapter:
        from peft import PeftModel
        for ad in a.adapter.split(","):
            model = PeftModel.from_pretrained(model, ad).merge_and_unload()
            sw = os.path.join(ad, "steer_W.safetensors")
            if os.path.exists(sw):
                from safetensors.torch import load_file
                W = load_file(sw)
    model.eval()
    layer = a.layer or (24 if a.backend == "huatuo" else 28)
    al = LlavaAligner(model, layer=int(W["layer"]) if W is not None else 20, steer=W is not None, with_expert=True)
    if W is not None:
        al.W.data.copy_(W["W"].cuda())
    al.install_callback()
    al.enable_era(layer)
    d = f"{AFS}/data_proc/{a.dataset}"
    items = load_json(f"{d}/{a.split}.json")[:a.limit]
    g = torch.Generator().manual_seed(0)
    rows = []
    for it in items:
        ii = be.make(it, f"{d}/images", "image")
        comps = [be.answer_ids(it["answer"])]
        px = ii.pix[None]
        with torch.enable_grad():  # the decision-state hook only records when grad mode is on; no tensor requires grad
            ef, ea = al.expert_targets(px)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                be.logprobs(model, [ii], comps)
            h0 = al.hdec
            prel = region_removed(px.cuda(), ea, a.region_frac)
            pctl = control_removed(px.cuda(), ea, a.region_frac, generator=g)
            hs = []
            for pp in (prel, pctl):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    be.logprobs(model, [Item(ii.ids, pp[0].to(ii.pix.dtype).cpu())], comps)
                hs.append(al.hdec)
            with torch.no_grad():
                w_ = ea.float()[..., None]
                z0 = (w_ * ef.float()).sum(1)
                z_rel = (w_ * al.expert_targets(prel)[0].float()).sum(1)
                z_ctl = (w_ * al.expert_targets(pctl)[0].float()).sum(1)
        h0d, hr, hc = h0[0].detach().float(), hs[0][0].detach().float(), hs[1][0].detach().float()
        n0 = h0d.norm() + 1e-6
        ds_r, ds_c = float((h0d - hr).norm() / n0), float((h0d - hc).norm() / n0)
        m0 = z0[0].norm() + 1e-6
        dt_r, dt_c = float((z0[0] - z_rel[0]).norm() / m0), float((z0[0] - z_ctl[0]).norm() / m0)
        rows.append({"id": it["id"], "ds_rel": ds_r, "ds_ctl": ds_c, "rho_s": ds_r / (ds_r + ds_c + 1e-6),
                     "dt_rel": dt_r, "dt_ctl": dt_c, "rho_t": dt_r / (dt_r + dt_c + 1e-6)})
    keys = ["ds_rel", "ds_ctl", "rho_s", "dt_rel", "dt_ctl", "rho_t"]
    summ = {k: st.mean(r[k] for r in rows) for k in keys}
    summ.update({"n": len(rows), "adapter": a.adapter, "backend": a.backend, "dataset": a.dataset, "layer": layer,
                 "frac_rho_s_gt_0.5": sum(r["rho_s"] > 0.5 for r in rows) / len(rows)})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"summary": summ, "rows": rows}, open(a.out, "w"), indent=1)
    print("RHO", json.dumps(summ), flush=True)
