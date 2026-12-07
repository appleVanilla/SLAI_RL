"""LoRA SFT (MedAlign LoRA-FT protocol: r=32, alpha=16, lr=2e-4, eff. batch 32, cosine, warmup 3%) for either backend.
Used as LoRA-FT baseline and as (optional) RL warm-up."""
import os, json, math, argparse, random, time
import torch
from peft import LoraConfig, get_peft_model
from common import load_json, seed_all, AFS
from backend import get_backend, LORA_RE_ALL, LORA_RE, install_soft_precond

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="llava", choices=["llava", "qwen", "huatuo"])
ap.add_argument("--model_path", default=None)
ap.add_argument("--no_suffix", action="store_true")
ap.add_argument("--dataset", default="vqa-rad")
ap.add_argument("--train_file", default=None)
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--r", type=int, default=32)
ap.add_argument("--alpha", type=int, default=16)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--seed", type=int, default=4)
ap.add_argument("--proj", default=None, help="blind_basis.pt for soft blind-drift preconditioning during SFT")
ap.add_argument("--soft_lam", type=float, default=None)
ap.add_argument("--no_down", action="store_true", help="exclude down_proj from LoRA (needed with --proj)")
ap.add_argument("--ckpt", action="store_true", help="force gradient checkpointing (large models, e.g. 32B teacher)")
ap.add_argument("--dec_coef", type=float, default=0.0, help="decision-alignment (counterfactual evidence-dependence) loss weight")
ap.add_argument("--dec_margin", type=float, default=1.0, help="required log-lik margin: mean log p(y*|image) - mean log p(y*|evidence removed)")
ap.add_argument("--dec_cf", default="gray", choices=["gray", "region"], help="counterfactual input with the evidence removed")
ap.add_argument("--region_frac", type=float, default=0.15, help="fraction of expert-salient patches removed for dec_cf=region")
ap.add_argument("--medalign", action="store_true", help="MedAlign losses (L_vis + L_att + steering W) with UniMed-CLIP expert")
ap.add_argument("--align_layer", type=int, default=20)
ap.add_argument("--al_alpha", type=float, default=1.0)
ap.add_argument("--al_beta", type=float, default=0.03)
ap.add_argument("--steer_lr", type=float, default=2e-4, help="MedAlign trains W with the default LR (2e-4)")
ap.add_argument("--era_coef", type=float, default=0.0, help="Evidence-Response Alignment weight (internal decision-state response)")
ap.add_argument("--era_layer", type=int, default=28)
ap.add_argument("--era_ctrl", default="none", choices=["none", "shuffle", "random", "const"],
                help="ERA controls: shuffle = expert map of another image; random = random relevant region (no expert); "
                     "const = constant target rho_T")
ap.add_argument("--era_const", type=float, default=0.86, help="target rho_T for --era_ctrl const")
ap.add_argument("--era_multi", action="store_true",
                help="multi-position ERA for long outputs (reports): decision states at the positions predicting the "
                     "first token of every target sentence (max 8), instead of the first answer token only")
ap.add_argument("--era_mix", type=float, default=0.0,
                help="probability of using the mirror control region per micro-batch (else random control); "
                     "0 = random only, 1 = equivalent to --era_mirror")
ap.add_argument("--era_mirror", action="store_true",
                help="spatially matched control: R_ctl = horizontal mirror of R_rel (instead of a random disjoint region)")
ap.add_argument("--era_route_scale", type=float, default=0.0,
                help="with --era_route: scale of ERA gradients below layer l (0 = cut, e.g. 0.3 = soft routing)")
ap.add_argument("--era_route", action="store_true",
                help="stage-specific gradient routing: ERA runs its own clean/rel/ctl passes with the hidden state "
                     "detached at the alignment layer l, so it only updates layers >= l (decision stage)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
seed_all(a.seed)
import common as C
if C.SMALL_GPU:  # keep effective batch (bs*accum) identical
    a.accum = a.accum * a.bs // 2; a.bs = 2
    print("SMALL_GPU: bs 2, accum", a.accum, "+ grad ckpt", flush=True)

be = get_backend(a.backend, a.model_path, suffix=not a.no_suffix)
cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                 target_modules=LORA_RE if (a.no_down or a.proj) else LORA_RE_ALL)
model = get_peft_model(be.model, cfg)
for n, p in model.named_parameters():
    if "lora_" in n:
        p.data = p.data.float(); p.requires_grad_(True)
model.print_trainable_parameters()
if C.SMALL_GPU or a.ckpt:
    # the routing hook toggles per pass; non-reentrant recomputation during backward would replay it inconsistently
    assert not a.era_route, "--era_route is not checkpoint-safe: run it on a >=40GB GPU (H100 / MIG 3g.40gb)"
    from backend import enable_ckpt
    enable_ckpt(model)
params = [p for p in model.parameters() if p.requires_grad]
aligner = None
if a.medalign or a.era_coef > 0 or (a.dec_coef > 0 and a.dec_cf == "region"):
    assert a.backend in ("llava", "huatuo"), "alignment module implemented for LLaVA-architecture models"
    from align import LlavaAligner, region_removed
    from backend import unwrap
    aligner = LlavaAligner(unwrap(model), layer=a.align_layer, steer=a.medalign)
    aligner.install_callback()
    if a.era_coef > 0:
        aligner.enable_era(a.era_layer)
        aligner.route_scale = a.era_route_scale
    print(f"aligner: layer {a.align_layer}, steer={a.medalign}, alpha={a.al_alpha}, beta={a.al_beta}", flush=True)
if a.proj and a.soft_lam is not None:
    install_soft_precond(model, a.proj, a.soft_lam)

d = f"{AFS}/data_proc/{a.dataset}"
items = load_json(a.train_file or f"{d}/train.json")
total = max(1, int(math.ceil(len(items) / (a.bs * a.accum)) * a.epochs))
groups = [{"params": params, "lr": a.lr}]
if aligner is not None and aligner.W is not None:
    groups.append({"params": [aligner.W], "lr": a.steer_lr})
opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.0)
warm = max(1, int(0.03 * total))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
model.train()
step, t0, log, order = 0, time.time(), [], []
CK = f"{a.out}/ckpt"
if os.path.exists(f"{CK}/state.pt"):  # resume (spot preemption / CCI 4h stop)
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(f"{CK}/adapter_model.safetensors"))
    for n_, p_ in model.named_parameters():
        if "lora_" in n_:
            p_.data = p_.data.float()
    st = torch.load(f"{CK}/state.pt", weights_only=True)
    step = int(st["step"])
    opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
    if aligner is not None and aligner.W is not None and "W" in st:
        aligner.W.data.copy_(st["W"].cuda())
    print(f"RESUMED sft from step {step}", flush=True)
dec_stats = []
al_stats = []
era_stats = []
while step < total:
    for _ in range(a.accum):
        if not order:
            order = list(range(len(items))); random.shuffle(order)
        batch = [items[order.pop()] for _ in range(min(a.bs, len(order)))]
        its = [be.make(it, f"{d}/images", "image") for it in batch]
        comps = [be.answer_ids(it["answer"]) for it in batch]
        if aligner is not None:  # multi-position ERA: sentence-initial completion offsets (set before the main pass)
            aligner.sent_starts = None
            if a.era_coef > 0 and a.era_multi:
                ss = []
                for cp in comps:
                    toks = [be.tok.decode([t]) for t in cp.tolist()]
                    st_ = [0] + [j for j in range(1, len(toks) - 1) if toks[j - 1].strip().endswith(".")]
                    ss.append(st_[:8])
                aligner.sent_starts = ss
        if aligner is not None:
            ef, ea = aligner.expert_targets(torch.stack([i.pix for i in its]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lps = be.logprobs(model, its, comps)
        loss = -torch.cat(lps).mean()
        if aligner is not None and a.medalign:  # computed right after the main pass (the cf pass overwrites captures)
            lv, la = aligner.losses(ef, ea)
            loss = loss + a.al_alpha * lv + a.al_beta * la
            al_stats.append((float(lv), float(la)))
        if a.era_coef > 0:  # Evidence-Response Alignment (internal decision state vs expert response)
            from align import region_removed as _rr, control_removed as _cr, era_loss
            from backend import Item
            h0 = aligner.hdec
            px = torch.stack([i.pix for i in its])
            ea_r = ea  # relevance map defining R_rel / R_ctl and the expert pooling weights
            if a.era_ctrl == "shuffle":  # control: relevance map of a DIFFERENT image (previous micro-batch)
                prev = getattr(aligner, "_prev_ea", None)
                aligner._prev_ea = ea.detach().clone()
                ea_r = prev if (prev is not None and prev.shape == ea.shape) else None
            elif a.era_ctrl == "random":  # control: random relevant region, no expert relevance
                ea_r = torch.rand_like(ea.float())
                ea_r = ea_r / ea_r.sum(-1, keepdim=True)
        if a.era_coef > 0 and ea_r is not None:
            prel = _rr(px, ea_r, a.region_frac)
            if not hasattr(aligner, "_mix_rng"):  # own RNG so the data order matches the other arms with the same seed
                aligner._mix_rng = random.Random(a.seed + 9973)
            use_mirror = a.era_mirror or (a.era_mix > 0 and aligner._mix_rng.random() < a.era_mix)
            if use_mirror:
                from align import mirror_removed
                pctl = mirror_removed(px, ea_r, a.region_frac)
            else:
                pctl = _cr(px, ea_r, a.region_frac)
            with torch.no_grad():  # expert evidence = [CLS]-attention-weighted patch representation (weights from the clean image)
                w_ = ea_r.float()[..., None]
                z0 = (w_ * ef.float()).sum(1)
                z_rel = (w_ * aligner.expert_targets(prel)[0].float()).sum(1)
                z_ctl = (w_ * aligner.expert_targets(pctl)[0].float()).sum(1)
            hs = []
            if a.era_route:  # own clean pass, gradients cut below layer l
                aligner.detach_in = True
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    be.logprobs(model, its, comps)
                h0 = aligner.hdec
            for pp in (prel, pctl):
                cfi = [Item(i.ids, pp[k].to(i.pix.dtype).cpu()) for k, i in enumerate(its)]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    be.logprobs(model, cfi, comps)
                hs.append(aligner.hdec)
            aligner.detach_in = False
            aligner.sent_starts = None
            le, rho_s, rho_t = era_loss(h0, hs[0], hs[1], list(z0), list(z_rel), list(z_ctl),
                                        rho_t_const=(a.era_const if a.era_ctrl == "const" else None))
            if le is not None:
                loss = loss + a.era_coef * le
                era_stats.append((float(le), rho_s, rho_t))
        if a.dec_coef > 0:  # decision alignment: the answer must depend on the visual evidence
            if a.dec_cf == "region":
                from backend import Item
                cfp = region_removed(torch.stack([i.pix for i in its]), ea)
                cf = [Item(i.ids, cfp[k].to(i.pix.dtype).cpu()) for k, i in enumerate(its)]
            else:
                cf = [be.make(it, f"{d}/images", a.dec_cf) for it in batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lcf = be.logprobs(model, cf, comps)
            gap = torch.stack([x.mean() - y.mean() for x, y in zip(lps, lcf)])
            ldec = torch.relu(a.dec_margin - gap).mean()
            loss = loss + a.dec_coef * ldec
            dec_stats.append((ldec.item(), gap.mean().item()))
        loss = loss / a.accum
        loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    step += 1
    if step % 100 == 0 and step < total:
        os.makedirs(CK, exist_ok=True)
        model.save_pretrained(CK)
        st = {"step": torch.tensor(step), "opt": opt.state_dict(), "sched": sched.state_dict()}
        if aligner is not None and aligner.W is not None:
            st["W"] = aligner.W.detach().cpu()
        torch.save(st, f"{CK}/state.pt.tmp"); os.replace(f"{CK}/state.pt.tmp", f"{CK}/state.pt")
    if step % 10 == 0 or step == total:
        rec = {"step": step, "of": total, "loss": loss.item() * a.accum, "secs": time.time() - t0}
        if al_stats:
            rec["l_vis"] = sum(x for x, _ in al_stats[-40:]) / len(al_stats[-40:])
            rec["l_att"] = sum(y for _, y in al_stats[-40:]) / len(al_stats[-40:])
        if era_stats:
            rec["era"] = sum(x[0] for x in era_stats[-40:]) / len(era_stats[-40:])
            rec["rho_s"] = sum(x[1] for x in era_stats[-40:]) / len(era_stats[-40:])
            rec["rho_t"] = sum(x[2] for x in era_stats[-40:]) / len(era_stats[-40:])
        if dec_stats:
            rec["dec_loss"] = sum(x for x, _ in dec_stats[-40:]) / len(dec_stats[-40:])
            rec["dec_gap"] = sum(y for _, y in dec_stats[-40:]) / len(dec_stats[-40:])
        log.append(rec)
        print(json.dumps(log[-1]), flush=True)
os.makedirs(a.out, exist_ok=True)
model.save_pretrained(a.out)
if aligner is not None and aligner.W is not None:
    from safetensors.torch import save_file
    save_file({"W": aligner.W.detach().float().cpu(), "layer": torch.tensor(a.align_layer)}, f"{a.out}/steer_W.safetensors")
json.dump({"args": vars(a), "log": log}, open(f"{a.out}/train_log.json", "w"))
open(f"{a.out}/DONE", "w").close()
print("saved", a.out)
