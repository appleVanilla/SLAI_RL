"""GRPO (Dr.GRPO-style on-policy single update, no KL) for Med-LVLM VQA, backend-agnostic (LLaVA-Med / Qwen2.5-VL).

Arms:
  --gate visual            PLoRA-style: LoRA active only at visual-token positions (exact blind invariance by construction)
  --proj B --tau t         P1 hard: LoRA A-matrices kept in the null space of the blind-key basis (AlphaEdit-style)
  --proj B --soft_lam l    P1 soft: blind-drift-budget preconditioner, effective A = A_hat (U diag(sqrt(l/(e+l))) U^T + I - UU^T)
  --edit_rescue 1          P2: all-fail groups are rescued with rollouts from a transient per-sample ROME edit
                           (rank-one, C^-1-whitened, at --edit_layer down_proj), importance-weighted.
"""
import os, json, math, argparse, random, time
import torch
from peft import LoraConfig, get_peft_model, PeftModel
import common as C
from common import vqa_reward, load_json, seed_all, AFS
from backend import get_backend, LORA_RE, unwrap
from eval_vqa import evaluate, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="llava", choices=["llava", "qwen"])
ap.add_argument("--model_path", default=None)
ap.add_argument("--no_suffix", action="store_true")
ap.add_argument("--dataset", default="vqa-rad")
ap.add_argument("--warmup", default=None)
ap.add_argument("--gate", default="none", choices=["none", "visual"])
ap.add_argument("--proj", default=None)
ap.add_argument("--tau", type=float, default=None)
ap.add_argument("--soft_lam", type=float, default=None)
ap.add_argument("--edit_rescue", type=int, default=0)
ap.add_argument("--edit_layer", type=int, default=None)
ap.add_argument("--edit_G", type=int, default=4)
ap.add_argument("--is_clip", type=float, default=2.0)
ap.add_argument("--steps", type=int, default=400)
ap.add_argument("--bq", type=int, default=16)
ap.add_argument("--G", type=int, default=8)
ap.add_argument("--temp", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--r", type=int, default=32)
ap.add_argument("--alpha", type=int, default=16)
ap.add_argument("--micro", type=int, default=8)
ap.add_argument("--max_new", type=int, default=24)
ap.add_argument("--eval_every", type=int, default=100)
ap.add_argument("--eval_limit", type=int, default=2000)
ap.add_argument("--seed", type=int, default=4)
ap.add_argument("--out", required=True)
a = ap.parse_args()
seed_all(a.seed)
if C.SMALL_GPU:
    a.micro = min(a.micro, 2)
    print("SMALL_GPU: micro 2 + grad ckpt", flush=True)
os.makedirs(a.out, exist_ok=True)

be = get_backend(a.backend, a.model_path, suffix=not a.no_suffix)
model = be.model
if a.warmup and a.warmup != "none":
    model = PeftModel.from_pretrained(model, a.warmup).merge_and_unload()
cfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                 target_modules=LORA_RE)
model = get_peft_model(model, cfg)
be.model = model
lora_A = {}
for n, p in model.named_parameters():
    if "lora_" in n:
        p.data = p.data.float(); p.requires_grad_(True)
        if "lora_A" in n:
            lora_A[n] = p
params = [p for p in model.parameters() if p.requires_grad]
if C.SMALL_GPU:
    from backend import enable_ckpt
    enable_ckpt(model)
if a.gate == "visual":
    be.install_gate(model)
    print("PLoRA visual-position gating enabled", flush=True)


def group_of(n):
    l = int(n.split(".layers.")[1].split(".")[0])
    if any(k in n for k in ["q_proj", "k_proj", "v_proj"]):
        return f"attn_in.{l}"
    return f"o_in.{l}" if "o_proj" in n else f"mlp_in.{l}"


proj = {}
if a.proj:
    pb = torch.load(a.proj)
    if a.soft_lam is not None:
        Pg = {}
        for n in lora_A:
            g = group_of(n)
            if g not in Pg:
                U = pb["basis"][g].float().cuda()
                ev = pb["eigvals"][g].float().cuda()
                e = ev[:U.shape[1]] / (ev.sum() / ev.numel())
                s = torch.sqrt(a.soft_lam / (e + a.soft_lam))
                Pg[g] = (U * s) @ U.T + torch.eye(U.shape[0], device="cuda") - U @ U.T
                if C.SMALL_GPU:
                    Pg[g] = Pg[g].to(torch.bfloat16)
            model.get_submodule(n[:-len(".weight")]).register_forward_pre_hook(
                lambda m, inp, P=Pg[g]: ((inp[0].to(P.dtype) @ P).to(inp[0].dtype),))
        print(f"soft blind-drift preconditioner lam={a.soft_lam} groups={len(Pg)}", flush=True)
    else:
        for n in lora_A:
            g = group_of(n)
            U = pb["basis"][g].float()
            if a.tau is not None:
                ev = pb["eigvals"][g]; cum = torch.cumsum(ev, 0) / ev.sum()
                U = U[:, :int((cum < a.tau).sum().item()) + 1]
            proj[n] = U.cuda()
        print("hard projector, mean rank", sum(u.shape[1] for u in proj.values()) / len(proj), flush=True)


def project_(use_grad=False):
    with torch.no_grad():
        for n, U in proj.items():
            t = lora_A[n].grad if use_grad else lora_A[n].data
            if t is not None:
                t -= (t @ U) @ U.T


project_()
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
d = f"{AFS}/data_proc/{a.dataset}"
img = f"{d}/images"
train = load_json(f"{d}/train.json")
test_all = load_json(f"{d}/test.json")
random.Random(0).shuffle(test_all)
test = test_all[:a.eval_limit] if a.eval_limit else test_all

# ------------------------------------------------------------------ P2: transient ROME edit machinery
if a.edit_rescue:
    layers = be.layers(model)
    L_e = a.edit_layer if a.edit_layer is not None else int(0.625 * len(layers))
    down = layers[L_e].mlp.down_proj
    base_down = down.base_layer if hasattr(down, "base_layer") else down
    d_ff = base_down.in_features
    Cov = torch.zeros(d_ff, d_ff, device="cuda")
    store = {}
    hk = base_down.register_forward_pre_hook(lambda m, inp: store.__setitem__("x", inp[0].detach()))
    with torch.no_grad(), model.disable_adapter():
        for it in random.sample(train, min(300, len(train))):
            be.logprobs(model, [be.make(it, img, "image")], [be.answer_ids(it["answer"])])
            x = store["x"].reshape(-1, d_ff).float()
            Cov += x.T @ x
    Cov /= Cov.diagonal().mean()
    Cov += 1e-2 * torch.eye(d_ff, device="cuda")
    Ainv = torch.linalg.inv(Cov)
    del Cov
    torch.cuda.empty_cache()
    edit = {"u": None, "r": None}

    def edit_hook(m, inp, out):
        if edit["u"] is None:
            return out
        coef = inp[0].float() @ edit["u"]  # [B,T]
        return out + (coef[..., None] * edit["r"]).to(out.dtype)
    base_down.register_forward_hook(edit_hook)
    print(f"edit rescue on layer {L_e}, d_ff={d_ff}", flush=True)

    def last_pos(item):
        if be.name == "llava" and item.pix is not None:
            return len(item.ids) - 1 + C.N_VIS - 1
        return len(item.ids) - 1

    def make_edit(item, gt):
        """rank-one ROME edit making `gt` likely for this single item; returns (u, r)."""
        edit["u"] = None
        with torch.no_grad():
            be.logprobs(model, [item], [gt])
        pos = last_pos(item)
        k = store["x"][0, pos].float()
        Wk = (base_down.weight.float() @ k)
        delta = torch.zeros_like(Wk, requires_grad=True)
        h = base_down.register_forward_hook(
            lambda m, inp, out: out.index_add(1, torch.tensor([pos], device=out.device),
                                              delta[None, None].to(out.dtype)))
        o = torch.optim.Adam([delta], lr=0.5)
        for _ in range(15):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lp = be.logprobs(model, [item], [gt])[0]
            loss = -lp.mean() + 0.5 * (delta.norm() / Wk.norm()) ** 2
            o.zero_grad(); loss.backward(); o.step()
            with torch.no_grad():
                delta.mul_(torch.clamp(4 * Wk.norm() / (delta.norm() + 1e-8), max=1.0))
        h.remove()
        Ak = Ainv @ k
        return Ak / (Ak @ k), delta.detach()


def run_eval(tag):
    model.eval()
    res = {}
    for mode in ["image", "blind", "gray"]:
        preds = evaluate(be, model, test, img, mode=mode, bs=8 if C.SMALL_GPU else 32)
        met, per = summarize(test, preds)
        res[mode] = met
        if mode == "image":
            json.dump(per, open(f"{a.out}/per_item_{tag}.json", "w"))
    with torch.no_grad():
        for name, pool in [("drift_seen", train[:128]), ("drift_unseen", test[:128])]:
            dif = []
            for s in range(0, len(pool), 16):
                ch = pool[s:s + 16]
                its = [be.make(it, img, "blind") for it in ch]
                cs = [be.answer_ids(it["answer"]) for it in ch]
                cur = be.logprobs(model, its, cs)
                with model.disable_adapter():
                    ref = be.logprobs(model, its, cs)
                dif += [(c - r).abs().mean().item() for c, r in zip(cur, ref)]
            res[name] = sum(dif) / len(dif)
    model.train()
    return res


t0 = time.time()
CK = f"{a.out}/ckpt"
start = 1
if os.path.exists(f"{CK}/state.json") and os.path.exists(f"{a.out}/log.json"):  # resume after spot preemption
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(f"{CK}/adapter_model.safetensors"))
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
    project_()
    start = json.load(open(f"{CK}/state.json"))["step"] + 1
    log = json.load(open(f"{a.out}/log.json"))["log"]
    log = [r for r in log if r["step"] < start]
    print(f"RESUMED from step {start - 1}", flush=True)
else:
    log = [{"step": 0, "eval": run_eval("step0")}]
    print(json.dumps(log[-1]), flush=True)
model.train()
order = []
for step in range(start, a.steps + 1):
    if len(order) < a.bq:
        order = list(range(len(train))); random.shuffle(order)
    batch = [train[order.pop()] for _ in range(a.bq)]
    its = [be.make(it, img, "image") for it in batch]
    model.eval()
    seqs, texts = be.generate(model, its, max_new_tokens=a.max_new, do_sample=True, temperature=a.temp, top_p=1.0,
                              num_return_sequences=a.G)
    model.train()
    R = torch.tensor([vqa_reward(t, batch[i // a.G]["answer"], batch[i // a.G]["answer_type"])
                      for i, t in enumerate(texts)]).view(a.bq, a.G)
    groups = [{"q": i, "samples": [(seqs[i * a.G + j], R[i, j].item(), 1.0) for j in range(a.G)]} for i in range(a.bq)]
    n_rescued = 0
    if a.edit_rescue:
        for gidx, grp in enumerate(groups):
            if max(r for _, r, _ in grp["samples"]) > 0.0:
                continue
            it, item = batch[grp["q"]], its[grp["q"]]
            gt = be.answer_ids(it["answer"])
            model.eval()
            u, r = make_edit(item, gt)  # edit relative to the current policy (base + RL LoRA)
            edit["u"], edit["r"] = u, r
            es, et = be.generate(model, [item], max_new_tokens=a.max_new, do_sample=True, temperature=a.temp,
                                 top_p=1.0, num_return_sequences=a.edit_G)
            with torch.no_grad():
                lp_e = [x.sum().item() for x in be.logprobs(model, [item] * len(es), es)]
            edit["u"] = None
            with torch.no_grad():
                lp_p = [x.sum().item() for x in be.logprobs(model, [item] * len(es), es)]
            model.train()
            for sq, txt, le, lpp in zip(es, et, lp_e, lp_p):
                w = min(math.exp(lpp - le), a.is_clip)
                grp["samples"].append((sq, vqa_reward(txt, it["answer"], it["answer_type"]), w))
            n_rescued += 1
    # advantages per group (over all its samples, incl. rescued)
    roll = []
    for grp in groups:
        rs = torch.tensor([r for _, r, _ in grp["samples"]])
        if rs.std() < 1e-6:
            continue
        adv = (rs - rs.mean()) / (rs.std() + 1e-4)
        roll += [(grp["q"], sq, adv[k].item() * w) for k, (sq, _, w) in enumerate(grp["samples"])]
    n_tok = sum(len(sq) for _, sq, _ in roll)
    if roll:
        for s in range(0, len(roll), a.micro):
            mb = roll[s:s + a.micro]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lps = be.logprobs(model, [its[q] for q, _, _ in mb], [sq for _, sq, _ in mb])
            loss = -sum(adv * lp.sum() for (_, _, adv), lp in zip(mb, lps)) / max(1, n_tok)
            loss.backward()
        project_(use_grad=True)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        project_()
    rec = {"step": step, "reward": R.mean().item(), "frac_informative": len({q for q, _, _ in roll}) / a.bq,
           "rescued": n_rescued, "len": sum(len(s) for s in seqs) / len(seqs), "secs": time.time() - t0}
    if step % a.eval_every == 0 or step == a.steps:
        rec["eval"] = run_eval(f"step{step}")
        model.save_pretrained(f"{a.out}/adapter_step{step}")
        import shutil  # AFS quota: keep only the latest adapter
        for old_dir in os.listdir(a.out):
            if old_dir.startswith("adapter_step") and old_dir != f"adapter_step{step}":
                shutil.rmtree(f"{a.out}/{old_dir}", ignore_errors=True)
    log.append(rec)
    print(json.dumps(rec), flush=True)
    json.dump({"args": vars(a), "log": log}, open(f"{a.out}/log.json", "w"))
    if step % 25 == 0:
        model.save_pretrained(CK)
        json.dump({"step": step}, open(f"{CK}/state.json", "w"))
open(f"{a.out}/DONE", "w").close()
