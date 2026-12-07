"""On-Policy Distillation (OPD) for Med-LVLM VQA (Qwen2.5-VL family; teacher and student share tokenizer/processor).

Student (e.g. Qwen2.5-VL-7B + merged LoRA-FT) samples its own answers; a stronger in-domain teacher
(e.g. Qwen2.5-VL-32B + merged LoRA-FT) scores the full next-token distribution at every student prefix;
loss = per-token reverse KL  KL(pi_s(.|y<t) || pi_T(.|y<t))  averaged over completion tokens
(dense, on-policy; unlike reward-based RL it does not vanish once the student has memorised the train split).
Optional:  --sft_coef  adds CE on the ground-truth answer;  --fkl  uses forward KL instead.
Teacher on cuda:1 when 2 GPUs are visible, else shares cuda:0.
"""
import os, json, argparse, random, time
import torch
from peft import LoraConfig, get_peft_model, PeftModel
import common as C
from common import load_json, seed_all, AFS
from backend import get_backend, LORA_RE, QwenBackend, enable_ckpt
from eval_vqa import evaluate, summarize

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="SLAKE")
ap.add_argument("--student_path", default=None)
ap.add_argument("--student_warmup", default=None, help="LoRA dir merged into the student before OPD")
ap.add_argument("--teacher_path", default="/mnt/afs/260010240/models/Qwen2.5-VL-32B-Instruct")
ap.add_argument("--teacher_adapter", default=None, help="single (full-data) teacher LoRA")
ap.add_argument("--xfit", default=None, help="cross-fit: 'adapterA,adapterB' trained on train_foldA/B; prompts of fold A "
                                             "are scored by teacher B and vice versa")
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--bq", type=int, default=16)
ap.add_argument("--G", type=int, default=4)
ap.add_argument("--temp", type=float, default=1.0)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--r", type=int, default=32)
ap.add_argument("--alpha", type=int, default=16)
ap.add_argument("--micro", type=int, default=8)
ap.add_argument("--max_new", type=int, default=24)
ap.add_argument("--sft_coef", type=float, default=0.0)
ap.add_argument("--fkl", action="store_true")
ap.add_argument("--aug_pairs", type=float, default=0.0,
                help="fraction of prompts replaced by unlabeled re-paired (image_i, question_j) prompts (same answer type)")
ap.add_argument("--t_temp", type=float, default=1.0, help="teacher softmax temperature (>1 softens targets)")
ap.add_argument("--eval_every", type=int, default=100)
ap.add_argument("--eval_limit", type=int, default=2000)
ap.add_argument("--seed", type=int, default=4)
ap.add_argument("--out", required=True)
a = ap.parse_args()
seed_all(a.seed)
os.makedirs(a.out, exist_ok=True)
tdev = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"

# ---------------- student
be = get_backend("qwen", a.student_path, suffix=True, device="cuda:0")
model = be.model
if a.student_warmup:
    model = PeftModel.from_pretrained(model, a.student_warmup).merge_and_unload()
model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.0, bias="none",
                                         task_type="CAUSAL_LM", target_modules=LORA_RE))
be.model = model
for n, p in model.named_parameters():
    if "lora_" in n:
        p.data = p.data.float(); p.requires_grad_(True)
params = [p for p in model.parameters() if p.requires_grad]
if C.SMALL_GPU:
    enable_ckpt(model); a.micro = min(a.micro, 2)

# ---------------- teacher (frozen)
tb = QwenBackend(a.teacher_path, suffix=True, device=tdev)
teacher = tb.model
fold_of = {}
if a.xfit:
    adA, adB = a.xfit.split(",")
    teacher = PeftModel.from_pretrained(teacher, adA, adapter_name="A")
    teacher.load_adapter(adB, adapter_name="B")
    dd = f"{AFS}/data_proc/{a.dataset}"
    for F in ["A", "B"]:
        for it in load_json(f"{dd}/train_fold{F}.json"):
            fold_of[it["id"]] = F
    print(f"cross-fit teachers: A={adA} B={adB}; {len(fold_of)} train items assigned", flush=True)
elif a.teacher_adapter:
    teacher = PeftModel.from_pretrained(teacher, a.teacher_adapter).merge_and_unload()
teacher.eval(); teacher.requires_grad_(False)
tb.model = teacher


def teacher_dists(items, comps, ids):
    """teacher log-dists on cuda:0; in cross-fit mode each row uses the teacher of the OTHER fold."""
    if not a.xfit:
        return [x.to("cuda:0") for x in tb.dists(teacher, items, comps)]
    out = [None] * len(items)
    for F, other in [("A", "B"), ("B", "A")]:
        idx = [k for k, i in enumerate(ids) if fold_of.get(i.split("|")[1] if i.startswith("aug|") else i) == F]
        if not idx:
            continue
        teacher.set_adapter(other)
        for k, x in zip(idx, tb.dists(teacher, [items[k] for k in idx], [comps[k] for k in idx])):
            out[k] = x.to("cuda:0")
    return out
print(f"student cuda:0, teacher {tdev}", flush=True)

opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
d = f"{AFS}/data_proc/{a.dataset}"
img = f"{d}/images"
train = load_json(f"{d}/train.json")
by_type = {}
for it in train:
    by_type.setdefault(it["answer_type"], []).append(it)
test_all = load_json(f"{d}/test.json")
random.Random(0).shuffle(test_all)
test = test_all[:a.eval_limit] if a.eval_limit else test_all


def run_eval(tag):
    model.eval()
    res = {}
    for mode in ["image", "blind", "gray"]:
        preds = evaluate(be, model, test, img, mode=mode, bs=8 if C.SMALL_GPU else 32)
        met, per = summarize(test, preds)
        res[mode] = met
        if mode == "image":
            json.dump(per, open(f"{a.out}/per_item_{tag}.json", "w"))
    model.train()
    return res


CK = f"{a.out}/ckpt"
start, t0 = 1, time.time()
if os.path.exists(f"{CK}/state.json") and os.path.exists(f"{a.out}/log.json"):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(f"{CK}/adapter_model.safetensors"))
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
    start = json.load(open(f"{CK}/state.json"))["step"] + 1
    log = [r for r in json.load(open(f"{a.out}/log.json"))["log"] if r["step"] < start]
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
    if a.aug_pairs > 0:  # unlabeled re-paired prompts: image of item i + question of a random item j of the same answer type
        for k in range(len(batch)):
            if random.random() < a.aug_pairs:
                it = batch[k]
                cand = by_type[it["answer_type"]]
                q = cand[random.randrange(len(cand))]
                batch[k] = {"id": f"aug|{it['id']}|{q['id']}", "img_src": it["id"], "image": it["image"],
                            "question": q["question"], "answer": "", "answer_type": q["answer_type"], "aug": True}
    its = [be.make(it, img, "image") for it in batch]
    model.eval()
    seqs, _ = be.generate(model, its, max_new_tokens=a.max_new, do_sample=True, temperature=a.temp, top_p=1.0,
                          num_return_sequences=a.G)
    model.train()
    rows = [(its[k // a.G], seqs[k], batch[k // a.G]["id"]) for k in range(len(seqs))]
    if a.sft_coef > 0:
        gts = [(i, be.answer_ids(it["answer"])) for i, it in zip(its, batch) if not it.get("aug")]
    n_tok = sum(len(c) for _, c, _ in rows)
    kl_sum, ent_t = 0.0, 0.0
    for s in range(0, len(rows), a.micro):
        mb = rows[s:s + a.micro]
        with torch.no_grad():
            lt = teacher_dists([i for i, _, _ in mb], [c for _, c, _ in mb], [q for _, _, q in mb])
            if a.t_temp != 1.0:
                lt = [torch.log_softmax(x / a.t_temp, -1) for x in lt]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ls = be.dists(model, [i for i, _, _ in mb], [c for _, c, _ in mb])
        loss = 0.0
        for lsi, lti in zip(ls, lt):
            if a.fkl:  # forward KL(pi_T || pi_s)
                kl = (lti.exp() * (lti - lsi)).sum(-1)
            else:      # reverse KL(pi_s || pi_T)
                kl = (lsi.exp() * (lsi - lti)).sum(-1)
            loss = loss + kl.sum()
            kl_sum += kl.sum().item()
            ent_t += -(lti.exp() * lti).sum(-1).sum().item()
        (loss / max(1, n_tok)).backward()
    if a.sft_coef > 0:
        for s in range(0, len(gts), a.micro):
            mb = gts[s:s + a.micro]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lps = be.logprobs(model, [i for i, _ in mb], [c for _, c in mb])
            (-a.sft_coef * sum(lp.mean() for lp in lps) / len(gts)).backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); opt.zero_grad(set_to_none=True)
    rec = {"step": step, "kl": kl_sum / max(1, n_tok), "teacher_ent": ent_t / max(1, n_tok),
           "len": n_tok / len(rows), "secs": time.time() - t0}
    if step % a.eval_every == 0 or step == a.steps:
        rec["eval"] = run_eval(f"step{step}")
        model.save_pretrained(f"{a.out}/adapter_step{step}")
        import shutil
        for od in os.listdir(a.out):
            if od.startswith("adapter_step") and od != f"adapter_step{step}":
                shutil.rmtree(f"{a.out}/{od}", ignore_errors=True)
    log.append(rec)
    print(json.dumps(rec), flush=True)
    json.dump({"args": vars(a), "log": log}, open(f"{a.out}/log.json", "w"))
    if step % 25 == 0:
        model.save_pretrained(CK)
        json.dump({"step": step}, open(f"{CK}/state.json", "w"))
open(f"{a.out}/DONE", "w").close()
