"""Shared utilities for Med-LVLM pilots (LLaVA-Med-1.5): model loading, prompts, batched log-probs, VQA scoring."""
import os, sys, json, re, random
import torch
import torch.nn.functional as F

AFS = "/mnt/afs/260010240/medhallu"
LLAVA_SRC = os.environ.get("LLAVA_SRC", f"{AFS}/src/llava-med")
sys.path.insert(0, LLAVA_SRC)
sys.path.insert(0, os.path.join(LLAVA_SRC, "llava", "eval"))

IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, IGNORE_INDEX = -200, "<image>", -100
try:  # LLaVA-Med stack (transformers 4.37 venv); absent/incompatible in the Qwen venv
    from transformers import AutoTokenizer, AutoConfig  # noqa: E402
    from llava.model import LlavaMistralForCausalLM  # noqa: E402
    from llava.mm_utils import tokenizer_image_token, process_images  # noqa: E402
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, IGNORE_INDEX  # noqa: E402
    from llava.conversation import conv_templates  # noqa: E402
    try:  # HuatuoGPT-Vision (Qwen2 LLM) class installed next to llava_mistral.py
        from llava.model.language_model.llava_qwen2 import LlavaQwen2ForCausalLM  # noqa: E402
    except Exception:  # noqa: BLE001
        LlavaQwen2ForCausalLM = None
    HAS_LLAVA = True
except Exception as _e:  # noqa: BLE001
    HAS_LLAVA = False
    _LLAVA_ERR = repr(_e)
from eval_metrics.evaluate_metrics import calculate_f1score, calculate_exactmatch  # noqa: E402
from eval_metrics.glossary import normalize_word  # noqa: E402

DEFAULT_MODEL = f"{AFS}/models/llava-med-v1.5-mistral-7b"
SMALL_GPU = os.environ.get("MEDHALLU_SMALL_GPU", "0") == "1" or (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 40e9)  # e.g. RTX 5090 32GB; explicit override for MIG evaluation
DEFAULT_VT = f"{AFS}/models/clip336"
HUATUO_MODEL = f"{AFS}/models/HuatuoGPT-Vision-7B"
FAMILY = {"name": "llava_mistral"}  # set by load_model: llava_mistral (LLaVA-Med-1.5) | llava_qwen2 (HuatuoGPT-Vision)
LLM_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def seed_all(s):
    random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load_model(model_path=DEFAULT_MODEL, vision_tower=DEFAULT_VT, dtype=torch.bfloat16, device="cuda"):
    cfg = AutoConfig.from_pretrained(model_path)
    cfg.mm_vision_tower = vision_tower
    FAMILY["name"] = cfg.model_type
    cls = LlavaQwen2ForCausalLM if cfg.model_type == "llava_qwen2" else LlavaMistralForCausalLM
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=(cfg.model_type == "llava_qwen2"))
    if cfg.model_type == "llava_qwen2" and tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = cls.from_pretrained(model_path, config=cfg, torch_dtype=dtype, attn_implementation="sdpa",
                                low_cpu_mem_usage=True).to(device)
    vt = model.get_vision_tower()
    if not vt.is_loaded:
        vt.load_model()
    # use the vision-tower weights stored in the LLaVA-Med checkpoint (identical arch to CLIP-L/14-336)
    idx_f = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.exists(idx_f):
        from safetensors.torch import load_file
        wm = json.load(open(idx_f))["weight_map"]
        pref = "model.vision_tower.vision_tower."
        shards = sorted({f for k, f in wm.items() if k.startswith(pref)})
        sd = {}
        for sh in shards:
            sd.update({k[len(pref):]: v for k, v in load_file(os.path.join(model_path, sh)).items() if k.startswith(pref)})
        if sd:
            missing, unexpected = vt.vision_tower.load_state_dict(sd, strict=False)
            print(f"[load_model] vision tower from checkpoint: {len(sd)} tensors, missing={len(missing)}")
    vt.to(device=device, dtype=dtype)
    model.config.use_cache = True
    model.requires_grad_(False)
    return tok, model, vt.image_processor


def build_prompt(question, with_image=True):
    q = question.replace(DEFAULT_IMAGE_TOKEN, "").strip()
    if FAMILY["name"] == "llava_qwen2":  # HuatuoGPT-Vision chat format (cli.py preprocess_huatuo)
        return "<|user|>\n" + ((DEFAULT_IMAGE_TOKEN + "\n") if with_image else "") + q + "\n<|assistant|>\n"
    conv = conv_templates["vicuna_v1"].copy()
    conv.append_message(conv.roles[0], (DEFAULT_IMAGE_TOKEN + "\n" + q) if with_image else q)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt()  # ends with "ASSISTANT:"


def prompt_ids(tok, question, with_image=True):
    p = build_prompt(question, with_image)
    if with_image:
        return tokenizer_image_token(p, tok, IMAGE_TOKEN_INDEX, return_tensors="pt")
    return tok(p, return_tensors="pt").input_ids[0]


def answer_ids(tok, answer):
    return torch.tensor(tok(answer.strip(), add_special_tokens=False).input_ids + [tok.eos_token_id])


_img_cache = {}


def load_image_tensor(path, image_processor, model_cfg, cache=True):
    from PIL import Image
    if cache and path in _img_cache:
        return _img_cache[path]
    img = Image.open(path).convert("RGB")
    t = process_images([img], image_processor, model_cfg)[0]
    if cache and len(_img_cache) < 8000:
        _img_cache[path] = t
    return t


# ---- batch callbacks (used by the alignment module to locate visual tokens): fn(prompts, completions_or_None, left_pad)
CB = {"fn": None}

# ---- PLoRA-style visual-position gating (baseline): LoRA output kept only at visual-token positions.
GATE = {"enabled": False, "mask": None}
N_VIS = 576


def _visual_mask(prompts, left_pad, device):
    """[B, Lexp] float mask of visual-token positions in the expanded (image-spliced) sequence."""
    n_exp = [len(p) - 1 + N_VIS for p in prompts]
    Lm = max(n_exp)
    m = torch.zeros(len(prompts), Lm, device=device)
    for i, p in enumerate(prompts):
        ip_ = (p == IMAGE_TOKEN_INDEX).nonzero()[0].item()
        off = (Lm - n_exp[i]) if left_pad else 0
        m[i, off + ip_: off + ip_ + N_VIS] = 1.0
    return m


def install_gate(peft_model):
    """Register hooks on every lora_B so that its output is multiplied by GATE['mask'] (zero on decode steps)."""
    hs = []
    for n, mod in peft_model.named_modules():
        if n.endswith("lora_B.default"):
            def hook(m, inp, out):
                if not GATE["enabled"]:
                    return out
                g = GATE["mask"]
                if g is None or out.shape[1] != g.shape[1]:
                    return out * 0.0  # text-only pass or KV-cached decode step: no adaptation
                if g.shape[0] != out.shape[0]:
                    g = g.repeat_interleave(out.shape[0] // g.shape[0], 0)
                return out * g[..., None].to(out.dtype)
            hs.append(mod.register_forward_hook(hook))
    GATE["enabled"] = True
    return hs


def completion_logprobs(model, prompts, completions, images, device="cuda", return_hidden_keys=False):
    """Per-token log-probs of completions given prompts (+ optional images).
    prompts/completions: lists of 1D LongTensors. images: tensor [B,3,H,W] or None.
    Returns list of 1D tensors (log p of each completion token), with grad if enabled."""
    B = len(prompts)
    if CB["fn"] is not None:
        CB["fn"](prompts, completions, False)
    seqs = [torch.cat([p, c]) for p, c in zip(prompts, completions)]
    L = max(len(s) for s in seqs)
    input_ids = torch.full((B, L), 0, dtype=torch.long)
    labels = torch.full((B, L), IGNORE_INDEX, dtype=torch.long)
    attn = torch.zeros((B, L), dtype=torch.long)
    for i, (p, c) in enumerate(zip(prompts, completions)):
        n = len(p) + len(c)
        input_ids[i, :n] = seqs[i]
        labels[i, len(p):n] = c
        attn[i, :n] = 1
    input_ids, labels, attn = input_ids.to(device), labels.to(device), attn.to(device)
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if images is not None:
        images = images.to(device=device, dtype=next(base.get_model().mm_projector.parameters()).dtype)
        _, pos, attn2, _, embeds, new_labels, _ = base.prepare_inputs_labels_for_multimodal(
            input_ids, None, attn, None, labels, images)
        if GATE["enabled"]:
            g = _visual_mask(prompts, False, device)
            GATE["mask"] = torch.nn.functional.pad(g, (0, embeds.shape[1] - g.shape[1]))
        out = base.get_model()(inputs_embeds=embeds, attention_mask=attn2, position_ids=pos, use_cache=False)
        # keep GATE['mask'] alive until the next call: gradient checkpointing recomputes this forward in backward
    else:
        new_labels = labels
        GATE["mask"] = None
        out = base.get_model()(input_ids=input_ids, attention_mask=attn, use_cache=False)
    h = out[0]  # [B, T, d]
    res = []
    for i in range(B):
        lab = new_labels[i]
        idx = (lab[1:] != IGNORE_INDEX).nonzero(as_tuple=True)[0]  # positions t predicting token t+1
        logits = base.lm_head(h[i, idx]).float()
        tgt = lab[idx + 1]
        res.append(torch.log_softmax(logits, -1).gather(-1, tgt[:, None]).squeeze(-1))
    return res


@torch.no_grad()
def generate_batch(model, tok, prompts, images, device="cuda", max_new_tokens=64, **gen_kwargs):
    """Batched generation with left padding. prompts: list of 1D LongTensors; images: [B,3,H,W] or None.
    Returns list (len B*num_return_sequences) of generated token-id tensors (eos stripped) and texts."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    base.config.tokenizer_padding_side = "left"
    B = len(prompts)
    L = max(len(p) for p in prompts)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.full((B, L), pad, dtype=torch.long)
    attn = torch.zeros((B, L), dtype=torch.long)
    for i, p in enumerate(prompts):
        ids[i, L - len(p):] = p
        attn[i, L - len(p):] = 1
    kw = dict(max_new_tokens=max_new_tokens, use_cache=True, pad_token_id=pad, eos_token_id=tok.eos_token_id)
    kw.update(gen_kwargs)
    if images is not None:
        images = images.to(device=device, dtype=next(base.get_model().mm_projector.parameters()).dtype)
    GATE["mask"] = _visual_mask(prompts, True, device) if (GATE["enabled"] and images is not None) else None
    if CB["fn"] is not None:
        CB["fn"](prompts, None, True)
    out = base.generate(inputs=ids.to(device), attention_mask=attn.to(device), images=images, **kw)
    if CB["fn"] is not None:
        CB["fn"](None, None, True)
    GATE["mask"] = None
    seqs, texts = [], []
    bos = getattr(base.generation_config, "bos_token_id", None)
    for row in out:
        row = row.tolist()
        # HF generate from inputs_embeds prepends bos; for Qwen2 (HuatuoGPT) bos == eos, which would truncate everything
        if FAMILY["name"] == "llava_qwen2" and bos is not None and row and row[0] == bos:
            row = row[1:]
        ended = tok.eos_token_id in row
        if ended:
            row = row[:row.index(tok.eos_token_id)]
        seqs.append(torch.tensor(row + ([tok.eos_token_id] if ended else []), dtype=torch.long))
        texts.append(tok.decode(row, skip_special_tokens=True).strip())
    base.config.tokenizer_padding_side = "right"
    return seqs, texts


def vqa_score(pred, gt, answer_type):
    """MedAlign / LLaVA-Med scoring. Returns dict with 'closed_hit' or open 'recall','f1','em'."""
    g = normalize_word(gt.lower())
    p = normalize_word(pred.lower())
    if answer_type == "OPEN":
        f1, prec, rec = calculate_f1score(p, g)
        return {"recall": rec, "f1": f1, "em": calculate_exactmatch(p, g)}
    if g in ("yes", "no"):  # LLaVA-Med closed rule (unchanged for yes/no answers)
        hit = int(("yes" in p or "no" in p) and g in p)
    else:  # multiple-choice closed answers (e.g. OmniMedVQA options): the chosen option text appears in the prediction
        hit = int(len(g) > 0 and g in p)
    return {"closed_hit": hit}


def vqa_reward(pred, gt, answer_type):
    """RL reward: closed -> exact yes/no match on first word; open -> token F1 + 0.5*EM (anti-verbosity)."""
    if answer_type == "OPEN":
        s = vqa_score(pred, gt, "OPEN")
        return s["f1"] + 0.5 * s["em"]
    p = normalize_word(pred.lower()).strip()
    g = normalize_word(gt.lower()).strip()
    if g in ("yes", "no"):
        first = re.split(r"[\s,.;:]+", p)[0] if p else ""
        return 1.0 if first == g else 0.0
    s = vqa_score(pred, gt, "OPEN")  # non-binary closed answers (e.g. SLAKE "left")
    return s["f1"] + 0.5 * s["em"]


def load_json(p):
    with open(p) as f:
        return json.load(f)
