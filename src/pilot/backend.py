"""Model backends with one interface for LLaVA-Med-1.5 and Qwen2.5-VL.

Item = per-sample prompt (prompt_ids 1D LongTensor, pix, grid). Modes: "image" | "blind" (no image) | "gray".
Interface: make(item_dict, image_folder, mode) -> Item; answer_ids(str); logprobs(model, items, comps);
generate(model, items, max_new_tokens, **gen) -> (seqs, texts); layers(model); kinds(item, comp) (0=answer,
1=visual, 2=text, for one unpadded sample); visual_mask_*; eos_ids.
"""
import os, json
from dataclasses import dataclass
import torch
from PIL import Image
import common as C

SUFFIX = "\nAnswer the question using a single word or phrase."
LORA_RE = r"model\.(language_model\.)?layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up)_proj)"
LORA_RE_ALL = r"model\.(language_model\.)?layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


@dataclass
class Item:
    ids: torch.Tensor
    pix: torch.Tensor = None
    grid: torch.Tensor = None


def unwrap(m):
    return m.get_base_model() if hasattr(m, "get_base_model") else m


def enable_ckpt(model):
    """gradient checkpointing for small GPUs (non-reentrant, works with frozen base + LoRA)."""
    unwrap(model).gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    unwrap(model).config.use_cache = False


def lora_group(n):
    l = int(n.split(".layers.")[1].split(".")[0])
    if any(k in n for k in ["q_proj", "k_proj", "v_proj"]):
        return f"attn_in.{l}"
    return f"o_in.{l}" if "o_proj" in n else f"mlp_in.{l}"


def install_soft_precond(peft_model, basis_path, lam):
    """Blind-drift-budget preconditioner on every LoRA-A input: A_eff = A_hat P, P = U diag(sqrt(lam/(e+lam))) U^T + I - UU^T.
    Steepest descent under the metric tr(dW (C_blind + lam I) dW^T) (ROME C^-1 geometry on image-free keys)."""
    pb = torch.load(basis_path)
    Pg, n_hooked = {}, 0
    for n, mod in peft_model.named_modules():
        if not n.endswith("lora_A.default") or "down_proj" in n:
            continue
        g = lora_group(n)
        if g not in Pg:
            U = pb["basis"][g].float().cuda()
            ev = pb["eigvals"][g].float().cuda()
            e = ev[:U.shape[1]] / (ev.sum() / ev.numel())
            s = torch.sqrt(lam / (e + lam))
            P = (U * s) @ U.T + torch.eye(U.shape[0], device="cuda") - U @ U.T
            Pg[g] = P.to(torch.bfloat16) if C.SMALL_GPU else P
        mod.register_forward_pre_hook(lambda m, inp, P=Pg[g]: ((inp[0].to(P.dtype) @ P).to(inp[0].dtype),))
        n_hooked += 1
    print(f"soft blind-drift preconditioner lam={lam}: {n_hooked} LoRA-A modules, {len(Pg)} groups", flush=True)


def get_backend(name, model_path=None, suffix=True, device="cuda:0"):
    if name == "llava":
        return LlavaBackend(model_path, suffix)
    if name == "huatuo":  # HuatuoGPT-Vision-7B: LLaVA architecture with a Qwen2 LLM
        return LlavaBackend(model_path or C.HUATUO_MODEL, suffix)
    return QwenBackend(model_path, suffix, device=device)


# ----------------------------------------------------------------------------------------------- LLaVA-Med
class LlavaBackend:
    name = "llava"

    def __init__(self, model_path=None, suffix=True):
        self.tok, self.model, self.ip = C.load_model(model_path or C.DEFAULT_MODEL)
        self.suffix = SUFFIX if suffix else ""
        self.gray = C.process_images([Image.new("RGB", (336, 336), (128, 128, 128))], self.ip, self.model.config)[0]
        self.eos_ids = [self.tok.eos_token_id]

    def layers(self, m=None):
        return unwrap(m or self.model).get_model().layers

    def make(self, it, folder, mode="image"):
        q = it["question"] + self.suffix
        if mode == "blind":
            return Item(C.prompt_ids(self.tok, q, with_image=False))
        img = self.gray if mode == "gray" else C.load_image_tensor(os.path.join(folder, it["image"]), self.ip,
                                                                   self.model.config)
        return Item(C.prompt_ids(self.tok, q, with_image=True), img)

    def answer_ids(self, a):
        return C.answer_ids(self.tok, a)

    def _imgs(self, items):
        return torch.stack([i.pix for i in items]) if items[0].pix is not None else None

    def logprobs(self, model, items, comps):
        return C.completion_logprobs(model, [i.ids for i in items], comps, self._imgs(items))

    def generate(self, model, items, max_new_tokens=32, max_images=None, **kw):
        max_images = max_images or (16 if C.SMALL_GPU else 64)
        nrs = max(kw.get("num_return_sequences", 1), kw.get("num_beams", 1))  # beams also multiply the batch
        if len(items) * nrs > max_images and len(items) > 1:
            step = max(1, max_images // nrs)
            S, T = [], []
            for s in range(0, len(items), step):
                a, b_ = self.generate(model, items[s:s + step], max_new_tokens, max_images, **kw)
                S += a; T += b_
            return S, T
        return C.generate_batch(model, self.tok, [i.ids for i in items], self._imgs(items),
                                max_new_tokens=max_new_tokens, **kw)

    def kinds(self, item, comp):
        p = item.ids
        if item.pix is None:
            k = torch.full((len(p) + len(comp),), 2, dtype=torch.long)
            k[len(p):] = 0
            return k
        ipos = (p == C.IMAGE_TOKEN_INDEX).nonzero()[0].item()
        T = len(p) - 1 + C.N_VIS + len(comp)
        k = torch.full((T,), 2, dtype=torch.long)
        k[ipos:ipos + C.N_VIS] = 1
        k[T - len(comp):] = 0
        return k

    def install_gate(self, peft_model):
        return C.install_gate(peft_model)  # masks computed inside common for LLaVA


# ----------------------------------------------------------------------------------------------- Qwen2.5-VL
QWEN_DEFAULT = "/mnt/afs/260010240/models/Qwen2.5-VL-7B-Instruct"


class QwenBackend:
    name = "qwen"

    def __init__(self, model_path=None, suffix=True, side=448, device="cuda:0"):
        from transformers import AutoProcessor, AutoConfig
        path = model_path or QWEN_DEFAULT
        self.dev = torch.device(device)
        mtype = AutoConfig.from_pretrained(path).model_type
        if mtype.startswith("qwen3"):  # Qwen3-VL (transformers >= 4.57); images are pre-resized to side x side
            from transformers import Qwen3VLForConditionalGeneration as MCls
            proc_kw = {}
        else:
            from transformers import Qwen2_5_VLForConditionalGeneration as MCls
            proc_kw = dict(min_pixels=side * side, max_pixels=side * side)
        self.model = MCls.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to(self.dev)
        self.model.requires_grad_(False)
        self.proc = AutoProcessor.from_pretrained(path, **proc_kw)
        self.tok = self.proc.tokenizer
        self.side = side
        self.suffix = SUFFIX if suffix else ""
        self.img_tok = self.model.config.image_token_id
        self.im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.eos_ids = [self.im_end, self.tok.convert_tokens_to_ids("<|endoftext|>")]
        self.pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos_ids[1]
        self._cache = {}

    def layers(self, m=None):
        inner = unwrap(m or self.model).model
        return inner.layers if hasattr(inner, "layers") else inner.language_model.layers

    def _image(self, path):
        if path is None:
            return Image.new("RGB", (self.side, self.side), (128, 128, 128))
        return Image.open(path).convert("RGB").resize((self.side, self.side))

    def make(self, it, folder, mode="image"):
        key = (it["id"], mode, self.suffix)
        if key in self._cache:
            return self._cache[key]
        q = it["question"] + self.suffix
        content = [{"type": "text", "text": q}] if mode == "blind" else [{"type": "image"}, {"type": "text", "text": q}]
        text = self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True)
        if mode == "blind":
            item = Item(self.tok(text, return_tensors="pt").input_ids[0])
        else:
            img = self._image(None if mode == "gray" else os.path.join(folder, it["image"]))
            enc = self.proc(text=[text], images=[img], return_tensors="pt")
            pix = enc.pixel_values
            if mode == "gray":  # one shared gray tensor (host-RAM: pixel tensors are ~5 MB each)
                self._gray_pix = getattr(self, "_gray_pix", pix)
                pix = self._gray_pix
            item = Item(enc.input_ids[0], pix, enc.image_grid_thw)
        n_img = getattr(self, "_n_img_cached", 0)
        if mode == "blind" or mode == "gray" or n_img < 3000:  # cap image-bearing cache entries
            self._cache[key] = item
            if mode == "image":
                self._n_img_cached = n_img + 1
        return item

    def answer_ids(self, a):
        return torch.tensor(self.tok(a.strip(), add_special_tokens=False).input_ids + [self.im_end])

    def _batch(self, items, comps=None):
        seqs = [torch.cat([i.ids, c]) for i, c in zip(items, comps)] if comps is not None else [i.ids for i in items]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.pad, dtype=torch.long)
        attn = torch.zeros((len(seqs), L), dtype=torch.long)
        for k, s in enumerate(seqs):  # left padding
            ids[k, L - len(s):] = s
            attn[k, L - len(s):] = 1
        pix = torch.cat([i.pix for i in items]).to(self.dev) if items[0].pix is not None else None
        grid = torch.cat([i.grid for i in items]).to(self.dev) if items[0].grid is not None else None
        return ids.to(self.dev), attn.to(self.dev), pix, grid

    def logprobs(self, model, items, comps):
        ids, attn, pix, grid = self._batch(items, comps)
        if C.GATE["enabled"]:
            C.GATE["mask"] = (ids == self.img_tok).float()
        kw = dict(input_ids=ids, attention_mask=attn, use_cache=False)
        if pix is not None:
            kw.update(pixel_values=pix.to(torch.bfloat16), image_grid_thw=grid)
        out = model(**kw)
        # GATE['mask'] intentionally kept until the next call (needed when backward recomputes under checkpointing)
        logits = out.logits
        res = []
        for k, c in enumerate(comps):
            n = len(c)
            lg = logits[k, -n - 1:-1].float()
            res.append(torch.log_softmax(lg, -1).gather(-1, c.to(self.dev)[:, None]).squeeze(-1))
        return res

    def dists(self, model, items, comps):
        """Full next-token log-distributions [n_i, V] at each completion position (for distillation)."""
        ids, attn, pix, grid = self._batch(items, comps)
        kw = dict(input_ids=ids, attention_mask=attn, use_cache=False)
        if pix is not None:
            kw.update(pixel_values=pix.to(torch.bfloat16), image_grid_thw=grid)
        logits = model(**kw).logits
        return [torch.log_softmax(logits[k, -len(c) - 1:-1].float(), -1) for k, c in enumerate(comps)]

    @torch.no_grad()
    def generate(self, model, items, max_new_tokens=32, max_images=None, **kw):
        max_images = max_images or (8 if C.SMALL_GPU else 16)
        # Qwen2.5-VL's SDPA vision tower builds a dense mask over ALL patches in the call -> chunk by #images
        nrs = kw.get("num_return_sequences", 1)
        if items[0].pix is not None and len(items) * nrs > max_images and len(items) > 1:
            step = max(1, max_images // nrs)
            S, T = [], []
            for s in range(0, len(items), step):
                a, b = self.generate(model, items[s:s + step], max_new_tokens, max_images, **kw)
                S += a; T += b
            return S, T
        ids, attn, pix, grid = self._batch(items)
        g = dict(max_new_tokens=max_new_tokens, eos_token_id=self.eos_ids, pad_token_id=self.pad, use_cache=True)
        if "temperature" not in kw and not kw.get("do_sample", False):
            g.update(temperature=None, top_p=None, top_k=None)
        g.update(kw)
        if pix is not None:
            g.update(pixel_values=pix.to(torch.bfloat16), image_grid_thw=grid)
        if C.GATE["enabled"]:
            C.GATE["mask"] = (ids == self.img_tok).float()
        out = unwrap(model).generate(input_ids=ids, attention_mask=attn, **g)
        C.GATE["mask"] = None
        seqs, texts = [], []
        for row in out[:, ids.shape[1]:].tolist():
            cut = next((j for j, t in enumerate(row) if t in self.eos_ids), None)
            ended = cut is not None
            row = row[:cut] if ended else row
            seqs.append(torch.tensor(row + ([self.im_end] if ended else []), dtype=torch.long))
            texts.append(self.tok.decode(row, skip_special_tokens=True).strip())
        return seqs, texts

    def kinds(self, item, comp):
        ids = torch.cat([item.ids, comp])
        k = torch.full((len(ids),), 2, dtype=torch.long)
        k[ids == self.img_tok] = 1
        k[len(item.ids):] = 0
        return k

    def install_gate(self, peft_model):
        return C.install_gate(peft_model)
