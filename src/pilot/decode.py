"""Training-free hallucination-mitigation decoding baselines (as in MedAlign's tables), applied on top of a
(LoRA-)tuned LLaVA-Med / HuatuoGPT-Vision, evaluated with the same VQA metric.

Methods (batch size 1, every branch KV-cached; all contrastive methods take the argmax of the adjusted scores,
whereas MedAlign's model_vqa.py samples from them at temperature 1 -- we keep one deterministic protocol):
  greedy  plain greedy (sanity check against eval_vqa.py)
  vcd     Visual Contrastive Decoding (Leng et al., CVPR 2024): contrast with a diffusion-noised image,
          s = (1+a) l(v) - a l(v_noise), adaptive plausibility cut beta (defaults a=1, beta=0.1, noise step 500)
  m3id    M3ID (Favero et al., CVPR 2024): contrast with the image-free (blind) prompt with a time-growing weight,
          s = lp(v) + (1-g_t)/g_t (lp(v) - lp(blind)),  g_t = exp(-lam t)
  dola    DoLa (Chuang et al., ICLR 2024): contrast the final layer with the max-JSD premature layer from the
          'high' bucket (16,18,...,30), relative-top cut 0.1
  pai     PAI (Liu et al., ECCV 2024): last-query pre-softmax attention to image tokens amplified,
          z <- z + alpha |z| in layers [2, 32), plus guidance against the image-free prompt,
          s = gamma l_pai(v) - (gamma-1) l(blind)  (alpha=0.5, gamma=1.1)
  nucleus Nucleus sampling (Holtzman et al., ICLR 2020), MedAlign model_vqa.py 'nucleus': do_sample, temperature 1.0,
          top_p 0.9, top_k 0 (HF TopPLogitsWarper semantics); seed = question index (torch.manual_seed(i)).
  opera   OPERA (Huang et al., CVPR 2024). MedAlign calls OPERA's patched HF generate (opera_decoding=True), which is
          not part of MedAlign's repo, so `opera_decode` re-implements OPERA's `opera_beam_search`
          (shikiw/OPERA, transformers-4.29.2/src/transformers/generation/utils.py) line by line on our KV-cached
          loop: 5 beams; at every step the top-`num_attn_candidates` logits of each beam are kept, each candidate is
          fed once to get its last-layer self-attention row (max over heads, row-normalised); for the first 10
          response tokens the candidate score is raised by its attention mass on the image tokens, afterwards it is
          lowered by the over-trust penalty max_c 1e-7 * prod_{i>=c} (scale * w_ic) over the response window
          (stored in fp16 exactly as OPERA does); retrospection-allocation rolls back to (summary position + 1) and
          rejects the previously chosen tokens when the argmax column has been the same for > threshold steps
          (at most num_attn_candidates times per position). Settings from MedAlign's model_vqa.py:
          LLaVA-Med  num_beams 5, scale_factor 25, threshold 25, num_attn_candidates 5, penalty_weights 1;
          HuatuoGPT  num_beams 5, scale_factor 50, threshold 15, num_attn_candidates 5, penalty_weights 1.
          key_position: image_start/end = actual position of the 576 visual tokens (MedAlign hard-codes 34, which is
          only right for the LLaVA-Med vicuna prompt), response_start = expanded prompt length.
          Logits are handled in fp32 (OPERA: model dtype). Rollback position indices are converted to Python ints.
  avisc   AVISC (Woo et al., 2024), MedAlign avisc_utils/avisc_sample.py + llava_mistral.py: at the prefill step the
          last-query attention to the image tokens is averaged over heads; layers are ranked by their image-attention
          share and the top layers covering layer_gamma=0.5 of it are kept; image tokens whose mean attention is
          below mean + lamb*std (lamb=1) are zeroed at the input-embedding level (masking_scheme 'zeros'), i.e.
          the contrast branch sees only the 'blind' (attention-sink) tokens; s = (1+a) l(v) - a l(v_blind) with
          a=1.0 and the beta=0.1 plausibility cut on l(v) (cd_alpha 1.0, cd_beta 0.1).
  damro   DAMRO (Gong et al., EMNLP 2024), MedAlign clip_encoder.get_damro_mask_idx + llava_mistral.py: the top-10
          patches by [CLS] attention (head mean) in the LAST CLIP layer are the outlier tokens; all other 566 visual
          tokens are zeroed at the input-embedding level in the contrast branch; s = (1+a) l(v) - a l(v_outlier)
          with a=0.5, beta=0.1 cut (cd_alpha 0.5, cd_beta 0.1). NB: in MedAlign's code the contrast branch is fed
          `inputs_embeds`, so forward() never recomputes damro_mask_idx and overwrites self.damro_mask_idx with None:
          their DAMRO branch is effectively unmasked (degenerates to the plausibility-cut sampler). We implement the
          intended DAMRO masking instead.
Attention maps (opera/avisc/damro) are obtained with output_attentions=True, which makes transformers 4.37's SDPA
modules fall back to the eager implementation for those calls only; the other methods are untouched.
A MedAlign/ERA adapter (steer_W.safetensors) is supported, so decoding can also be stacked on trained methods.
"""
import os, json, argparse, time, math, copy
import torch
import common as C
from common import load_json, seed_all, AFS
from eval_vqa import summarize


# ---------------------------------------------------------------- PAI: SDPA wrapper gated by decoder-layer hooks
PAI = {"on": False, "layer": -1, "img": None, "alpha": 0.5, "start": 2, "end": 32}
_SDPA = torch.nn.functional.scaled_dot_product_attention


def _pai_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    if not (PAI["on"] and PAI["img"] is not None and PAI["start"] <= PAI["layer"] < PAI["end"]):
        return _SDPA(q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale, **kw)
    sc = scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])
    lg = (q.float() @ k.float().transpose(-1, -2)) * sc
    Lq, Lk = lg.shape[-2:]
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            lg = lg.masked_fill(~attn_mask, float("-inf"))
        else:
            lg = lg + attn_mask.float()
    elif is_causal:
        cm = torch.ones(Lq, Lk, dtype=torch.bool, device=q.device).tril(Lk - Lq)
        lg = lg.masked_fill(~cm, float("-inf"))
    s, e = PAI["img"]
    row = lg[..., -1, s:e]
    lg[..., -1, s:e] = row + PAI["alpha"] * row.abs()
    return lg.softmax(-1).to(v.dtype) @ v


def install_pai(model, alpha, start=2, end=None):
    layers = model.get_model().layers
    PAI.update(alpha=alpha, start=start, end=end or len(layers))
    torch.nn.functional.scaled_dot_product_attention = _pai_sdpa
    for i, lay in enumerate(layers):
        lay.register_forward_pre_hook(lambda m, a_, i=i: PAI.__setitem__("layer", i))
    layers[-1].register_forward_hook(lambda m, a_, o: PAI.__setitem__("layer", -1))


def vcd_noise(img, step=500, T=1000):
    betas = torch.sigmoid(torch.linspace(-6, 6, T)) * (0.5e-2 - 1e-5) + 1e-5
    ab = torch.cumprod(1 - betas, 0)[step]
    x = img.float()
    return (ab.sqrt() * x + (1 - ab).sqrt() * torch.randn_like(x)).to(img.dtype)


def img_pos(ids):
    return (ids == C.IMAGE_TOKEN_INDEX).nonzero()[0].item()


class Branch:
    def __init__(self, model, ids, img, dtype, pai=False):
        self.model, self.ids, self.img, self.dtype, self.pai = model, ids, img, dtype, pai
        self.pkv = None
        if pai:
            ip = img_pos(ids)
            self.span = (ip, ip + C.N_VIS)

    @torch.no_grad()
    def step(self, last=None, hidden=False, attn=False):
        PAI["on"], PAI["img"] = self.pai, (self.span if self.pai else None)
        try:
            return self._step(last, hidden, attn)
        finally:
            PAI["on"], PAI["img"] = False, None

    def _step(self, last=None, hidden=False, attn=False):
        kw = {"output_attentions": True} if attn else {}
        if self.pkv is None:
            if C.CB["fn"] is not None:
                C.CB["fn"]([self.ids], None, True)
            imgs = None if self.img is None else self.img[None].to("cuda", self.dtype)
            out = self.model(input_ids=self.ids[None].cuda(), images=imgs, use_cache=True,
                             output_hidden_states=hidden, **kw)
            if C.CB["fn"] is not None:
                C.CB["fn"](None, None, True)
        else:
            out = self.model(input_ids=torch.tensor([[last]], device="cuda"), past_key_values=self.pkv,
                             use_cache=True, output_hidden_states=hidden, **kw)
        self.pkv = out.past_key_values
        return out


class MaskBranch(Branch):
    """image branch whose visual tokens at relative indices `rel` are zeroed at the input-embedding level
    (MedAlign llava_mistral.forward, masking_scheme='zeros': input_embed[idx + image_start] = 0)."""

    def __init__(self, model, ids, img, dtype, rel):
        super().__init__(model, ids, img, dtype)
        self.ip, self.rel = img_pos(ids), rel

    def _step(self, last=None, hidden=False, attn=False):
        if self.pkv is not None:
            return super()._step(last, hidden, attn)
        if C.CB["fn"] is not None:
            C.CB["fn"]([self.ids], None, True)
        r = self.model.prepare_inputs_labels_for_multimodal(self.ids[None].cuda(), None, None, None, None,
                                                            self.img[None].to("cuda", self.dtype))
        pos, am, emb = r[1], r[2], r[4].clone()
        emb[0, self.ip + self.rel.to(emb.device)] = 0.0
        out = self.model(inputs_embeds=emb, attention_mask=am, position_ids=pos, use_cache=True)
        if C.CB["fn"] is not None:
            C.CB["fn"](None, None, True)
        self.pkv = out.past_key_values
        return out


# ---------------------------------------------------------------- AVISC / DAMRO token selection
def avisc_mask(attns, s, layer_gamma=0.5, lamb=1.0):
    """MedAlign avisc_sample.py: relative indices (0..575) of the image tokens to zero in the contrast branch."""
    e = s + C.N_VIS
    por = torch.stack([a.float().mean(1)[:, -1, s:e].sum() for a in attns])  # per-layer image-attention mass
    por = por / por.sum()
    srt = torch.sort(por / por.sum(), descending=True)[0]  # count_top_p
    k = int((torch.cumsum(srt, 0) < float(layer_gamma)).sum()) + 1
    top = torch.topk(por, k).indices
    att = torch.stack([attns[i].float().mean(1)[:, -1, s:e] for i in top], 1).mean(1)  # [1, 576]
    return torch.where(att < att.mean() + att.std() * lamb)[1]


@torch.no_grad()
def damro_mask(model, pix, topk=10):
    """MedAlign clip_encoder.get_damro_mask_idx: all patches except the top-k by [CLS] attention in the last ViT layer."""
    vt = model.get_vision_tower()
    o = vt.vision_tower(pix[None].to(device=vt.device, dtype=vt.dtype), output_attentions=True)
    cls = o.attentions[-1].float().mean(1)[0, 0, 1:]  # [576]
    keep = torch.zeros_like(cls, dtype=torch.bool)
    keep[torch.topk(cls, topk).indices] = True
    return (~keep).nonzero()[:, 0]


def top_p_filter(s, top_p):
    """HF TopPLogitsWarper (min_tokens_to_keep=1) on a 1-D score vector."""
    sl, si = torch.sort(s, descending=False)
    rm = sl.softmax(-1).cumsum(-1) <= (1 - top_p)
    rm[-1:] = False
    return s.masked_fill(rm.scatter(0, si, rm), -float("inf"))


# ---------------------------------------------------------------- OPERA (port of opera_beam_search)
def _pkv_rep(pkv, n):
    return tuple((k.repeat(n, 1, 1, 1), v.repeat(n, 1, 1, 1)) for k, v in pkv)


def _pkv_sel(pkv, idx):
    return tuple((k.index_select(0, idx), v.index_select(0, idx)) for k, v in pkv)


def _zcol(x):
    return torch.cat([x, x.new_zeros(x.shape[:-1] + (1,))], -1)


@torch.no_grad()
def opera_decode(model, tok, item, a, dtype):
    from transformers.generation.beam_search import BeamSearchScorer
    nb, nc, pw, W = a.opera_beams, a.opera_cands, a.opera_penalty, 512
    scale_factor, threshold = a.opera_scale, a.opera_threshold
    ids, dev = item.ids, "cuda"
    ip = img_pos(ids)
    img_s, img_e = ip, ip + C.N_VIS  # OPERA key_position (image_end slice is inclusive, as in OPERA)
    rs = len(ids) - 1 + C.N_VIS  # response_start
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos

    def fwd(x, pkv, attn=True):
        kw = {"output_attentions": True} if attn else {}
        return model(input_ids=x, past_key_values=pkv, use_cache=True, **kw)

    # prefill once (identical for all beams; OPERA expands the prompt to num_beams before the first forward)
    if C.CB["fn"] is not None:
        C.CB["fn"]([ids], None, True)
    o0 = model(input_ids=ids[None].to(dev), images=item.pix[None].to(dev, dtype), use_cache=True,
               output_attentions=True)
    if C.CB["fn"] is not None:
        C.CB["fn"](None, None, True)
    pkv0 = _pkv_rep(o0.past_key_values, nb)
    attn0 = o0.attentions[-1].max(1, keepdim=True).values.float().repeat(nb, 1, 1, 1)  # [nb,1,L,L]
    logits0 = o0.logits[:, -1].float().repeat(nb, 1)
    del o0

    scorer = BeamSearchScorer(batch_size=1, num_beams=nb, device=dev, length_penalty=1.0, do_early_stopping=False,
                              num_beam_hyps_to_keep=1, max_length=a.max_new_tokens)
    input_ids = torch.zeros((nb, 0), dtype=torch.long, device=dev)  # generated tokens only (HF inputs_embeds path)
    beam_scores = torch.zeros(nb, device=dev)
    beam_scores[1:] = -1e9
    history_states, history_rollback_locs = [], None
    beam_next_tokens = beam_idx = None
    max_rollback_time = torch.zeros(W)
    reject_token_pos_gather = [[] for _ in range(W)]
    cur_len, pkv, attn_prev = 0, None, None
    first = True
    while True:
        state = {"input_ids": input_ids.clone(), "beam_scorer": copy.deepcopy(scorer), "cur_len": cur_len}
        if first:
            logits, pkv_cur, attn_prev = logits0, pkv0, attn0
        else:
            o = fwd(input_ids[:, -1:], pkv)
            logits, pkv_cur = o.logits[:, -1].float(), o.past_key_values
            attn_prev = torch.cat([_zcol(attn_prev)[beam_idx],
                                   o.attentions[-1].max(1, keepdim=True).values.float()], -2)
            del o
        state["attn_previous"] = attn_prev.cpu()

        cand_scores, cand_tokens = torch.topk(logits, nc, dim=-1, largest=True, sorted=True)  # [nb, nc]
        state["candidate_tokens"] = cand_tokens.clone()
        state["beam_scores"] = beam_scores.clone()
        state["beam_next_tokens"] = beam_next_tokens.clone() if beam_next_tokens is not None else None
        state["beam_idx"] = beam_idx.clone() if beam_idx is not None else None

        # self-attention row of every candidate
        sq = _zcol(attn_prev)
        attn_last = []
        for c in range(nc):
            ot = fwd(cand_tokens[:, c:c + 1], pkv_cur)
            ao = ot.attentions[-1].max(1, keepdim=True).values.float()  # [nb,1,1,kv+1]
            attn_last.append(torch.cat([sq, ao], -2))
            del ot
        attn_last = torch.cat(attn_last, 1)  # [nb, nc, q+1, kv+1]
        attn_last = attn_last / attn_last.sum(-1, keepdim=True)
        attn_local = scale_factor * attn_last[:, :, rs:, rs:]
        n_resp = attn_local.shape[-1]
        attn_local_scores = torch.zeros(attn_local.shape[0], attn_local.shape[1], n_resp, dtype=torch.float16,
                                        device=dev)
        for j in range(n_resp):
            attn_local_scores[..., j] = (1e-7 * attn_local[..., j:, j].prod(-1)).to(torch.float32)
        attn_i = attn_last[:, :, -1, img_s:img_e + 1].sum(-1)  # [nb, nc]
        rollback_scores, rollback_locs = attn_local_scores.max(-1)
        rollback_loc = int(rollback_locs.mode().values.mode().values)
        penalty_scores = -attn_i if n_resp <= 10 else rollback_scores
        if history_rollback_locs is None:
            history_rollback_locs = [rollback_locs.mode().values[:, None]]
        else:
            history_rollback_locs.append(rollback_locs.mode().values[:, None])
        rollback_loc_gathers = torch.cat(history_rollback_locs, -1)  # [nb, steps]
        cand_scores = cand_scores - pw * penalty_scores.float()
        state["candidate_token_scores"] = cand_scores.clone()
        if len(history_states) >= W:
            history_states.pop(0)
        history_states.append(state)
        del attn_last, attn_local, attn_local_scores

        # retrospection-allocation (rollback)
        try:
            if not all(int((g == rollback_loc).long().sum()) > int(threshold) for g in rollback_loc_gathers):
                raise AssertionError
            if rollback_loc < 10:
                raise AssertionError
            rollback_pos = rollback_loc + 1
            if max_rollback_time[rollback_pos] >= nc:
                rollback_pos = rollback_pos - 1
                if max_rollback_time[rollback_pos] >= nc:
                    raise AssertionError
                max_rollback_time[rollback_pos] += 1
            else:
                max_rollback_time[rollback_pos] += 1
            if n_resp - rollback_pos > W + 1:
                rollback_pos = max(1, n_resp - W - 1)
            for j in range(n_resp - rollback_pos - 2):
                history_states.pop(-1)
                history_rollback_locs.pop(-1)
                reject_token_pos_gather[-(j + 1)] = []
            hs2, hs1 = history_states[-2], history_states[-1]
            input_ids, scorer, cur_len = hs2["input_ids"], hs2["beam_scorer"], hs2["cur_len"]
            attn_prev = hs2["attn_previous"].to(dev)
            cand_scores, cand_tokens = hs2["candidate_token_scores"], hs2["candidate_tokens"]
            beam_scores = hs2["beam_scores"]
            beam_next_tokens, beam_idx = hs1["beam_next_tokens"], hs1["beam_idx"]
            # recompute the cache / logits of the restored state from the prompt cache
            pk = pkv0
            if input_ids.shape[1] > 1:
                pk = fwd(input_ids[:, :-1], pkv0, attn=False).past_key_values
            o = fwd(input_ids[:, -1:], pk, attn=False)
            logits, pkv_cur = o.logits[:, -1].float(), o.past_key_values
            del o
            history_states.pop(-1)
            history_rollback_locs.pop(-1)
            reject_token_pos_gather[rollback_pos + 1] = []
            logits = logits - (999. + logits.min(-1, keepdim=True).values)
            V = logits.shape[-1]
            logits = logits.view(1, nb * V)
            reject_token_pos = beam_idx.view(1, nb) * V + beam_next_tokens.view(1, nb)
            if len(reject_token_pos_gather[rollback_pos]) > 0:
                reject_token_pos = torch.cat([reject_token_pos_gather[rollback_pos], reject_token_pos], -1)
            reject_token_pos_gather[rollback_pos] = reject_token_pos
            logits = logits.scatter(-1, reject_token_pos, -999.).view(nb, V)
        except (AssertionError, IndexError):
            logits = torch.full_like(logits, -999.).scatter(-1, cand_tokens, cand_scores)

        scores = logits.log_softmax(-1) + beam_scores[:, None]
        V = scores.shape[-1]
        scores, next_tokens = torch.topk(scores.view(1, nb * V), 2 * nb, dim=1, largest=True, sorted=True)
        next_indices = torch.div(next_tokens, V, rounding_mode="floor")
        next_tokens = next_tokens % V
        bo = scorer.process(input_ids, scores, next_tokens, next_indices, pad_token_id=pad, eos_token_id=eos,
                            decoder_prompt_len=0)
        beam_scores, beam_next_tokens, beam_idx = bo["next_beam_scores"], bo["next_beam_tokens"], bo["next_beam_indices"]
        input_ids = torch.cat([input_ids[beam_idx, :], beam_next_tokens.unsqueeze(-1)], dim=-1)
        pkv = _pkv_sel(pkv_cur, beam_idx)
        del pkv_cur
        cur_len += 1
        first = False
        if scorer.is_done or input_ids.shape[-1] >= a.max_new_tokens:
            break
    seq = scorer.finalize(input_ids, beam_scores, next_tokens, next_indices, pad_token_id=pad, eos_token_id=eos,
                          max_length=a.max_new_tokens, decoder_prompt_len=0)["sequences"][0].tolist()
    if eos in seq:
        seq = seq[:seq.index(eos)]
    return tok.decode(seq, skip_special_tokens=True).strip()


# ---------------------------------------------------------------- main per-item loop
@torch.no_grad()
def decode_one(model, tok, item_img, item_blind, method, a, dtype):
    if method == "opera":
        return opera_decode(model, tok, item_img, a, dtype)
    main = Branch(model, item_img.ids, item_img.pix, dtype, pai=(method == "pai"))
    aux = None
    if method == "vcd":
        aux = Branch(model, item_img.ids, vcd_noise(item_img.pix, a.noise_step), dtype)
    elif method in ("m3id", "pai"):
        aux = Branch(model, item_blind.ids, None, dtype)
    elif method == "damro":
        aux = MaskBranch(model, item_img.ids, item_img.pix, dtype, damro_mask(model, item_img.pix, a.damro_topk))
    toks, last = [], None
    for t in range(a.max_new_tokens):
        o = main.step(last, hidden=(method == "dola"), attn=(method == "avisc" and t == 0))
        lc = o.logits[0, -1].float()
        if method == "avisc" and t == 0:
            rel = avisc_mask(o.attentions, img_pos(item_img.ids), a.avisc_layer_gamma, a.avisc_lamb)
            aux = MaskBranch(model, item_img.ids, item_img.pix, dtype, rel)
            o = None
        if method == "greedy":
            s = lc
        elif method == "nucleus":
            s = top_p_filter(lc / a.temperature, a.top_p)
        elif method == "vcd":
            lu = aux.step(last).logits[0, -1].float()
            pc = lc.softmax(-1)
            s = (1 + a.alpha) * lc - a.alpha * lu
            s[pc < a.beta * pc.max()] = -float("inf")
        elif method in ("avisc", "damro"):
            lm = aux.step(last).logits[0, -1].float()
            if torch.isnan(lm).any():
                lm = lc
            al = a.avisc_alpha if method == "avisc" else a.damro_alpha
            s = (1 + al) * lc - al * lm
            s[lc < math.log(a.beta) + lc.max()] = -float("inf")
        elif method == "m3id":
            lpc = lc.log_softmax(-1)
            lpu = aux.step(last).logits[0, -1].float().log_softmax(-1)
            g = math.exp(-a.lam * (t + 1))
            s = lpc + (1 - g) / g * (lpc - lpu)
        elif method == "pai":
            lu = aux.step(last).logits[0, -1].float()
            s = a.gamma * lc - (a.gamma - 1) * lu
        elif method == "dola":
            hs = o.hidden_states  # (emb, layer1..layerN); last one is already final-normed
            N = len(hs) - 1
            lpf = lc.log_softmax(-1)
            pf = lpf.exp()
            best, bj = -1.0, None
            for j in range(N // 2, N, 2):
                h = model.get_model().norm(hs[j][0, -1])
                lpj = model.lm_head(h).float().log_softmax(-1)
                m = 0.5 * (pf + lpj.exp())
                js = 0.5 * (pf * (lpf - m.clamp_min(1e-20).log())).sum() + \
                     0.5 * (lpj.exp() * (lpj - m.clamp_min(1e-20).log())).sum()
                if js > best:
                    best, bj = js.item(), lpj
            s = lpf - bj
            s[pf < a.relative_top * pf.max()] = -float("inf")
        else:
            raise ValueError(method)
        nxt = int(torch.multinomial(s.softmax(-1), 1)) if method == "nucleus" else int(s.argmax())
        if nxt == tok.eos_token_id:
            break
        toks.append(nxt)
        last = nxt
    return tok.decode(toks, skip_special_tokens=True).strip()


OPERA_DEFAULTS = {"llava": (25.0, 25), "huatuo": (50.0, 15)}  # MedAlign model_vqa.py (scale_factor, threshold)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="llava", choices=["llava", "huatuo"])
    ap.add_argument("--dataset", default="SLAKE")
    ap.add_argument("--split", default="test")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--methods", default="greedy,vcd,m3id,dola,pai")
    ap.add_argument("--out", required=True, help="output prefix; writes <out>.<method>.preds.jsonl / .metrics.json")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--noise_step", type=int, default=500)
    ap.add_argument("--lam", type=float, default=0.02)
    ap.add_argument("--relative_top", type=float, default=0.1)
    ap.add_argument("--pai_alpha", type=float, default=0.5)
    ap.add_argument("--gamma", type=float, default=1.1)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--opera_beams", type=int, default=5)
    ap.add_argument("--opera_scale", type=float, default=None, help="default: 25 (llava) / 50 (huatuo), as MedAlign")
    ap.add_argument("--opera_threshold", type=int, default=None, help="default: 25 (llava) / 15 (huatuo), as MedAlign")
    ap.add_argument("--opera_cands", type=int, default=5)
    ap.add_argument("--opera_penalty", type=float, default=1.0)
    ap.add_argument("--avisc_alpha", type=float, default=1.0)
    ap.add_argument("--avisc_layer_gamma", type=float, default=0.5)
    ap.add_argument("--avisc_lamb", type=float, default=1.0)
    ap.add_argument("--damro_alpha", type=float, default=0.5)
    ap.add_argument("--damro_topk", type=int, default=10)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--no_suffix", action="store_true", help="no short-answer suffix (report generation)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.opera_scale is None:
        a.opera_scale = OPERA_DEFAULTS[a.backend][0]
    if a.opera_threshold is None:
        a.opera_threshold = OPERA_DEFAULTS[a.backend][1]
    seed_all(0)
    from backend import get_backend
    be = get_backend(a.backend, suffix=not a.no_suffix)
    model = be.model
    if a.adapter:
        from peft import PeftModel
        for ad in a.adapter.split(","):
            model = PeftModel.from_pretrained(model, ad).merge_and_unload()
            sw = os.path.join(ad, "steer_W.safetensors")
            if os.path.exists(sw):
                from safetensors.torch import load_file
                from align import LlavaAligner
                st = load_file(sw)
                al = LlavaAligner(model, layer=int(st["layer"]), steer=True, with_expert=False)
                al.W.data.copy_(st["W"].cuda())
                al.install_callback()
                print("loaded steering W at layer", int(st["layer"]), flush=True)
    model.eval()
    if "pai" in a.methods.split(","):
        install_pai(model, a.pai_alpha)
    dtype = next(model.get_model().mm_projector.parameters()).dtype
    d = f"{AFS}/data_proc/{a.dataset}"
    items = load_json(f"{d}/{a.split}.json")
    if a.limit:
        items = items[:a.limit]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for method in a.methods.split(","):
        pf = f"{a.out}.{method}.preds.jsonl"
        if os.path.exists(f"{a.out}.{method}.metrics.json"):
            print("skip", method, flush=True); continue
        done = {}
        if os.path.exists(pf):  # resume
            for l in open(pf):
                p = json.loads(l); done[p["question_id"]] = p
        t0 = time.time()
        with open(pf, "a") as f:
            for i, it in enumerate(items):
                if it["id"] in done:
                    continue
                torch.manual_seed(i)  # VCD noise / nucleus sampling are per-item reproducible
                ii = be.make(it, f"{d}/images", "image")
                ib = be.make(it, f"{d}/images", "blind")
                txt = decode_one(model, be.tok, ii, ib, method, a, dtype)
                p = {"question_id": it["id"], "text": txt}
                done[it["id"]] = p
                f.write(json.dumps(p) + "\n"); f.flush()
        preds = [done[it["id"]] for it in items]
        met, _ = summarize(items, preds)
        met.update({"secs": time.time() - t0, "method": method, "adapter": a.adapter, "dataset": a.dataset})
        if method == "opera":
            met.update({"opera_scale": a.opera_scale, "opera_threshold": a.opera_threshold})
        json.dump(met, open(f"{a.out}.{method}.metrics.json", "w"), indent=1)
        print(method, json.dumps(met), flush=True)
