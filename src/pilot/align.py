"""MedAlign-style alignment (and See-Recognise-Decide extensions) for LLaVA-Med-1.5 (Mistral) in our pipeline.

MedAlign (AAAI-26) at LLM layer l (20 for LLaVA-Med):
  * steering  X~ = (I + W) X_v^{l-1}  on the 576 visual tokens entering layer l (W trainable, zero init; also used at inference)
  * L_vis = mean_{ij} (S^e_ij - S^x_ij)^2, S = cosine-similarity matrices of expert patch features and X~
  * L_att = KL( E_a || M^l_a ),  E_a = expert [CLS]->patch attention, M^l_a = head-averaged attention of layer l from text
            positions (question + answer, after the image) to the visual tokens, renormalised over visual tokens.
Attention weights are recomputed from layer-l q/k (SDPA does not return them).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import common as C
from expert import load_expert, cos_sim_matrix

N_VIS = 576


class _GradScale(torch.autograd.Function):
    """identity forward, gradient scaled by s backward (soft stage routing)."""

    @staticmethod
    def forward(ctx, x, s):
        ctx.s = s
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * ctx.s, None


class LlavaAligner(nn.Module):
    def __init__(self, base, layer=20, steer=True, with_expert=True):
        super().__init__()
        self.base, self.layer = base, layer
        lay = base.get_model().layers[layer]
        d = base.config.hidden_size
        self.W = nn.Parameter(torch.zeros(d, d, device="cuda")) if steer else None
        self.rows = None  # list of (vis_start, n_total)
        self.vis = None
        self.att = None
        self.enabled = True
        self.expert = load_expert() if with_expert else None
        self.h1 = lay.register_forward_pre_hook(self._pre_layer, with_kwargs=True)
        self.h2 = lay.self_attn.register_forward_pre_hook(self._pre_attn, with_kwargs=True)
        self.pred_pos, self.hdec, self.dec_layer = None, None, None
        self.detach_in = False  # stage-specific gradient routing: cut gradients below layer l (decision-stage passes)

    def enable_era(self, dec_layer):
        """capture the decision-layer hidden state at the answer-predicting position (Evidence-Response Alignment)."""
        self.dec_layer = dec_layer
        self.base.get_model().layers[dec_layer].register_forward_hook(self._post_dec)

    def _post_dec(self, mod, args, out):
        if self.rows is None or self.pred_pos is None or not torch.is_grad_enabled():
            return None
        h = out[0] if isinstance(out, tuple) else out
        self.hdec = [None if p is None else h[r, p] for r, p in enumerate(self.pred_pos)]
        return None

    # ---------------------------------------------------------------- batch bookkeeping
    def set_batch(self, prompts, comps, left_pad=False):
        """right-padded training passes: rows = (vis_start, n_total); left-padded generation: (vis_start, None)."""
        if prompts is None:
            self.clear(); return
        rows = []
        n_exp = [len(p) - 1 + N_VIS for p in prompts]
        Lm = max(n_exp)
        for i, p in enumerate(prompts):
            ip = (p == C.IMAGE_TOKEN_INDEX).nonzero()
            if len(ip) == 0:
                rows.append(None); continue
            ip = ip[0].item()
            if left_pad:
                rows.append((Lm - n_exp[i] + ip, None))
            else:
                rows.append((ip, n_exp[i] + len(comps[i]), n_exp[i]))
        self.rows, self.vis, self.att = rows, None, None
        ss = getattr(self, "sent_starts", None)  # multi-position ERA: completion offsets of sentence-initial tokens
        self.pred_pos = [None if (r_ is None or left_pad) else
                         ([n_exp[i] - 1 + j for j in ss[i]] if ss is not None else n_exp[i] - 1)
                         for i, r_ in enumerate(rows)]

    def install_callback(self):
        C.CB["fn"] = lambda prompts, comps, left: self.set_batch(prompts, comps, left)

    def clear(self):
        self.rows, self.vis, self.att, self.pred_pos = None, None, None, None

    # ---------------------------------------------------------------- hooks
    def _pre_layer(self, mod, args, kwargs):
        if not self.enabled or self.rows is None:
            return None
        h = args[0] if args else kwargs["hidden_states"]
        if h.shape[1] < N_VIS:  # decode step (KV cache) — steering already applied at prefill
            return None
        vis = []
        if self.W is not None:
            h = h.clone()
        rows = self.rows
        if len(rows) != h.shape[0]:  # generation with num_return_sequences expands the batch
            rep = h.shape[0] // len(rows)
            rows = [r_ for r_ in rows for _ in range(rep)]
        for r, row in enumerate(rows):
            if row is None:
                vis.append(None); continue
            s = row[0]
            hv = h[r, s:s + N_VIS]
            if self.W is not None:
                hv = hv + (hv.float() @ self.W.T).to(hv.dtype)
                h[r, s:s + N_VIS] = hv
            vis.append(hv)
        self.vis = vis
        if self.detach_in:  # decision-stage loss must not (or only weakly) update layers < l and the steering W
            s = getattr(self, "route_scale", 0.0)
            h = h.detach() if s <= 0 else _GradScale.apply(h, s)
        if args:
            return (h,) + tuple(args[1:]), kwargs
        kwargs["hidden_states"] = h
        return args, kwargs

    def _pre_attn(self, mod, args, kwargs):
        if not self.enabled or self.rows is None or not torch.is_grad_enabled() or any(
                r_ is not None and (len(r_) < 3 or r_[1] is None) for r_ in self.rows):
            return None
        h = kwargs.get("hidden_states", args[0] if args else None)
        if h is None or h.shape[1] < N_VIS:
            return None
        if "Qwen2" in type(mod).__name__:  # HuatuoGPT-Vision
            from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv
        else:
            from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, repeat_kv
        pos = kwargs.get("position_ids")
        B, T, _ = h.shape
        nh, nkv, hd = mod.num_heads, mod.num_key_value_heads, mod.head_dim
        q = mod.q_proj(h).view(B, T, nh, hd).transpose(1, 2)
        k = mod.k_proj(h).view(B, T, nkv, hd).transpose(1, 2)
        cos, sin = mod.rotary_emb(k, seq_len=T)
        if pos is None:
            pos = torch.arange(T, device=h.device)[None].expand(B, -1)
        q, k = apply_rotary_pos_emb(q, k, cos, sin, pos)
        k = repeat_kv(k, nh // nkv)
        att = []
        for r, row in enumerate(self.rows):
            if row is None:
                att.append(None); continue
            s, n, ne = row
            # MedAlign-faithful: queries = question tokens after the image up to the end of the prompt ("ASSISTANT:"),
            # head- and query-averaged attention mass on the 576 visual tokens, NOT renormalised (KL then also raises
            # the total visual attention mass), exactly as AttnWrapper.get_attention_map_loss.
            qs = q[r, :, s + N_VIS:ne]  # [nh, Tq, hd]
            logits = (qs.float() @ k[r, :, :ne].float().transpose(-1, -2)) / math.sqrt(hd)  # [nh, Tq, ne]
            tq = torch.arange(s + N_VIS, ne, device=h.device)[:, None]
            causal = torch.arange(ne, device=h.device)[None] > tq
            logits = logits.masked_fill(causal[None], float("-inf"))
            p = logits.softmax(-1)[..., s:s + N_VIS]  # attention to visual tokens
            att.append(p.mean(0).mean(0))  # [576], sums to the visual attention mass (< 1)
        self.att = att
        return None

    # ---------------------------------------------------------------- losses
    def expert_targets(self, imgs):
        with torch.no_grad():
            f, a = self.expert(imgs.to("cuda", torch.float16))
        return f, a

    def losses(self, exp_feats, exp_attn, w_region=None):
        lv, la, n = 0.0, 0.0, 0
        for r in range(len(self.rows)):
            if self.rows[r] is None or self.vis is None or self.vis[r] is None:
                continue
            Sx = cos_sim_matrix(self.vis[r])
            Se = cos_sim_matrix(exp_feats[r])
            d = (Se - Sx) ** 2
            if w_region is not None:  # search-weighted recognition alignment
                w = w_region[r]
                d = d * (w[:, None] + w[None, :]) * (N_VIS / 2)
            lv = lv + d.mean()
            if self.att is not None and self.att[r] is not None:
                ea = exp_attn[r].float()
                la = la + (ea * (ea.clamp_min(1e-12).log() - self.att[r].clamp_min(1e-12).log())).sum()
            n += 1
        n = max(n, 1)
        return lv / n, la / n


def region_removed(imgs, exp_attn, frac=0.15):
    """counterfactual image with the expert-salient region removed (set to the normalised mean colour = 0)."""
    B = imgs.shape[0]
    k = max(1, int(frac * N_VIS))
    top = exp_attn.topk(k, dim=-1).indices  # [B, k]
    mask = torch.zeros(B, N_VIS, device=imgs.device)
    mask.scatter_(1, top.to(imgs.device), 1.0)
    mask = mask.view(B, 1, 24, 24)
    mask = F.interpolate(mask, size=imgs.shape[-2:], mode="nearest")
    return imgs * (1 - mask.to(imgs.dtype))


def control_removed(imgs, exp_attn, frac=0.15, generator=None):
    """counterfactual with an equal-size RANDOM region removed, disjoint from the expert-salient region."""
    B = imgs.shape[0]
    k = max(1, int(frac * N_VIS))
    top = exp_attn.topk(k, dim=-1).indices
    mask = torch.zeros(B, N_VIS, device=imgs.device)
    for b in range(B):
        allowed = torch.ones(N_VIS, dtype=torch.bool, device=imgs.device)
        allowed[top[b].to(imgs.device)] = False
        idx = allowed.nonzero().squeeze(1)
        pick = idx[torch.randperm(len(idx), generator=generator, device="cpu")[:k].to(idx.device)]
        mask[b, pick] = 1.0
    mask = F.interpolate(mask.view(B, 1, 24, 24), size=imgs.shape[-2:], mode="nearest")
    return imgs * (1 - mask.to(imgs.dtype))


def mirror_removed(imgs, exp_attn, frac=0.15, generator=None):
    """control region = horizontal mirror of the expert-salient region (spatially matched control: same size, same
    rows, opposite side), excluding patches that overlap the salient region; topped up at random if needed."""
    B = imgs.shape[0]
    k = max(1, int(frac * N_VIS))
    top = exp_attn.topk(k, dim=-1).indices.cpu()
    mask = torch.zeros(B, N_VIS)
    for b in range(B):
        rel = set(top[b].tolist())
        mir = [(i // 24) * 24 + (23 - i % 24) for i in top[b].tolist()]
        pick = [m for m in dict.fromkeys(mir) if m not in rel]
        if len(pick) < k:
            rest = [i for i in range(N_VIS) if i not in rel and i not in set(pick)]
            perm = torch.randperm(len(rest), generator=generator)[:k - len(pick)].tolist()
            pick += [rest[j] for j in perm]
        mask[b, pick[:k]] = 1.0
    mask = F.interpolate(mask.view(B, 1, 24, 24).to(imgs.device), size=imgs.shape[-2:], mode="nearest")
    return imgs * (1 - mask.to(imgs.dtype))


def era_loss(h0, h_rel, h_ctrl, z0, z_rel, z_ctrl, eps=1e-6, rho_t_const=None):
    """Evidence-Response Alignment: the student's decision state must respond to evidence removal in the same
    relevant-vs-control proportion as the expert's representation.  rho = d_rel / (d_rel + d_ctrl)."""
    losses, rs, rt = [], [], []
    for a0, ar, ac, b0, br, bc in zip(h0, h_rel, h_ctrl, z0, z_rel, z_ctrl):
        if a0 is None or ar is None or ac is None:
            continue
        n0 = a0.float().norm() + eps
        ds_r, ds_c = (a0.float() - ar.float()).norm() / n0, (a0.float() - ac.float()).norm() / n0
        m0 = b0.float().norm() + eps
        dt_r, dt_c = (b0.float() - br.float()).norm() / m0, (b0.float() - bc.float()).norm() / m0
        rho_s = ds_r / (ds_r + ds_c + eps)
        rho_t = (dt_r / (dt_r + dt_c + eps)).detach()
        if rho_t_const is not None:  # control: constant target instead of the per-image expert response
            rho_t = torch.full_like(rho_t, rho_t_const)
        losses.append((rho_s - rho_t) ** 2)
        rs.append(float(rho_s)); rt.append(float(rho_t))
    if not losses:
        return None, None, None
    return torch.stack(losses).mean(), sum(rs) / len(rs), sum(rt) / len(rt)
