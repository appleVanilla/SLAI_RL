"""Frozen expert medical CLIP vision tower (UniMed-CLIP ViT-L/14-336, QuickGELU, OpenAI-CLIP layout).

Matches MedAlign's extraction (Distill_data_unimed_L notebooks):
  * patch features  = output of the LAST transformer block, patch tokens 1: (pre ln_post), [B, 576, 1024]
  * attention target = last block, head-averaged attention of [CLS] -> patches, renormalised, [B, 576]
Input: CLIP-normalised 336x336 tensors (LLaVA-Med's own `process_images` output, pad-to-square), so the 24x24
expert grid is geometrically aligned with LLaVA-Med's 576 visual tokens (no centre-crop / interpolation mismatch).
Weights: visual.safetensors exported from the UniMed checkpoint with a safe (weights_only) loader.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

UNIMED_L = "/mnt/afs/260010240/medhallu/models/unimed-clip-L/visual.safetensors"


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, h)
        self.ln_2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential()
        self.mlp.add_module("c_fc", nn.Linear(d, 4 * d))
        self.mlp.add_module("gelu", QuickGELU())
        self.mlp.add_module("c_proj", nn.Linear(4 * d, d))
        self.h = h

    def forward(self, x, need_attn=False):  # x: [T, B, d]
        y = self.ln_1(x)
        out, w = self.attn(y, y, y, need_weights=need_attn, average_attn_weights=True)
        x = x + out
        x = x + self.mlp(self.ln_2(x))
        return x, w


class ExpertViT(nn.Module):
    def __init__(self, width=1024, layers=24, heads=16, patch=14, image=336):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, patch, patch, bias=False)
        self.class_embedding = nn.Parameter(torch.zeros(width))
        self.positional_embedding = nn.Parameter(torch.zeros((image // patch) ** 2 + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList([Block(width, heads) for _ in range(layers)])

    @torch.no_grad()
    def forward(self, x):
        """returns patch features [B,576,d] (last block, pre ln_post) and CLS->patch attention [B,576]."""
        x = self.conv1(x)  # [B, d, 24, 24]
        x = x.flatten(2).transpose(1, 2)  # [B, 576, d]
        cls = self.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
        x = torch.cat([cls, x], 1) + self.positional_embedding.to(x.dtype)
        x = self.ln_pre(x).transpose(0, 1)  # [T, B, d]
        n = len(self.transformer.resblocks)
        attn = None
        for i, blk in enumerate(self.transformer.resblocks):
            x, w = blk(x, need_attn=(i == n - 1))
            if w is not None:
                attn = w  # [B, T, T] head-averaged
        x = x.transpose(0, 1)
        feats = x[:, 1:]
        a = attn[:, 0, 1:]
        a = a / a.sum(-1, keepdim=True).clamp_min(1e-12)
        return feats, a


def load_expert(path=UNIMED_L, device="cuda", dtype=torch.float16):
    m = ExpertViT()
    sd = {k[len("visual."):]: v for k, v in load_file(path).items() if k.startswith("visual.")}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith(("ln_post", "proj"))]
    unexpected = [k for k in unexpected if not k.startswith(("ln_post", "proj"))]
    assert not missing and not unexpected, (missing[:5], unexpected[:5])
    return m.to(device=device, dtype=dtype).eval().requires_grad_(False)


def cos_sim_matrix(f):
    f = F.normalize(f.float(), dim=-1)
    return f @ f.transpose(-1, -2)
