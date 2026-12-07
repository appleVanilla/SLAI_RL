"""Cosine similarity between LoRA weight deltas (B @ A * alpha / r), summed over all adapted matrices.
Inner products use <B1 A1, B2 A2>_F = sum((B1^T B2) * (A1 A2^T)), so no full delta matrix is materialised.
Usage: python delta_cos.py dirA dirB [dirC ...]"""
import sys, json, os, itertools
import torch
from safetensors.torch import load_file


def factors(d):
    cfg = json.load(open(os.path.join(d, 'adapter_config.json')))
    sc = cfg['lora_alpha'] / cfg['r']
    sd = load_file(os.path.join(d, 'adapter_model.safetensors'))
    return {k.replace('.lora_A.weight', ''): (sd[k.replace('lora_A', 'lora_B')].float() * sc, sd[k].float())
            for k in sd if 'lora_A' in k}


def ip(F, G, keys):
    return sum(((F[k][0].T @ G[k][0]) * (F[k][1] @ G[k][1].T)).sum().item() for k in keys)


D = [factors(d) for d in sys.argv[1:]]
names = [os.path.basename(d.rstrip('/')) for d in sys.argv[1:]]
keys = set.intersection(*[set(x) for x in D])
norm = [ip(x, x, keys) ** 0.5 for x in D]
print('norms', {n: round(v, 4) for n, v in zip(names, norm)})
for i, j in itertools.combinations(range(len(D)), 2):
    print(f'cos({names[i]}, {names[j]}) = {ip(D[i], D[j], keys) / (norm[i] * norm[j]):.4f}')