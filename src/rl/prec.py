"""Precision-side diagnostics of saved arbiters (label space, test split): what the sensitivity gain costs in
fabricated findings. For every arbiter family (seeds pooled) report abnormal sensitivity, normal FA, finding-level
precision, fabricated (FP) and omitted (FN) findings per study, split by abnormal / normal studies, and micro/macro F1.
Usage: python prec.py [regex ...]      -> prints a table, writes runs/rl/arb/prec.json
"""
import os, sys, re, json, glob, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from arb_rl import A, op
from realize import decisions


def stats(a, Y, N):
    ab = Y.sum(-1) > 0
    tp, fp, fn = (a * Y), (a * (1 - Y)), ((1 - a) * Y)
    o = op(a, Y, N)
    o.update({
        'prec': round(100 * tp.sum().item() / max(1.0, a.sum().item()), 2),
        'prec_abn': round(100 * tp[ab].sum().item() / max(1.0, a[ab].sum().item()), 2),
        'fp_per_study': round(fp.sum(-1).float().mean().item(), 3),
        'fp_per_abn': round(fp[ab].sum(-1).float().mean().item(), 3),
        'fp_per_normal': round(fp[N].sum(-1).float().mean().item(), 3),
        'fn_per_abn': round(fn[ab].sum(-1).float().mean().item(), 3),
        'tp_per_abn': round(tp[ab].sum(-1).float().mean().item(), 3),
        'microF1': round(100 * 2 * tp.sum().item() / max(1.0, (2 * tp.sum() + fp.sum() + fn.sum()).item()), 2),
    })
    return o


if __name__ == '__main__':
    pats = sys.argv[1:] or [r'.*']
    tags = sorted(os.path.basename(f)[4:-5] for f in glob.glob(f'{A}/arb_g_*.json'))
    tags = [t for t in tags if any(re.fullmatch(p + r'_s\d+', t) for p in pats) and os.path.exists(f'{A}/arb_{t}.pt')]
    fam = collections.defaultdict(list)
    out = {}
    for t in tags:
        S, a = decisions(t)
        if 'draft' not in out:
            out['draft'] = stats(S['D'].float(), S['Y'], S['N'])
        out[t] = stats(a, S['Y'], S['N'])
        fam[re.sub(r'_s\d+$', '', t)].append(out[t])
    keys = ['abn_sens', 'normal_FA', 'prec', 'prec_abn', 'tp_per_abn', 'fp_per_abn', 'fp_per_normal', 'fn_per_abn',
            'microF1', 'macroF1_label']
    print(f"{'family':28s} n " + ' '.join(f'{k[:11]:>11s}' for k in keys))
    print(f"{'MedAlign draft':28s} 1 " + ' '.join(f"{out['draft'][k]:11.3f}" for k in keys))
    summ = {}
    for f, L in sorted(fam.items()):
        m = {k: float(np.mean([x[k] for x in L])) for k in keys}
        summ[f] = m
        print(f'{f:28s} {len(L)} ' + ' '.join(f'{m[k]:11.3f}' for k in keys))
    old = json.load(open(f'{A}/prec.json')) if os.path.exists(f'{A}/prec.json') else {}
    old.update({'runs': {**old.get('runs', {}), **out}, 'families': {**old.get('families', {}), **summ}})
    json.dump(old, open(f'{A}/prec.json', 'w'), indent=1)
