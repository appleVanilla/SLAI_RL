"""Paired study-level bootstrap for the CheXbert clinical metrics and the operating point (IU-Xray test, n = 590).

Every system's test reports are CheXbert-labelled ('rrg' mode, the same weights as the official f1chexbert metric);
studies are resampled with replacement (B draws), jointly for all systems and seeds, so each CI is for a seed-averaged
metric and each difference is paired. Reports: point estimate (seed mean), 95% percentile CI, and for every system the
paired difference vs the baseline (default MedAlign greedy) and vs a comparator group.

Usage: python boot.py --sys "NAME=glob" [--sys ...] [--base NAME] [--cmp NAME] [--B 2000] --out boot.json
   each glob is a set of preds.jsonl files (one per seed) under runs/rl/arb or an absolute path.
"""
import os, sys, json, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from report_reward import CheXbert, LABELS
from arb_rl import A, D, F13, NF

FIVE = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Pleural Effusion']


def f1s(P, Y, cols):
    """P, Y: [B, n, L] bool arrays (bootstrap draws). returns micro-F1, macro-F1 [B] over the given label columns."""
    P, Y = P[..., cols], Y[..., cols]
    tp = (P & Y).sum(1); fp = (P & ~Y).sum(1); fn = (~P & Y).sum(1)  # [B, L]
    micro = 2 * tp.sum(-1) / np.maximum(2 * tp.sum(-1) + fp.sum(-1) + fn.sum(-1), 1)
    macro = (2 * tp / np.maximum(2 * tp + fp + fn, 1)).mean(-1)
    return 100 * micro, 100 * macro


def opmetrics(P, Y):
    """abnormal-study sensitivity and normal-study false alarm over the 13 findings. P, Y: [B, n, 14]."""
    j13 = [LABELS.index(f) for f in F13]
    p, y = P[..., j13], Y[..., j13]
    npos = y.sum(-1)
    ab = npos > 0
    sens = np.where(ab, (p & y).sum(-1) / np.maximum(npos, 1), 0).sum(1) / np.maximum(ab.sum(1), 1)
    normal = Y[..., LABELS.index(NF)] & ~ab
    fa = (normal & (p.sum(-1) > 0)).sum(1) / np.maximum(normal.sum(1), 1)
    return 100 * sens, 100 * fa


def metrics(P, Y):
    j14 = list(range(len(LABELS)))
    j5 = [LABELS.index(f) for f in FIVE]
    m14, M14 = f1s(P, Y, j14)
    m5, M5 = f1s(P, Y, j5)
    se, fa = opmetrics(P, Y)
    return {'mF1-14': m14, 'MF1-14': M14, 'mF1-5': m5, 'MF1-5': M5, 'abn_sens': se, 'normal_FA': fa}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sys', action='append', required=True)
    ap.add_argument('--base', default='')
    ap.add_argument('--cmp', default='')
    ap.add_argument('--B', type=int, default=2000)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed_boot', type=int, default=0, help='1 = two-level bootstrap: each draw also resamples every system''s seeds with replacement (seed variance enters the CI; seeds are unpaired across systems)')
    ap.add_argument('--labeller', default='chexbert', choices=['chexbert', 'lex'], help='lex = lexical NegEx-style labeller (lexlab.py), independent of CheXbert; No Finding = no positive finding')
    ap.add_argument('--ref_labels', default='report', choices=['report', 'rad'],
                    help='rad = radiologist labels of the MIMIC-CXR-JPG 2.1.0 test set (record field rad_labels) as the reference '
                         'labels instead of the labeller applied to the reference report; positive iff 1.0 (uncertain = negative), '
                         'No Finding iff none of the 13 findings is positive')
    a = ap.parse_args()
    items = json.load(open(f'{D}/test.json'))
    ref = {x['id']: x['answer'] for x in items}
    if a.ref_labels == 'rad':
        ref = {x['id']: x['answer'] for x in items if 'rad_labels' in x}
    ids = sorted(ref)
    if a.labeller == 'lex':
        import lexlab
        lab = lambda T: np.array([[(l in r) if l != NF else not (r & set(F13)) for l in LABELS] for r in map(lexlab.report_labels, T)])
    else:
        cx = CheXbert(device='cuda' if torch.cuda.is_available() else 'cpu')
        lab = lambda T: np.array([[l in s for l in LABELS] for s in cx.label(T, bs=128)])
    if a.ref_labels == 'rad':
        RADN = {'Lung Opacity': 'Airspace Opacity'}  # radiologist csv column names
        rl = {x['id']: x['rad_labels'] for x in items if 'rad_labels' in x}
        pos = lambda i, l: str(rl[i].get(RADN.get(l, l), '')).strip() in ('1', '1.0')
        Y = np.array([[pos(i, l) for l in LABELS] for i in ids])
        j13 = [LABELS.index(f) for f in F13]
        Y[:, LABELS.index(NF)] = ~Y[:, j13].any(1)
        print('radiologist reference labels:', len(ids), 'studies,', int(Y[:, LABELS.index(NF)].sum()), 'normal', flush=True)
    else:
        Y = lab([ref[i] for i in ids])
    systems = {}
    for spec in a.sys:
        name, pat = spec.split('=', 1)
        fs = sorted({f for p in pat.split('|') for f in glob.glob(p if p.startswith('/') else f'{A}/{p}')})  # '|' = union of globs
        assert fs, f'no files for {spec}'
        Ps = []
        for fn in fs:
            pr = {json.loads(l)['question_id']: json.loads(l)['text'] for l in open(fn)}
            assert set(pr) >= set(ids), f'{fn} misses studies'
            Ps.append(lab([pr[i] for i in ids]))
        systems[name] = (fs, np.stack(Ps))  # [S, n, 14]
        print(name, len(fs), 'files', flush=True)
    rng = np.random.default_rng(0)
    n = len(ids)
    draws = np.concatenate([np.arange(n)[None], rng.integers(0, n, (a.B, n))])  # row 0 = the full test set
    Yb = Y[draws]
    vals, per_seed = {}, {}
    for name, (fs, P) in systems.items():
        Ms = [metrics(P[s][draws], Yb) for s in range(P.shape[0])]  # per seed: {metric: [B+1]}
        per_seed[name] = {k: [round(float(m[k][0]), 2) for m in Ms] for k in Ms[0]}
        S = len(Ms)
        if a.seed_boot and S > 1:  # draw b uses a seed multiset resampled with replacement (row 0: all seeds)
            pick = np.concatenate([np.arange(S)[None], rng.integers(0, S, (a.B, S))])  # [B+1, S]
            vals[name] = {k: np.stack([m[k] for m in Ms])[pick, np.arange(a.B + 1)[:, None]].mean(1) for k in Ms[0]}
        else:
            vals[name] = {k: sum(m[k] for m in Ms) / S for k in Ms[0]}  # seed mean, per draw
    out = {'n': n, 'B': a.B, 'seed_boot': a.seed_boot, 'systems': {}}
    for name, v in vals.items():
        row = {'files': systems[name][0], 'per_seed': per_seed[name]}
        for k, x in v.items():
            row[k] = [round(float(x[0]), 2), round(float(np.percentile(x[1:], 2.5)), 2), round(float(np.percentile(x[1:], 97.5)), 2)]
            for ref_name, tag in [(a.base, 'vs_base'), (a.cmp, 'vs_cmp')]:
                if ref_name and ref_name != name:
                    d = x - vals[ref_name][k]
                    row.setdefault(tag, {})[k] = [round(float(d[0]), 2), round(float(np.percentile(d[1:], 2.5)), 2),
                                                  round(float(np.percentile(d[1:], 97.5)), 2),
                                                  round(float((d[1:] <= 0).mean()), 4),  # one-sided p (diff <= 0)
                                                  round(float(min(1.0, 2 * min((d[1:] <= 0).mean(), (d[1:] >= 0).mean()))), 4)]  # two-sided p
        out['systems'][name] = row
        print(name, {k: row[k] for k in ['mF1-14', 'MF1-14', 'mF1-5', 'MF1-5', 'abn_sens', 'normal_FA']}, flush=True)
        for tag in ['vs_base', 'vs_cmp']:
            if tag in row:
                print('   ', tag, row[tag], flush=True)
    json.dump(out, open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
