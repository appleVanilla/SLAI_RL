"""Umbrella-gated REALISED reports (Codex round-6 must-fix: evaluate the guaranteed pipeline at report level).
Same protocol as test_umbrella.py: 50 random halvings of the test split; tau is calibrated on the normal studies of one
half (delta = 0.05, nested_umbrella.umbrella_k) and the other half is evaluated. A study whose alarm score
m(s) = max_f z_f(s) - t does not exceed max(tau, 0) gets the realisation of the all-zero decision vector (the realiser is
deterministic in (study, decisions): arb_real.Env, v2, repair 2 -- the same Env that wrote real_<tag>_sample_r2v2);
every other study keeps its saved base realisation. Reports are CheXbert-labelled exactly as boot.py does, and scored
with boot.metrics (MF1-14, mF1-5, sensitivity, FA) plus false findings per abnormal study, on the evaluation half, for
base, gated, and MedAlign (same half). Seeds 0-2 (the realised seeds). Writes runs/rl/arb/gate_reports.json.
Usage: python gate_reports.py [--alpha 0.15]
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from arb_rl import A, D, F13, load_split
from diag_theory import load, logits
from nested_umbrella import umbrella_k
from arb_real import Env, load_samples
from report_reward import CheXbert, LABELS
from boot import metrics

ap = argparse.ArgumentParser()
ap.add_argument('--alpha', type=float, default=0.15)
ap.add_argument('--R', type=int, default=50)
ap.add_argument('--B', type=int, default=2000, help='two-level paired bootstrap draws')
ap.add_argument('--est', action='store_true', help='estimator families on pc inputs (PREREG_ESTIMATORS.md H4) -> gate_reports_est_a<alpha>.json')
a = ap.parse_args()
al = a.alpha
FAM = {'NP-RL pc': f'g_inpc_a{al}_s{{s}}', 'plug-in pc': f'g_np2pc_n0.05_a{al}_s{{s}}',
       'sup_np pc': f'g_supnp_inpc_a{al}_s{{s}}', 'C-GRPO nu0.2': f'g_cgrpo_n0.2_a{al}_s{{s}}'}
if a.est:
    FAM = {'NP-RL pc': f'g_inpc_a{al}_s{{s}}', 'RLOO pc': f'g_rloopc_a{al}_s{{s}}', 'exact pc': f'g_exactpc_a{al}_s{{s}}',
           'A2C pc': f'g_a2cpc_a{al}_s{{s}}', 'PPO pc': f'g_ppopc_a{al}_s{{s}}', 'plug-in pc': f'g_np2pc_n0.05_a{al}_s{{s}}'}
MEDALIGN = f"/mnt/afs/260010240/medhallu/runs/p/llava_{os.environ.get('MH_DATA', 'iuxray-report')}/medalign/final_greedy.preds.jsonl"

te = load_split()['test']
ids = list(te['ids'])
n = len(ids)
cx = CheXbert(device='cuda' if torch.cuda.is_available() else 'cpu')
lab = lambda T: np.array([[l in s for l in LABELS] for s in cx.label(T, bs=128)])
ref = {x['id']: x['answer'] for x in json.load(open(f'{D}/test.json'))}
Y = lab([ref[i] for i in ids])
j13 = [LABELS.index(f) for f in F13]


def read(fn):
    pr = {json.loads(l)['question_id']: json.loads(l)['text'] for l in open(fn)}
    return [pr[i] for i in ids]


def score(P, ev):
    m = {k: float(v[0]) for k, v in metrics(P[ev][None], Y[ev][None]).items()}
    y, p = Y[ev][:, j13], P[ev][:, j13]
    abn = y.any(1)
    m['FP_per_abn'] = float((p & ~y)[abn].sum(1).mean())
    return m


env = Env(te, load_samples('test'), cx, repair=2, v2=True, min_n=1)
zero = tuple([0] * 13)
keys0 = [(k, zero) for k in range(n)]
env.run(keys0)
L0 = lab([env.cache[key][1] for key in keys0])
LM = lab(read(MEDALIGN))
print('zero-decision realisations labelled; any finding in', int(L0[:, j13].any(1).sum()), 'of', n, flush=True)
abn_all = Y[:, j13].any(1)
silent_medalign = float((~LM[:, j13].any(1))[abn_all].mean())
print('MedAlign final_greedy: abnormal studies asserting none of the 13 findings: %.4f (%d of %d)' % (silent_medalign, int((~LM[:, j13].any(1))[abn_all].sum()), int(abn_all.sum())), flush=True)
GATED = {}  # (fam, seed, r) -> gated label matrix; for the paired bootstrap

res = {'alpha': al, 'R': a.R, 'families': {}, 'medalign_silent_abnormal': silent_medalign}
for fam, pat in FAM.items():
    rows = []
    for s in range(3):
        tag = pat.format(s=s)
        fn = f'{A}/real_{tag}_sample_r2v2.preds.jsonl'
        if not (os.path.exists(fn) and os.path.exists(f'{A}/arb_{tag}.pt')):
            print('skip', tag, flush=True)
            continue
        P = lab(read(fn))
        net, cfg = load(tag)
        z = logits(net, te)
        t = cfg.get('gate_logit', cfg.get('thr_logit', 0.0))
        msc = (z.max(-1).values - t).numpy()
        for r in range(a.R):
            cal = np.random.default_rng(1000 + r).permutation(n) < n // 2  # identical halvings to test_umbrella.py
            sc = np.sort(msc[cal & te['N'].numpy()])
            k = umbrella_k(len(sc), al)
            tau = float(sc[k - 1]) if k else float('inf')
            keep = msc > max(tau, 0.0)
            G = np.where(keep[:, None], P, L0)
            ev = ~cal
            GATED[(fam, s, r)] = (G, ~cal)
            rows.append({'seed': s, 'r': r, 'tau': tau, 'base': score(P, ev), 'gated': score(G, ev), 'medalign': score(LM, ev)})
    if not rows:
        continue
    out = {'n_seeds': len({x['seed'] for x in rows}), 'n_runs': len(rows)}
    for w in ['base', 'gated', 'medalign']:
        for k in rows[0][w]:
            v = np.array([x[w][k] for x in rows])
            out[f'{w}_{k}'] = [round(float(v.mean()), 2), round(float(v.std()), 2)]
    for k in rows[0]['gated']:
        d = np.array([x['gated'][k] - x['medalign'][k] for x in rows])
        out[f'gated_minus_medalign_{k}'] = [round(float(d.mean()), 2), round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)]
    out['gated_FA_violation_pct'] = round(100 * float(np.mean([x['gated']['normal_FA'] > 100 * al for x in rows])), 1)
    out['base_FA_violation_pct'] = round(100 * float(np.mean([x['base']['normal_FA'] > 100 * al for x in rows])), 1)
    res['families'][fam] = out
    print(fam, json.dumps(out), flush=True)
def paired(fa, fb, B, seed=0):
    """two-level paired bootstrap: draw a (seed, halving) evaluation uniformly, then resample its evaluation-half studies
    with replacement; difference of gated metrics fa - fb on the same resample (fb may be 'MedAlign')."""
    keys = [k for k in GATED if k[0] == fa and (fb == 'MedAlign' or (fb, k[1], k[2]) in GATED)]
    if not keys:
        return None
    rng = np.random.default_rng(seed)
    D = {}
    for _ in range(B):
        k = keys[rng.integers(len(keys))]
        Ga, ev = GATED[k]
        Gb = LM if fb == 'MedAlign' else GATED[(fb, k[1], k[2])][0]
        idx = np.flatnonzero(ev)
        idx = idx[rng.integers(0, len(idx), len(idx))]
        ma, mb = score_idx(Ga, idx), score_idx(Gb, idx)
        for m in ma:
            D.setdefault(m, []).append(ma[m] - mb[m])
    return {m: [round(float(np.mean(v)), 2), round(float(np.percentile(v, 2.5)), 2), round(float(np.percentile(v, 97.5)), 2)] for m, v in D.items()}


def score_idx(P, idx):
    m = {k: float(v[0]) for k, v in metrics(P[idx][None], Y[idx][None]).items()}
    y, p = Y[idx][:, j13], P[idx][:, j13]
    abn = y.any(1)
    m['FP_per_abn'] = float((p & ~y)[abn].sum(1).mean())
    return m


res['paired'] = {}
PAIRS = [('NP-RL pc', 'plug-in pc'), ('NP-RL pc', 'sup_np pc'), ('NP-RL pc', 'MedAlign'), ('plug-in pc', 'MedAlign')]
if a.est:
    PAIRS = [(e, 'MedAlign') for e in FAM] + [(e, 'NP-RL pc') for e in FAM if e != 'NP-RL pc'] + [(e, 'plug-in pc') for e in FAM if e not in ('NP-RL pc', 'plug-in pc')]
for fa, fb in PAIRS:
    out = paired(fa, fb, a.B)
    if out:
        res['paired'][f'{fa} - {fb} (gated)'] = out
        print('PAIRED', fa, '-', fb, json.dumps(out), flush=True)
OUT = f'{A}/gate_reports_est_a{al}.json' if a.est else f'{A}/gate_reports_a{al}.json'
json.dump(res, open(OUT, 'w'), indent=1)
print('wrote', OUT, flush=True)
