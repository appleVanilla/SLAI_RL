"""Cross-fitted umbrella calibration at report level (review round 2: use every normal study in the FPR test).
For each seed (0-2) and each of the R random halvings of test_umbrella.py / gate_reports.py, tau_A is calibrated on the
normal studies of half A and gates half B, and tau_B is calibrated on half B and gates half A, so every test study is
gated by a threshold that never saw it. A gated study gets the realisation of the all-zero decision vector (same Env as
gate_reports.py). Reports are CheXbert-labelled as in boot.py and scored on all test studies against MedAlign, LoRA and
the draft (fixed systems). Paired bootstrap: draw a (seed, halving) uniformly, resample all studies with replacement.
Also: net CheXbert errors per abnormal study (missed + false findings), per-finding sensitivity / PPV.
Writes runs/rl/arb/gate_crossfit_a<alpha>.json.  Usage: python gate_crossfit.py [--alpha 0.15] [--fam NP-RL ...]"""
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
ap.add_argument('--B', type=int, default=2000)
ap.add_argument('--fam', nargs='*', default=None)
a = ap.parse_args()
al = a.alpha
FAM = {'NP-RL': f'g_inpc_a{al}_s{{s}}', 'RLOO': f'g_rloopc_a{al}_s{{s}}', 'plug-in': f'g_np2pc_n0.05_a{al}_s{{s}}',
       'NP-RL nu0.1': f'g_inpc_n0.1_a{al}_s{{s}}', 'NP-RL nu0.2': f'g_inpc_n0.2_a{al}_s{{s}}',
       'NP-RL nu0.5': f'g_inpc_n0.5_a{al}_s{{s}}'}
if a.fam:
    FAM = {k: v for k, v in FAM.items() if k in a.fam}
P0 = '/mnt/afs/260010240/medhallu/runs/p/llava_' + os.environ.get('MH_DATA', 'iuxray-report')  # dataset switch
FIXED = {'MedAlign': f'{P0}/medalign/final_greedy.preds.jsonl', 'LoRA': f'{P0}/lora/final_greedy.preds.jsonl',
         'Draft': f'{A}/llava_draft.preds.jsonl'}

te = load_split()['test']
ids = list(te['ids'])
n = len(ids)
N = te['N'].numpy()
cx = CheXbert(device='cuda' if torch.cuda.is_available() else 'cpu')
lab = lambda T: np.array([[l in s for l in LABELS] for s in cx.label(T, bs=128)])
ref = {x['id']: x['answer'] for x in json.load(open(f'{D}/test.json'))}
Y = lab([ref[i] for i in ids])
j13 = [LABELS.index(f) for f in F13]


def read(fn):
    pr = {json.loads(l)['question_id']: json.loads(l)['text'] for l in open(fn)}
    return [pr[i] for i in ids]


def score_idx(P, idx):
    m = {k: float(v[0]) for k, v in metrics(P[idx][None], Y[idx][None]).items()}
    y, p = Y[idx][:, j13], P[idx][:, j13]
    abn = y.any(1)
    m['FP_per_abn'] = float((p & ~y)[abn].sum(1).mean())
    m['FN_per_abn'] = float((~p & y)[abn].sum(1).mean())
    m['TP_per_abn'] = float((p & y)[abn].sum(1).mean())
    m['err_per_abn'] = m['FP_per_abn'] + m['FN_per_abn']
    return m


def per_finding(P):
    y, p = Y[:, j13], P[:, j13]
    tp, fp, fn = (p & y).sum(0), (p & ~y).sum(0), (~p & y).sum(0)
    return {'tp': tp.tolist(), 'fp': fp.tolist(), 'fn': fn.tolist()}


env = Env(te, load_samples('test'), cx, repair=2, v2=True, min_n=1)
zero = tuple([0] * 13)
keys0 = [(k, zero) for k in range(n)]
env.run(keys0)
T0 = [env.cache[key][1] for key in keys0]
L0 = lab(T0)
XO = f'{A}/gtext'
os.makedirs(XO, exist_ok=True)


def write(fn, texts):
    with open(fn, 'w') as f:
        for i, t in zip(ids, texts):
            f.write(json.dumps({'question_id': i, 'text': t}) + '\n')
FX = {k: lab(read(v)) for k, v in FIXED.items() if os.path.exists(v)}
allidx = np.arange(n)
res = {'alpha': al, 'R': a.R, 'n': n, 'n_normal': int(N.sum()), 'n_abnormal': int(Y[:, j13].any(1).sum()),
       'fixed': {k: score_idx(v, allidx) for k, v in FX.items()}, 'fixed_per_finding': {k: per_finding(v) for k, v in FX.items()},
       'families': {}, 'paired': {}, 'findings': F13}
print('fixed', json.dumps(res['fixed']), flush=True)
GATED = {}
for fam, pat in FAM.items():
    rows, pf = [], []
    for s in range(3):
        tag = pat.format(s=s)
        fn = f'{A}/real_{tag}_sample_r2v2.preds.jsonl'
        if not (os.path.exists(fn) and os.path.exists(f'{A}/arb_{tag}.pt')):
            print('skip', tag, flush=True)
            continue
        PT = read(fn)
        P = lab(PT)
        net, cfg = load(tag)
        z = logits(net, te)
        t = cfg.get('gate_logit', cfg.get('thr_logit', 0.0))
        msc = (z.max(-1).values - t).numpy()
        for r in range(a.R):
            cal = np.random.default_rng(1000 + r).permutation(n) < n // 2  # identical halvings to gate_reports.py
            keep = np.zeros(n, bool)
            for fit, ev in [(cal, ~cal), (~cal, cal)]:
                sc = np.sort(msc[fit & N])
                k = umbrella_k(len(sc), al)
                tau = float(sc[k - 1]) if k else float('inf')
                keep[ev] = msc[ev] > max(tau, 0.0)
            G = np.where(keep[:, None], P, L0)
            GATED[(fam, s, r)] = G
            rows.append({'seed': s, 'r': r, 'base': score_idx(P, allidx) if r == 0 else None, 'gated': score_idx(G, allidx)})
            if r < 5:
                pf.append(per_finding(G))
                if fam == 'NP-RL':  # cross-fitted report text on the full test split, for the anchor metrics
                    write(f'{XO}/xfit_{tag}_r{r}.preds.jsonl', [p if kp else t0 for p, t0, kp in zip(PT, T0, keep)])
    if not rows:
        continue
    out = {'n_seeds': len({x['seed'] for x in rows}), 'n_runs': len(rows)}
    for k in rows[0]['gated']:
        v = np.array([x['gated'][k] for x in rows])
        out[f'gated_{k}'] = [round(float(v.mean()), 3), round(float(v.std()), 3)]
        b = np.array([x['base'][k] for x in rows if x['base']])
        out[f'base_{k}'] = round(float(b.mean()), 3)
    out['gated_FA_above_alpha_pct'] = round(100 * float(np.mean([x['gated']['normal_FA'] > 100 * al for x in rows])), 1)
    out['per_finding'] = {kk: np.mean([p[kk] for p in pf], 0).round(2).tolist() for kk in ['tp', 'fp', 'fn']}
    res['families'][fam] = out
    print(fam, json.dumps({k: v for k, v in out.items() if k != 'per_finding'}), flush=True)


def paired(fa, fb, B, seed=0):
    keys = [k for k in GATED if k[0] == fa and (fb in FX or (fb, k[1], k[2]) in GATED)]
    if not keys:
        return None
    rng = np.random.default_rng(seed)
    Dd = {}
    for _ in range(B):
        k = keys[rng.integers(len(keys))]
        Ga = GATED[k]
        Gb = FX[fb] if fb in FX else GATED[(fb, k[1], k[2])]
        idx = rng.integers(0, n, n)
        ma, mb = score_idx(Ga, idx), score_idx(Gb, idx)
        for m in ma:
            Dd.setdefault(m, []).append(ma[m] - mb[m])
    return {m: [round(float(np.mean(v)), 3), round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3),
                round(float(2 * min(np.mean(np.array(v) <= 0), np.mean(np.array(v) >= 0))), 4)] for m, v in Dd.items()}


for fa in res['families']:
    for fb in ['MedAlign', 'LoRA', 'Draft'] + (['NP-RL'] if fa != 'NP-RL' and 'NP-RL' in res['families'] else []):
        out = paired(fa, fb, a.B)
        if out:
            res['paired'][f'{fa} - {fb}'] = out
            print('PAIRED', fa, '-', fb, json.dumps({k: out[k] for k in ['normal_FA', 'abn_sens', 'MF1-14', 'err_per_abn', 'FP_per_abn'] if k in out}), flush=True)
json.dump(res, open(f'{A}/gate_crossfit_a{al}.json', 'w'), indent=1)
print('wrote gate_crossfit', flush=True)
