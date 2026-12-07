"""Evaluate the preregistered hypotheses H1-H5 of prereg/PREREG_ESTIMATORS.md (frozen before the runs).
Reads runs/rl/arb/arb_<tag>.json (label-space test), nested_umbrella_est.json (H3), gate_reports_est_a0.15.json (H4).
Writes runs/rl/arb/prereg_eval.json and prints the decision. Missing inputs are reported as 'pending', never as pass.
Usage: python prereg_eval.py [--A runs/rl/arb]"""
import os, json, argparse
import numpy as np
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument('--A', default='/mnt/afs/260010240/medhallu/runs/rl/arb')
ap.add_argument('--sfx', default='', help='Amendment 1 A2: feature suffix (e.g. _llv); evaluates H1/H2 only, same logic')
_a = ap.parse_args()
A, SFX = _a.A, _a.sfx
U, B, GF = ['rl', 'rloo', 'exact', 'a2c'], ['ppo', 'bstd'], ['grpo', 'cgrpo']
TAG = {'rl': 'g_inpc' + SFX + '_a{a}_s{s}', 'plugin': 'g_np2pc' + SFX + '_n0.05_a{a}_s{s}'}
TAG.update({e: 'g_' + e + 'pc' + SFX + '_a{a}_s{s}' for e in ['rloo', 'exact', 'a2c', 'ppo', 'bstd', 'grpo', 'cgrpo']})
ALPHAS, SEEDS, MARGIN = [0.1, 0.15, 0.2], range(10), 1.5
NESTED_NAME = {'rl': 'nprl_cf', 'rloo': 'rloo', 'exact': 'exact', 'a2c': 'a2c', 'ppo': 'ppo', 'bstd': 'bstd', 'grpo': 'grpo',
               'cgrpo': 'cgrpo_n0.2'}
H4_NAME = {'rl': 'NP-RL pc', 'rloo': 'RLOO pc', 'exact': 'exact pc', 'a2c': 'A2C pc', 'ppo': 'PPO pc'}


def test_vals(pat, key, alpha=None, seeds=SEEDS, fmt=None):
    out = []
    for s in seeds:
        f = f"{A}/arb_{(fmt or (lambda s: pat.format(a=alpha, s=s)))(s)}.json"
        if os.path.exists(f):
            out.append(json.load(open(f))['test'][key])
    return np.array(out)


def welch_ci(x, y, level=0.90):
    d = x.mean() - y.mean()
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    h = stats.t.ppf(0.5 + level / 2, df) * np.sqrt(vx + vy)
    return round(float(d), 3), round(float(d - h), 3), round(float(d + h), 3)


res, verdict = {}, {}
# H1 budget tracking
for e in U + B + GF:
    lo, hi = test_vals(TAG[e], 'normal_FA', 0.1), test_vals(TAG[e], 'normal_FA', 0.2)
    if len(lo) < 10 or len(hi) < 10:
        res[f'H1 {e}'] = 'pending'
        continue
    d = float(hi.mean() - lo.mean())
    res[f'H1 {e}'] = {'FA_0.10': round(float(lo.mean()), 2), 'FA_0.20': round(float(hi.mean()), 2), 'diff': round(d, 2),
                      'pass': (d >= 5) if e in U + B else None, 'grpo_prediction_flat': (abs(d) <= 2) if e == 'grpo' else None}
# H2 equivalence with the plug-in (TOST via the 90% interval)
for e in U + B + ['cgrpo', 'grpo']:
    for al in ALPHAS:
        x, y = test_vals(TAG[e], 'macroF1_label', al), test_vals(TAG['plugin'], 'macroF1_label', al)
        if len(x) < 10 or len(y) < 10:
            res[f'H2 {e} {al}'] = 'pending'
            continue
        d, l, h = welch_ci(x, y)
        res[f'H2 {e} {al}'] = {'diff': d, 'ci90': [l, h], 'mean': round(float(x.mean()), 2), 'plugin': round(float(y.mean()), 2),
                               'equivalent': bool(l > -MARGIN and h < MARGIN)}
# H3 nested gate
nf = f'{A}/nested_umbrella_est.json'
if os.path.exists(nf) and not SFX:
    rows = json.load(open(nf))['rows']
    for e in U + B + GF:
        for al in ALPHAS:
            R = [r for r in rows if r['cfg'] == NESTED_NAME[e] and r['alpha'] == al and 'error' not in r]
            if not R:
                res[f'H3 {e} {al}'] = 'pending'
                continue
            fa = np.array([r['gated']['normal_FA'] for r in R])
            viol = float(np.mean(fa > 100 * al))
            res[f'H3 {e} {al}'] = {'gated_FA': round(float(fa.mean()), 2), 'violation_share': round(viol, 3), 'n': len(R),
                                   'gated_macroF1': round(float(np.mean([r['gated']['macroF1_label'] for r in R])), 2),
                                   'pass': bool(fa.mean() <= 100 * al and viol <= 0.20)}
else:
    res['H3'] = 'pending'
# H4 realised + gated vs MedAlign
gf = f'{A}/gate_reports_est_a0.15.json'
if os.path.exists(gf) and not SFX:
    P = json.load(open(gf))['paired']
    for e, name in H4_NAME.items():
        k = f'{name} - MedAlign (gated)'
        if k not in P:
            res[f'H4 {e}'] = 'pending'
            continue
        m, s = P[k]['MF1-14'], P[k]['abn_sens']
        res[f'H4 {e}'] = {'MF1-14': m, 'abn_sens': s, 'pass': bool(m[1] > 0 and s[1] > 0)}
    res['H4 pairwise (descriptive)'] = {k: {'MF1-14': v['MF1-14'], 'normal_FA': v['normal_FA']} for k, v in P.items() if 'MedAlign' not in k}
else:
    res['H4'] = 'pending'
# H5 fixed multiplier
for e in ([] if SFX else ['rloo', 'a2c', 'ppo', 'bstd', 'grpo']):
    lo = test_vals(None, 'normal_FA', seeds=range(3), fmt=lambda s: f'g_fix_{e}pc_l0.1_s{s}')
    hi = test_vals(None, 'normal_FA', seeds=range(3), fmt=lambda s: f'g_fix_{e}pc_l5.0_s{s}')
    if len(lo) < 3 or len(hi) < 3:
        res[f'H5 {e}'] = 'pending'
        continue
    d = float(lo.mean() - hi.mean())
    res[f'H5 {e}'] = {'FA_lam0.1': round(float(lo.mean()), 2), 'FA_lam5': round(float(hi.mean()), 2), 'diff': round(d, 2),
                      'pass': (d >= 20) if e != 'grpo' else None, 'grpo_prediction_flat': (d <= 3) if e == 'grpo' else None}


def all_pass(prefix, ests, alphas=None):
    keys = [f'{prefix} {e}' + (f' {al}' if alphas else '') for e in ests for al in (alphas or [None])]
    vals = [res.get(k.replace(' None', ''), 'pending') for k in keys]
    if any(v == 'pending' for v in vals):
        return 'pending'
    flag = 'equivalent' if prefix == 'H2' else 'pass'
    return all(v[flag] for v in vals)


verdict = {'H1': all_pass('H1', U + B), 'H2': all_pass('H2', U + B, ALPHAS), 'H3': all_pass('H3', U + B, ALPHAS),
           'H4': all_pass('H4', list(H4_NAME)), 'H5': all_pass('H5', ['rloo', 'a2c', 'ppo', 'bstd'])}
if SFX:
    verdict = {'H1': verdict['H1'], 'H2': verdict['H2']}
verdict['estimator_agnostic_claim'] = ('pending' if 'pending' in verdict.values() else all(verdict.values()))
res['verdict'] = verdict
for k, v in res.items():
    print(k, json.dumps(v))
json.dump(res, open(f'{A}/prereg_eval{SFX}.json', 'w'), indent=1)
