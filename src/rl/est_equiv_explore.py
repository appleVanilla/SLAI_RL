"""EXPLORATORY (not preregistered; written after prereg H2 failed against the plug-in): agreement among the RL estimators
themselves. For each estimator E and alpha, the 90% Welch interval of mean test macro-F1(E) - mean macro-F1(NP-RL, cf credit),
and of test FA(E) - FA(NP-RL), over seeds 0-9 on the pc inputs. Same margin as H2 (1.5 macro-F1) for reference only.
Usage: python est_equiv_explore.py [feats suffix, e.g. _llv]   -> runs/rl/arb/est_equiv_explore<sfx>.json"""
import os, sys, json
import numpy as np
from scipy import stats

A = '/mnt/afs/260010240/medhallu/runs/rl/arb'
SFX = sys.argv[1] if len(sys.argv) > 1 else ''
TAG = {'rl': 'g_inpc{x}_a{a}_s{s}', 'plugin': 'g_np2pc{x}_n0.05_a{a}_s{s}'} if SFX else {'rl': 'g_inpc_a{a}_s{s}', 'plugin': 'g_np2pc_n0.05_a{a}_s{s}'}
for e in ['rloo', 'exact', 'a2c', 'ppo', 'bstd', 'grpo', 'cgrpo']:
    TAG[e] = 'g_' + e + 'pc{x}_a{a}_s{s}'


def vals(e, al, key):
    out = []
    for s in range(10):
        f = f"{A}/arb_{TAG[e].format(x=SFX, a=al, s=s)}.json"
        if os.path.exists(f):
            out.append(json.load(open(f))['test'][key])
    return np.array(out)


def welch(x, y, level=0.90):
    d = x.mean() - y.mean()
    vx, vy = x.var(ddof=1) / len(x), y.var(ddof=1) / len(y)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    h = stats.t.ppf(0.5 + level / 2, df) * np.sqrt(vx + vy)
    return [round(float(d), 2), round(float(d - h), 2), round(float(d + h), 2)]


res = {}
for al in [0.1, 0.15, 0.2]:
    ref_f1, ref_fa = vals('rl', al, 'macroF1_label'), vals('rl', al, 'normal_FA')
    for e in ['rloo', 'exact', 'a2c', 'ppo', 'bstd', 'plugin', 'cgrpo', 'grpo']:
        x, fa = vals(e, al, 'macroF1_label'), vals(e, al, 'normal_FA')
        if len(x) < 2 or len(ref_f1) < 2:
            res[f'{e} {al}'] = 'pending'
            continue
        f1 = welch(x, ref_f1)
        res[f'{e} {al}'] = {'n': len(x), 'macroF1': round(float(x.mean()), 2), 'FA': round(float(fa.mean()), 2),
                            'macroF1_minus_nprl': f1, 'FA_minus_nprl': welch(fa, ref_fa),
                            'within_1.5': bool(f1[1] > -1.5 and f1[2] < 1.5)}
    res[f'nprl {al}'] = {'n': len(ref_f1), 'macroF1': round(float(ref_f1.mean()), 2), 'FA': round(float(ref_fa.mean()), 2)}
for k, v in res.items():
    print(k, json.dumps(v))
json.dump(res, open(f'{A}/est_equiv_explore{SFX}.json', 'w'), indent=1)
