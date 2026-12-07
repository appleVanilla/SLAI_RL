"""Numbers for the estimator table of the paper (pc inputs, 10 seeds): per estimator, test sens / FA / macro-F1 at
alpha = 0.15 (mean, sd), test FA at alpha = 0.10 / 0.20, nested gated FA / sens / macro-F1 at 0.15 (nested_umbrella_est.json),
and the second-evidence-model (feats_llv) macro-F1 / FA at 0.15. Writes runs/rl/arb/est_table.json.
Usage: python est_table.py"""
import os, json
import numpy as np

A = '/mnt/afs/260010240/medhallu/runs/rl/arb'
EST = {'NP-RL (cf credit)': ('g_inpc{x}_a{a}_s{s}', 'nprl_cf'), 'RLOO': ('g_rloopc{x}_a{a}_s{s}', 'rloo'),
       'exact gradient': ('g_exactpc{x}_a{a}_s{s}', 'exact'), 'A2C': ('g_a2cpc{x}_a{a}_s{s}', 'a2c'),
       'PPO': ('g_ppopc{x}_a{a}_s{s}', 'ppo'), 'batch std': ('g_bstdpc{x}_a{a}_s{s}', 'bstd'),
       'GRPO': ('g_grpopc{x}_a{a}_s{s}', 'grpo'), 'C-GRPO nu0.2': ('g_cgrpopc{x}_a{a}_s{s}', 'cgrpo_n0.2'),
       'plug-in': ('g_np2pc{x}_n0.05_a{a}_s{s}', 'plugin2')}


def test(pat, al, x=''):
    R = [json.load(open(f)) ['test'] for s in range(10) if os.path.exists(f := f"{A}/arb_{pat.format(x=x, a=al, s=s)}.json")]
    return R


nested = json.load(open(f'{A}/nested_umbrella_est.json'))['rows'] if os.path.exists(f'{A}/nested_umbrella_est.json') else []
out = {}
for name, (pat, ncfg) in EST.items():
    r = {}
    R = test(pat, 0.15)
    for k, kk in [('abn_sens', 'sens'), ('normal_FA', 'FA'), ('macroF1_label', 'MF1')]:
        v = np.array([x[k] for x in R])
        r[kk] = [round(float(v.mean()), 2), round(float(v.std()), 2), len(v)] if len(v) else None
    for al in [0.1, 0.2]:
        v = np.array([x['normal_FA'] for x in test(pat, al)])
        r[f'FA_{al}'] = round(float(v.mean()), 2) if len(v) else None
    N = [x for x in nested if x['cfg'] == ncfg and x['alpha'] == 0.15 and 'error' not in x]
    if N:
        g = lambda k: round(float(np.mean([x['gated'][k] for x in N])), 2)
        r['nested_gated'] = {'FA': g('normal_FA'), 'sens': g('abn_sens'), 'MF1': g('macroF1_label'), 'n': len(N),
                             'viol': round(float(np.mean([x['gated']['normal_FA'] > 15 for x in N])), 3)}
    L = test(pat, 0.15, '_llv')
    if L:
        r['llv'] = {'MF1': round(float(np.mean([x['macroF1_label'] for x in L])), 2), 'FA': round(float(np.mean([x['normal_FA'] for x in L])), 2),
                    'sens': round(float(np.mean([x['abn_sens'] for x in L])), 2), 'n': len(L)}
        for al in [0.1, 0.2]:
            v = [x['normal_FA'] for x in test(pat, al, '_llv')]
            r['llv'][f'FA_{al}'] = round(float(np.mean(v)), 2) if v else None
    out[name] = r
    print(name, json.dumps(r))
json.dump(out, open(f'{A}/est_table.json', 'w'), indent=1)
