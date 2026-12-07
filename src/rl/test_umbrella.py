"""NP-umbrella gate on the saved test-time decision layers (label space), with cross-calibration on the test split:
50 random halvings of the test set; the gate tau is calibrated on the normal studies of one half (delta = 0.05) and
evaluated on the other half. This simulates a deployment site that supplies a labelled set of normal studies drawn
from the deployment feature distribution (full-train probe); no other test labels are used for the decisions.
Writes runs/rl/arb/test_umbrella.json.  Usage: python test_umbrella.py
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from arb_rl import A, load_split, op
from diag_theory import load, logits
from nested_umbrella import umbrella_k

te = load_split()['test']
FAM = {'NP-RL pc': 'g_inpc_a{a}_s{s}', 'plug-in pc': 'g_np2pc_n0.05_a{a}_s{s}', 'sup_np pc': 'g_supnp_inpc_a{a}_s{s}',
       'NP-RL pqdc': 'g_cf_n0.05_a{a}_s{s}', 'C-GRPO nu0.2': 'g_cgrpo_n0.2_a{a}_s{s}', 'GRPO': 'g_grpo_n0.05_a{a}_s{s}',
       'exact': 'g_exact_a{a}_s{s}'}
res = {}
for alpha in [0.1, 0.15, 0.2]:
    res[str(alpha)] = {}
    for fam, pat in FAM.items():
        R = []
        for s in range(10):
            tag = pat.format(a=alpha, s=s)
            if not os.path.exists(f'{A}/arb_{tag}.pt'):
                continue
            net, cfg = load(tag)
            z = logits(net, te)
            t = cfg.get('gate_logit', cfg.get('thr_logit', 0.0))
            if 'gate_logit' in cfg:
                base = ((z > cfg['thr_logit']) & (z.max(-1, keepdim=True).values > cfg['gate_logit'])).float()
            else:
                base = (z > t).float()
            m = z.max(-1).values - t
            n = len(m)
            for r in range(50):
                cal = torch.tensor(np.random.default_rng(1000 + r).permutation(n) < n // 2)
                sc = np.sort(m[cal & te['N']].numpy())
                k = umbrella_k(len(sc), alpha)
                tau = float(sc[k - 1]) if k else float('inf')
                g = base * (m > max(tau, 0.0)).float().unsqueeze(-1)
                ev = ~cal
                R.append({'seed': s, 'base': op(base[ev], te['Y'][ev], te['N'][ev]), 'gated': op(g[ev], te['Y'][ev], te['N'][ev])})
        if not R:
            continue
        mean = lambda w, k: round(float(np.mean([x[w][k] for x in R])), 2)
        res[str(alpha)][fam] = {'n_seeds': len({x['seed'] for x in R}),
                                **{f'{w}_{k}': mean(w, k) for w in ['base', 'gated'] for k in ['normal_FA', 'abn_sens', 'macroF1_label']},
                                'base_FA_violation_pct': round(100 * float(np.mean([x['base']['normal_FA'] > 100 * alpha for x in R])), 1),
                                'gated_FA_violation_pct': round(100 * float(np.mean([x['gated']['normal_FA'] > 100 * alpha for x in R])), 1)}
        print(alpha, f'{fam:14s}', json.dumps(res[str(alpha)][fam]), flush=True)
json.dump(res, open(f'{A}/test_umbrella.json', 'w'), indent=1)
print('wrote', f'{A}/test_umbrella.json')
