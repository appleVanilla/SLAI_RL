"""Revision-4 reviewer checks on existing features and saved arbiters (CPU). Writes runs/rl/arb/rev4_checks.json.
1. MedAlign error profile on the full test split (13 findings): abnormal studies whose greedy report asserts none of
   the 13 findings; greedy any-hit; pass@16 any-hit on abnormal studies AND its chance control, i.e. the share of
   normal studies with >= 1 sample asserting some finding (false), and the share of abnormal studies with >= 1 sample
   asserting a finding that is NOT in the reference.
2. Sign-vote curve: Cohen's kappa between GRPO's deterministic decisions and 1[eta_hat > t] of a calibrated BCE arbiter
   (pos_w 1) for t on a grid (does kappa peak near t = 1/2?), plus the chance agreement of the matched 1/2-rule.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from arb_rl import A, load_split
from diag_theory import load, logits, kappa

te = load_split()['test']
Y, N, Q, D = te['Y'] > 0, te['N'], te['Q'], te['D'] > 0
ab = Y.any(1)
res = {'n': {'abnormal': int(ab.sum()), 'normal': int(N.sum()), 'other': int((~ab & ~N).sum())}}
anyq = Q > 0  # >= 1 of the K = 16 samples asserts f
pct = lambda m: round(100 * m.float().mean().item(), 2)
res['medalign'] = {
    'abn_greedy_no_finding': pct(~D[ab].any(1)),
    'abn_greedy_any_hit': pct((D & Y)[ab].any(1)),
    'abn_pass16_any_hit': pct((anyq & Y)[ab].any(1)),
    'abn_pass16_any_false_finding': pct((anyq & ~Y)[ab].any(1)),
    'normal_greedy_any_finding': pct(D[N].any(1)),
    'normal_pass16_any_finding': pct(anyq[N].any(1)),
    'mean_K': round(float(np.mean(te.get('K', [16]))), 1) if 'K' in te else 16,
}
print('MEDALIGN', json.dumps(res['medalign']), json.dumps(res['n']), flush=True)
grid = [round(x, 2) for x in np.arange(0.05, 0.96, 0.05)]
res['sign_curve'] = []
for s in range(3):
    cal, _ = load(f'g_supnp_pw1_a0.1_s{s}')
    eta = torch.sigmoid(logits(cal, te))
    g, _ = load(f'g_grpo_n0.05_a0.15_s{s}')
    ag = (logits(g, te) > 0).float()
    row = {'seed': s, 'grpo_rate': round(100 * ag.mean().item(), 3), 'kappa': {}, 'rate': {}}
    for t in grid:
        k, po = kappa(ag, (eta > t).float())
        row['kappa'][t] = round(k, 3); row['rate'][t] = round(100 * (eta > t).float().mean().item(), 3)
    h = (eta > 0.5).float()
    pe = ag.mean().item() * h.mean().item() + (1 - ag.mean().item()) * (1 - h.mean().item())
    row['chance_agreement_half'] = round(100 * pe, 2)
    row['argmax_t'] = max(row['kappa'], key=row['kappa'].get)
    res['sign_curve'].append(row)
    print('SIGN', s, 'argmax t', row['argmax_t'], 'kappa', row['kappa'][row['argmax_t']], 'at 0.5', row['kappa'][0.5],
          'chance agree', row['chance_agreement_half'], flush=True)
json.dump(res, open(f'{A}/rev4_checks.json', 'w'), indent=1)
print('wrote', f'{A}/rev4_checks.json')
