"""Diagnostics for the sign-vote and non-decomposability propositions (label space, test split).
1. Sign vote: GRPO's operating point vs a calibrated classifier (BCE, pos_w 1) thresholded at posterior 1/2.
2. Calibration: reliability of the pos_w-1 BCE posterior (so 'eta > 1/2' is meaningful).
3. Coupling: assertions per study for NP-RL vs supervised NP plug-in at matched alpha -- on abnormal studies, on alarmed
   normal studies, and the share of second-and-later assertions made in studies that already carry an alarm.
"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from arb_rl import A, Arbiter, load_split, op

te = load_split()['test']
tr = load_split()['train']


def logits(tag, S):
    cfg = json.load(open(f'{A}/arb_{tag}.json'))
    net = Arbiter(cfg['args']['hidden'], cfg['args'].get('inputs', 'pqdc'))
    net.load_state_dict(torch.load(f'{A}/arb_{tag}.pt'))
    with torch.no_grad():
        return net(S['P'], S['Q'], S['D'], S['C']), cfg.get('thr_logit', 0.0)


out = {}
rows = []
for s in range(3):
    lg, _ = logits(f'g_supnp_pw1_a0.1_s{s}', te)
    rows.append(op((lg > 0).float(), te['Y'], te['N']))
out['bce_pw1_at_half'] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
rows = [json.load(open(f'{A}/arb_g_grpo_n0.05_a0.15_s{s}.json'))['test'] for s in range(3)]
out['grpo'] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
# calibration of the pw1 posterior on test (all finding decisions pooled)
lg, _ = logits('g_supnp_pw1_a0.1_s0', te)
p = torch.sigmoid(lg).flatten().numpy(); y = te['Y'].flatten().numpy()
bins = np.array([0, .05, .1, .2, .3, .5, .7, 1.0])
cal = []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (p >= lo) & (p < hi)
    if m.sum():
        cal.append((f'{lo:.2f}-{hi:.2f}', int(m.sum()), round(float(p[m].mean()), 3), round(float(y[m].mean()), 3)))
out['calibration_pw1_test'] = cal
pos = y > 0
out['positives_with_posterior_gt_half'] = round(float((p[pos] > 0.5).mean() * 100), 2)
# coupling
def coupling(tag):
    lg, thr = logits(tag, te)
    a = (lg > thr).float()
    ab = te['Y'].sum(-1) > 0
    nrm = te['N']
    k = a.sum(-1)
    alarmed = nrm & (k > 0)
    return {'assert_per_abnormal': round(float(k[ab].mean()), 3), 'assert_per_alarmed_normal': round(float(k[alarmed].mean()), 3),
            'normal_FA': round(float(alarmed.float().sum() / nrm.float().sum() * 100), 2),
            'abn_sens': op(a, te['Y'], te['N'])['abn_sens'],
            'precision_on_abnormal': round(float((a * te['Y']).sum() / a[ab].sum().clamp(min=1)) * 100, 2)}
for al in ['0.15', '0.2']:
    for fam in [f'g_cf_n0.05_a{al}', f'g_supnp_pw3_a{al}']:
        cs = [coupling(f'{fam}_s{s}') for s in range(3)]
        out[f'coupling_{fam}'] = {k: round(float(np.mean([c[k] for c in cs])), 3) for k in cs[0]}
print(json.dumps(out, indent=1))
json.dump(out, open(f'{A}/diag_vote.json', 'w'), indent=1)
