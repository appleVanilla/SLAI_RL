"""Reviewer checks of the theory (THEORY_ARB.md), label space, deterministic and sampled policies of saved arbiters.
1. Sign vote on matched metrics: GRPO's deterministic decisions vs 1[eta_hat > 1/2] of a calibrated BCE arbiter
   (per-decision agreement / Cohen kappa; per-study sensitivity, pooled recall and FA of both).
2. Lone-deviator regime: share of GRPO training groups (G = 16, final policy, final lambda) whose rewards are all equal
   (zero advantage), 'lone deviator' (one sample differs, the rest tie) or other; and the share of |advantage| mass
   carried by lone-deviator groups. Same for the NP-RL (cf) policy and for the initial policy (bias0 = -2).
3. Information condition (qdc, reader-1 evidence only): training NP objective J (lambda = 0 and the run's final lambda)
   of the silent policy vs the supervised NP plug-in vs NP-RL / exact-gradient arbiters on the same inputs.
Writes runs/rl/arb/diag_theory.json.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import arb_rl
from arb_rl import A, Arbiter, load_split, op, study_reward


def load(tag):
    cfg = json.load(open(f'{A}/arb_{tag}.json'))
    net = Arbiter(cfg['args']['hidden'], cfg['args'].get('inputs', 'pqdc'))
    net.load_state_dict(torch.load(f'{A}/arb_{tag}.pt'))
    return net, cfg


def logits(net, S):
    with torch.no_grad():
        return net(S['P'], S['Q'], S['D'], S['C'])


def kappa(a, b):
    a, b = a.flatten().float(), b.flatten().float()
    po = (a == b).float().mean().item()
    pe = a.mean().item() * b.mean().item() + (1 - a.mean().item()) * (1 - b.mean().item())
    return (po - pe) / max(1e-9, 1 - pe), po


def groups(pr, S, lam, nu, G=16, seed=0):
    torch.manual_seed(seed)
    acts = torch.bernoulli(pr.unsqueeze(1).expand(-1, G, -1))
    r, _, _ = study_reward(acts, S['Y'].unsqueeze(1), S['N'].unsqueeze(1), S['U'].unsqueeze(1), lam, nu)
    out = {'all_equal': 0, 'lone': 0, 'other': 0}
    mass = {'lone': 0.0, 'other': 0.0}
    for row in r:
        v, c = torch.unique(row.round(decimals=6), return_counts=True)
        adv = (row - row.mean()) / (row.std() + 1e-4)
        if len(v) == 1:
            out['all_equal'] += 1
        elif len(v) == 2 and c.min().item() == 1:
            out['lone'] += 1; mass['lone'] += adv.abs().sum().item()
        else:
            out['other'] += 1; mass['other'] += adv.abs().sum().item()
    n = r.shape[0]
    tot = mass['lone'] + mass['other']
    return {**{k: round(100 * v / n, 1) for k, v in out.items()}, 'lone_adv_mass_pct': round(100 * mass['lone'] / max(tot, 1e-9), 1)}


def J(a, S, lam, nu):
    return round(study_reward(a, S['Y'], S['N'], S['U'], lam, nu)[0].mean().item(), 4)


if __name__ == '__main__':
    Sp = load_split(); tr, te = Sp['train'], Sp['test']
    res = {'sign_vote': [], 'groups': {}, 'info': {}}
    # 1. sign vote, matched metrics
    for s in range(3):
        cal, _ = load(f'g_supnp_pw1_a0.1_s{s}')
        eta = torch.sigmoid(logits(cal, te))
        half = (eta > 0.5).float()
        g, _ = load(f'g_grpo_n0.05_a0.15_s{s}')
        ag = (logits(g, te) > 0).float()
        k, po = kappa(ag, half)
        pos = te['Y'] > 0
        row = {'seed': s, 'kappa': round(k, 3), 'agree': round(100 * po, 2),
               'grpo': op(ag, te['Y'], te['N']), 'half_rule': op(half, te['Y'], te['N']),
               'grpo_pooled_recall': round(100 * ag[pos].mean().item(), 2), 'half_pooled_recall': round(100 * half[pos].mean().item(), 2),
               'grpo_assert_rate': round(100 * ag.mean().item(), 2), 'half_assert_rate': round(100 * half.mean().item(), 2)}
        res['sign_vote'].append(row); print('SIGN', json.dumps(row), flush=True)
    # 2. lone-deviator regime on training studies
    for name, tag in [('grpo_final', 'g_grpo_n0.05_a0.15_s0'), ('nprl_cf_final', 'g_cf_n0.05_a0.15_s0')]:
        net, cfg = load(tag)
        pr = torch.sigmoid(logits(net, tr))
        res['groups'][name] = groups(pr, tr, cfg['lam'], cfg['args']['nu'])
        res['groups'][name]['mean_min_pi'] = round(torch.minimum(pr, 1 - pr).mean().item(), 4)
        print('GROUPS', name, json.dumps(res['groups'][name]), flush=True)
    pr0 = torch.full_like(tr['Y'], float(torch.sigmoid(torch.tensor(-2.0))))
    res['groups']['init_bias-2'] = groups(pr0, tr, 0.5, 0.05)
    print('GROUPS init', json.dumps(res['groups']['init_bias-2']), flush=True)
    # 3. information condition on qdc inputs
    for lamname in ['lam0', 'lamfinal']:
        res['info'][lamname] = {}
    silent = torch.zeros_like(tr['Y'])
    for s in range(3):
        for tag in [f'g_inqdc_a0.15_s{s}', f'g_supnp_inqdc_a0.15_s{s}', f'g_exqdc_a0.15_s{s}']:
            if not os.path.exists(f'{A}/arb_{tag}.pt'):
                continue
            net, cfg = load(tag)
            thr = cfg.get('thr_logit', 0.0)
            a = (logits(net, tr) > thr).float()
            lamf = cfg.get('lam', 0.0)
            row = {'train_op': op(a, tr['Y'], tr['N']), 'J_lam0': J(a, tr, 0.0, 0.05), 'J_lamfinal': J(a, tr, lamf, 0.05),
                   'J_silent_lamfinal': J(silent, tr, lamf, 0.05), 'lam_final': lamf}
            res['info'][tag] = row; print('INFO', tag, json.dumps(row), flush=True)
    # calibrated qdc posterior: share of (study, finding) pairs above the slack-constraint threshold nu/(b+nu)
    for s in range(3):
        tag = f'g_supnp_inqdc_a0.15_s{s}'
        if os.path.exists(f'{A}/arb_{tag}.pt'):
            net, cfg = load(tag)
            # pos_w 3 BCE is not calibrated; undo the class weight on the logit: logit_cal = logit - log(pos_w)
            eta = torch.sigmoid(logits(net, tr) - np.log(cfg['args']['pos_w']))
            res['info'][f'eta_qdc_s{s}'] = {f'>{t}': round(100 * (eta > t).float().mean().item(), 2) for t in [0.05, 0.09, 0.2, 0.5]}
            print('ETA', s, json.dumps(res['info'][f'eta_qdc_s{s}']), flush=True)
    json.dump(res, open(f'{A}/diag_theory.json', 'w'), indent=1)
