"""Rev-5 reviewer checks (Codex + Claude round 4), label space, saved arbiters. Writes runs/rl/arb/diag_rev5.json.
1. Action-based group diagnostic (replaces the reward-multiplicity 'lone deviator' count of diag_theory.py).
   For a converged policy, G = 16 groups are sampled on training studies (5 sampling seeds). Each group is classified by
   how many of the 13 decision coordinates vary across its samples: 0 (identical actions), 1 (a single varying
   coordinate, where Proposition 2's identity holds exactly), >= 2. Reported per class: share of groups, and share of
   the GRPO update's squared L2 norm, ||sum_g A_g (a_g - pi)||^2. For single-coordinate groups, the share whose update
   sign equals sign(Delta_f), i.e. +1 iff Y_f = 1 (it must be 100%).
2. Regret of Constrained GRPO at the same nu / alpha: the true NP objective J_nu = mean study reward at lam = 0
   (sens - nu * FP; -nu * FP on normal and unlabelled studies), the FA, and the final multiplier, on train and test,
   for C-GRPO, the exact gradient, and the coupled two-threshold plug-in.
"""
import os, sys, json, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from arb_rl import A, load_split, op, study_reward
from diag_theory import load, logits


def decide(tag, S):
    net, cfg = load(tag)
    lg = logits(net, S)
    if 'gate_logit' in cfg:
        return ((lg > cfg['thr_logit']) & (lg.max(-1, keepdim=True).values > cfg['gate_logit'])).float(), cfg
    return (lg > cfg.get('thr_logit', 0.0)).float(), cfg


def groups_action(pr, S, lam, nu, G=16, seeds=5):
    cnt = {0: 0, 1: 0, 2: 0}; mass = {0: 0.0, 1: 0.0, 2: 0.0}; sign_ok = [0, 0]
    for sd in range(seeds):
        torch.manual_seed(sd)
        acts = torch.bernoulli(pr.unsqueeze(1).expand(-1, G, -1))  # [N, G, 13]
        r, _, _ = study_reward(acts, S['Y'].unsqueeze(1), S['N'].unsqueeze(1), S['U'].unsqueeze(1), lam, nu)
        adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)
        upd = (adv.unsqueeze(-1) * (acts - pr.unsqueeze(1))).sum(1)  # [N, 13] GRPO update on the logits per study
        nvar = (acts.max(1).values != acts.min(1).values).sum(-1)  # varying coordinates per group
        for n_, u, A_, y, vary in zip(nvar.tolist(), upd, acts, S['Y'], (acts.max(1).values != acts.min(1).values)):
            c = min(n_, 2)
            cnt[c] += 1; mass[c] += float((u ** 2).sum())
            if c == 1:
                f = int(vary.nonzero()[0])
                if abs(float(u[f])) > 1e-6:
                    sign_ok[1] += 1; sign_ok[0] += int((u[f] > 0).item() == bool(y[f] > 0))
    n, tot = sum(cnt.values()), sum(mass.values())
    return {'groups_pct': {k: round(100 * v / n, 2) for k, v in cnt.items()},
            'update_sq_norm_pct': {k: round(100 * v / max(tot, 1e-12), 2) for k, v in mass.items()},
            'single_coord_sign_matches_Yf_pct': round(100 * sign_ok[0] / max(1, sign_ok[1]), 2), 'n_single_nonzero': sign_ok[1]}


def J(a, S, nu):
    return round(study_reward(a, S['Y'], S['N'], S['U'], 0.0, nu)[0].mean().item(), 5)


if __name__ == '__main__':
    Sp = load_split(); tr, te = Sp['train'], Sp['test']
    res = {'groups': {}, 'regret': []}
    for name, tag in [(f'grpo_s{s}', f'g_grpo_n0.05_a0.15_s{s}') for s in range(3)] + [('cf_s0', 'g_cf_n0.05_a0.15_s0'), ('cgrpo_n0.2_s0', 'g_cgrpo_n0.2_a0.15_s0')]:
        net, cfg = load(tag)
        pr = torch.sigmoid(logits(net, tr))
        res['groups'][name] = groups_action(pr, tr, cfg['lam'], cfg['args']['nu'])
        print('GROUPS', name, json.dumps(res['groups'][name]), flush=True)
    for nu, al, s in itertools.product([0.05, 0.1, 0.2, 0.3, 0.5, 1], [0.1, 0.15, 0.2], range(3)):
        nus = f'{nu:g}'
        tags = {'cgrpo': f'g_cgrpo_n{nus}_a{al}_s{s}',
                'exact': f'g_exact_a{al}_s{s}' if nu == 0.05 else f'g_exact_n{nus}_a{al}_s{s}',
                'plugin2': f'g_np2_n{nus}_a{al}_s{s}'}
        row = {'nu': nu, 'alpha': al, 'seed': s}
        for k, tag in tags.items():
            if not os.path.exists(f'{A}/arb_{tag}.pt'):
                continue
            atr, cfg = decide(tag, tr); ate, _ = decide(tag, te)
            otr, ote = op(atr, tr['Y'], tr['N']), op(ate, te['Y'], te['N'])
            row[k] = {'train_FA': otr['normal_FA'], 'train_sens': otr['abn_sens'], 'train_J': J(atr, tr, nu),
                      'test_FA': ote['normal_FA'], 'test_sens': ote['abn_sens'], 'test_J': J(ate, te, nu),
                      'test_macroF1': ote['macroF1_label'], 'lam': round(float(cfg.get('lam', float('nan'))), 4),
                      'fp_per_abn_test': round(float(((ate * (1 - te['Y'])).sum(-1))[te['Y'].sum(-1) > 0].mean()), 3)}
        res['regret'].append(row)
        print('REGRET', json.dumps(row), flush=True)
    json.dump(res, open(f'{A}/diag_rev5.json', 'w'), indent=1)
    print('wrote', f'{A}/diag_rev5.json')
