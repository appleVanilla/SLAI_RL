"""Parameter-space version of the single-coordinate diagnostic (Codex round 5, must-fix 2).
diag_rev5.py measured sum_i ||u_i||^2 of per-study logit updates, which says nothing about how much of the PARAMETER
drift those groups explain (contributions can cancel through the shared network). Here, for the GRPO arbiter retrained
with the saved configuration (same args and seed as g_grpo_n0.05_a0.15_s{0,1,2}), at snapshots during training:
  groups of G samples are drawn on every training study (K sampling seeds averaged, so the result estimates the expected
  drift); each group is classified by the number of decision coordinates that vary across its samples (0 / 1 / >= 2);
  g_c = grad_theta of the GRPO surrogate restricted to class-c groups (the network Jacobian applied to their updates).
Reported per snapshot: ||g_1||, ||g_2||, ||g_1 + g_2||, cos(g_1, g_2), and the projection share of each class on the total
drift, <g_c, g> / ||g||^2 (the shares sum to 1), plus the within-class cancellation ratio ||g_c|| / sum_i ||g_{c,i}|| over
studies (1 = no cancellation; computed on a random subset of 96 studies). The training FA / sensitivity / lambda are
logged too. Writes runs/rl/arb/diag_param.json.
"""
import os, sys, json, argparse, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn
from arb_rl import A, Arbiter, load_split, op, study_reward
from diag_theory import load

SNAP = [0, 1, 2, 3, 5, 8, 12, 20, 30]


def groups(net, S, lam, nu, G, K, sub=None):
    P, Q, D, C = S['P'], S['Q'], S['D'], S['C']
    idx = torch.arange(P.shape[0]) if sub is None else sub
    params = [p for p in net.parameters()]
    gc = {1: [torch.zeros_like(p) for p in params], 2: [torch.zeros_like(p) for p in params]}
    cnt = {0: 0, 1: 0, 2: 0}
    per_study = {1: [], 2: []}
    for k in range(K):
        torch.manual_seed(1000 + k)
        logits = net(P[idx], Q[idx], D[idx], C[idx])
        pr = torch.sigmoid(logits)
        acts = torch.bernoulli(pr.detach().unsqueeze(1).expand(-1, G, -1))
        r, _, _ = study_reward(acts, S['Y'][idx].unsqueeze(1), S['N'][idx].unsqueeze(1), S['U'][idx].unsqueeze(1), lam, nu)
        adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)
        logp = (acts * torch.log(pr.unsqueeze(1) + 1e-8) + (1 - acts) * torch.log(1 - pr.unsqueeze(1) + 1e-8)).sum(-1)
        nvar = (acts.max(1).values != acts.min(1).values).sum(-1).clamp(max=2)
        for c in [0, 1, 2]:
            cnt[c] += int((nvar == c).sum())
        for c in [1, 2]:
            m = (nvar == c).float()
            if m.sum() == 0:
                continue
            surr = (adv * logp * m.unsqueeze(1)).sum() / (len(idx) * G * K)
            gr = torch.autograd.grad(surr, params, retain_graph=True)
            for acc, g_ in zip(gc[c], gr):
                acc += g_
            if sub is not None:  # per-study gradients for the cancellation ratio
                for i in torch.nonzero(m).flatten().tolist():
                    gi = torch.autograd.grad((adv[i] * logp[i]).sum() / (len(idx) * G * K), params, retain_graph=True)
                    per_study[c].append(torch.cat([x.flatten() for x in gi]))
    flat = {c: torch.cat([x.flatten() for x in gc[c]]) for c in gc}
    return flat, cnt, per_study


def stats(net, S, lam, nu, G, K):
    flat, cnt, _ = groups(net, S, lam, nu, G, K)
    g1, g2 = flat[1], flat[2]
    g = g1 + g2
    nn_ = float(g.norm() ** 2) + 1e-30
    sub = torch.randperm(S['P'].shape[0], generator=torch.Generator().manual_seed(0))[:96]
    fs, _, ps = groups(net, S, lam, nu, G, 2, sub)
    canc = {c: round(float(fs[c].norm() / (sum(float(v.norm()) for v in ps[c]) + 1e-30)), 4) if ps[c] else None for c in [1, 2]}
    n = sum(cnt.values())
    return {'groups_pct': {c: round(100 * v / n, 2) for c, v in cnt.items()},
            'norm_g1': float(g1.norm()), 'norm_g2': float(g2.norm()), 'norm_g': float(g.norm()),
            'cos_g1_g2': round(float(torch.dot(g1, g2) / (g1.norm() * g2.norm() + 1e-30)), 4),
            'share_1': round(float(torch.dot(g, g1)) / nn_, 4), 'share_2': round(float(torch.dot(g, g2)) / nn_, 4),
            'cos_g_g1': round(float(torch.dot(g, g1) / (g.norm() * g1.norm() + 1e-30)), 4),
            'cancellation_ratio': canc}


def train_with_snapshots(tag, K, G):
    _, cfg = load(tag)
    a = argparse.Namespace(**cfg['args'])
    S = load_split()['train']
    torch.manual_seed(a.seed); random.seed(a.seed)
    net = Arbiter(a.hidden, a.inputs)
    with torch.no_grad():
        net.net[-1].bias.fill_(a.bias0)
    assert a.mode == 'grpo' and not a.pre_epochs, (a.mode, a.pre_epochs)
    n = S['P'].shape[0]
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    lam = a.lam0
    out = []
    for ep in range(a.epochs + 1):
        if ep in SNAP or ep == a.epochs:
            with torch.no_grad():
                dtr = (torch.sigmoid(net(S['P'], S['Q'], S['D'], S['C'])) > 0.5).float()
            rng = torch.get_rng_state()  # the diagnostic must not perturb the training trajectory
            row = {'tag': tag, 'epoch': ep, 'lam': round(lam, 4), **op(dtr, S['Y'], S['N']), **stats(net, S, lam, a.nu, G, K)}
            torch.set_rng_state(rng)
            out.append(row)
            print(json.dumps(row), flush=True)
        if ep == a.epochs:
            break
        perm = torch.randperm(n)
        for s in range(0, n, a.bs):  # identical to arb_rl.fit, mode 'grpo'
            idx = perm[s:s + a.bs]
            logits = net(S['P'][idx], S['Q'][idx], S['D'][idx], S['C'][idx])
            Y, Nm, Um = S['Y'][idx], S['N'][idx], S['U'][idx]
            pr = torch.sigmoid(logits)
            acts = torch.bernoulli(pr.detach().unsqueeze(1).expand(-1, a.G, -1))
            r, _, _ = study_reward(acts, Y.unsqueeze(1), Nm.unsqueeze(1), Um.unsqueeze(1), lam, a.nu)
            adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)
            logp = (acts * torch.log(pr.unsqueeze(1) + 1e-8) + (1 - acts) * torch.log(1 - pr.unsqueeze(1) + 1e-8)).sum(-1)
            loss = -(adv * logp).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                det = (torch.sigmoid(net(S['P'][idx], S['Q'][idx], S['D'][idx], S['C'][idx])) > 0.5).float()
                if Nm.any():
                    fa = (det.sum(-1) > 0).float()[Nm].mean().item()
                    lam = min(a.lam_max, max(0.0, lam + a.lam_lr * (fa - a.alpha)))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--G', type=int, default=16)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    a = ap.parse_args()
    torch.set_num_threads(8)
    res = []
    for s in a.seeds:
        res += train_with_snapshots(f'g_grpo_n0.05_a0.15_s{s}', a.K, a.G)
    json.dump(res, open(f'{A}/diag_param.json', 'w'), indent=1)
    print('wrote', f'{A}/diag_param.json')
