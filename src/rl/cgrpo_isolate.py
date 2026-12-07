"""Isolate the multi-coordinate effect of per-component standardisation (C-GRPO), Codex round-6 weakness 5.
Synthetic known-posterior populations with F in {3, 6, 13} findings and the SAME label-count distribution (mean 1.5
positives per abnormal study, like IU-Xray's 1.53), crossed with two sensitivity rewards:
  norm  : B * a.Y/|Y|   (the paper's reward; C-GRPO prices a TP at 1 instead of 1/|Y|  -> mispricing present)
  count : B * a.Y       (a TP is worth 1 in the true objective too                   -> mispricing absent)
Reward R = sens_term - nu * a.(1-Y) - lam * N * 1[a != 0]; tabular logits z[s, f]; dual ascent on lam toward the
deterministic population FA = alpha. Estimators (all with Adam on the logits, same lr, same steps):
  exact : closed-form gradient of the expected reward over actions and the state's label draws
  rloo  : G samples per study, leave-one-out baseline (unbiased)
  cgrpo : G samples, each reward component standardised within the group, weights (1, nu, lam)
  grpo  : G samples, total reward standardised within the group
Evaluation: deterministic a = 1[z > 0]; J~ = E[sens_term - nu FP] over all studies; FA; FP per abnormal study.
If C-GRPO's gap to the exact gradient grows with F under 'count', the gap is a multi-coordinate standardisation effect,
not mispricing. Writes runs/rl/arb/cgrpo_isolate.json. Usage: python cgrpo_isolate.py --workers 48
"""
import os, sys, json, itertools, argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor

S, L, G = 300, 64, 16


def population(F, seed):
    rng = np.random.default_rng(seed)
    pN = rng.beta(2, 2, S)  # P(normal | s)
    # per-finding abnormal-conditional rates with mean 1.5 / F, heterogeneous across states and findings
    m = 1.5 / F
    eta = rng.beta(4 * m / (1 - m) if m < 1 else 4, 4, (S, F)) if F > 2 else rng.beta(3, 3, (S, F))
    Y = np.zeros((S, L, F), np.float32)
    Nn = rng.random((S, L)) < pN[:, None]
    for s in range(S):
        for l in range(L):
            if Nn[s, l]:
                continue
            while True:
                y = (rng.random(F) < eta[s]).astype(np.float32)
                if y.any():
                    break
            Y[s, l] = y
    return Y, Nn.astype(np.float32)


def terms(a, Y, Nn, mode):
    """a: [..., F]; Y: [..., F]; Nn: [...]. returns sens_term, fp, alarm."""
    B = 1 - Nn
    tp = (a * Y).sum(-1)
    sens = B * (tp / np.maximum(Y.sum(-1), 1) if mode == 'norm' else tp)
    fp = (a * (1 - Y)).sum(-1)
    alarm = Nn * (a.sum(-1) > 0)
    return sens, fp, alarm


def evaluate(z, Y, Nn, nu, mode):
    a = (z > 0).astype(np.float32)[:, None, :].repeat(L, 1)
    sens, fp, alarm = terms(a, Y, Nn, mode)
    B = 1 - Nn
    fa = alarm.sum() / max(Nn.sum(), 1)
    return {'J': float((sens - nu * fp).mean()), 'FA': round(100 * float(fa), 2),
            'sens_abn': float(sens.sum() / max(B.sum(), 1)), 'FP_per_abn': round(float((fp * B).sum() / max(B.sum(), 1)), 3)}


def exact_grad(z, Y, Nn, lam, nu, mode):
    p = 1 / (1 + np.exp(-z))  # [S, F]
    B = 1 - Nn  # [S, L]
    w = Y / np.maximum(Y.sum(-1, keepdims=True), 1) if mode == 'norm' else Y
    m = (B[..., None] * w).mean(1) - nu * (1 - Y).mean(1)  # [S, F]
    q = 1 - p
    others = np.prod(q, -1, keepdims=True) / q  # prod_{g != f} (1 - p_g)
    m = m - lam * Nn.mean(1)[:, None] * others
    return p * (1 - p) * m


def sampled_grad(z, Y, Nn, lam, nu, mode, est, rng):
    p = 1 / (1 + np.exp(-z))
    l = rng.integers(0, L, S)
    y, n = Y[np.arange(S), l], Nn[np.arange(S), l]  # one study per state per step
    a = (rng.random((S, G, p.shape[1])) < p[:, None, :]).astype(np.float32)
    sens, fp, alarm = terms(a, y[:, None, :], n[:, None], mode)
    if est == 'cgrpo':
        def zs(x):
            sd = x.std(1, ddof=1, keepdims=True)
            return np.where(sd > 0, (x - x.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1), 0)
        A = zs(sens) - nu * zs(fp) - lam * zs(alarm)
    else:
        r = sens - nu * fp - lam * alarm
        if est == 'rloo':
            A = (r - r.mean(1, keepdims=True)) * G / (G - 1)
        else:  # grpo
            sd = r.std(1, ddof=1, keepdims=True)
            A = np.where(sd > 0, (r - r.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1), 0)
    return (A[..., None] * (a - p[:, None, :])).mean(1)


def lagrangian(z, Y, Nn, lam, nu, mode):
    """value of the deterministic policy 1[z > 0] in the fixed-lambda Lagrangian, and the certified per-state optimum:
    value(a) = sum_f a_f m_f(s) - lam * pN(s) * 1[a != 0]  ->  optimum = max(0, sum_f (m_f)_+ - lam pN(s))."""
    B = 1 - Nn
    w = Y / np.maximum(Y.sum(-1, keepdims=True), 1) if mode == 'norm' else Y
    m = (B[..., None] * w).mean(1) - nu * (1 - Y).mean(1)  # [S, F]
    c = lam * Nn.mean(1)
    a = (z > 0).astype(np.float64)
    val = (a * m).sum(1) - c * a.any(1)
    opt = np.maximum(0, np.clip(m, 0, None).sum(1) - c)
    return float(val.mean()), float(opt.mean())


def run(job):
    F, mode, nu, alpha, est, seed, steps = job
    fixed = alpha >= 1  # alpha >= 1 encodes a FIXED multiplier lam = alpha - 1 (no dual ascent)
    Y, Nn = population(F, 100 + seed)
    rng = np.random.default_rng(seed)
    z = np.full((S, F), -2.0)
    mom, vel = np.zeros_like(z), np.zeros_like(z)
    lam, lr, b1, b2 = (alpha - 1 if fixed else 0.5), 0.05, 0.9, 0.999
    pN = Nn.mean(1)
    for t in range(1, steps + 1):
        g = exact_grad(z, Y, Nn, lam, nu, mode) if est == 'exact' else sampled_grad(z, Y, Nn, lam, nu, mode, est, rng)
        mom = b1 * mom + (1 - b1) * g
        vel = b2 * vel + (1 - b2) * g * g
        z = np.clip(z + lr * (mom / (1 - b1 ** t)) / (np.sqrt(vel / (1 - b2 ** t)) + 1e-8), -10, 10)
        if not fixed:
            fa = float((pN * (z > 0).any(1)).sum() / pN.sum())
            lam = min(20.0, max(0.0, lam + 0.05 * (fa - alpha)))
    out = evaluate(z, Y, Nn, nu, mode)
    if fixed:
        v, o = lagrangian(z, Y, Nn, lam, nu, mode)
        out.update({'lag': v, 'lag_opt': o, 'lag_gap_pct': round(100 * (o - v) / max(o, 1e-12), 2)})
    out.update({'F': F, 'mode': mode, 'nu': nu, 'alpha': alpha, 'est': est, 'seed': seed, 'lam': round(lam, 4)})
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=48)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--out', default='/mnt/afs/260010240/medhallu/runs/rl/arb/cgrpo_isolate.json')
    a = ap.parse_args()
    LAMS = [1 + l for l in (0.25, 1.0, 4.0)]  # fixed multipliers, encoded as alpha = 1 + lam
    jobs = list(itertools.product([3, 6, 13], ['norm', 'count'], [0.05, 0.2], LAMS, ['exact', 'rloo', 'cgrpo', 'grpo'],
                                  range(a.seeds), [a.steps]))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(run, jobs, chunksize=1))
    json.dump(rows, open(a.out, 'w'), indent=0)
    for mode in ['norm', 'count']:
        for nu in [0.05, 0.2]:
            for F in [3, 6, 13]:
                cells = []
                for e in ['exact', 'rloo', 'cgrpo', 'grpo']:
                    v = [r['lag_gap_pct'] for r in rows if r['F'] == F and r['mode'] == mode and r['nu'] == nu and r['est'] == e]
                    cells.append(f'{e} {np.mean(v):5.1f}% (max {np.max(v):5.1f})')
                print(f'{mode:5s} nu={nu} F={F:2d}: Lagrangian gap to certified optimum, mean over 3 lambdas x seeds: ' + ' | '.join(cells), flush=True)
    print('wrote', a.out)
