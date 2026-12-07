"""Exact expected updates of GRPO / Constrained GRPO / RLOO (= exact gradient) on small multi-finding problems with
KNOWN posteriors (reviewer round 4: verify Proposition 2 without a learned eta-hat).

Model. A study state s carries a known joint posterior P_s(Y) over Y in {0,1}^F. The policy is tabular per state:
independent Bernoulli a_f ~ pi_sf = sigmoid(z_sf). Reward (label-space NP Lagrangian, as arb_rl.study_reward):
  abnormal (|Y| > 0): tp/|Y| - nu * fp;   normal (|Y| = 0): -lam * 1[any assertion] - nu * fp.
Expected updates are computed EXACTLY: groups of G samples are enumerated as multinomial compositions over the 2^F
action types (exchangeability), and Y is enumerated over 2^F outcomes. No sampling anywhere.
  GRPO   : A = (r - mean) / (sample std + 1e-4) within the group (arb_rl 'grpo').
  CGRPO  : A = z(sens) - lam z(alarm on normal) - nu z(fp), each component standardised within the group ('cgrpo').
  RLOO   : A = (r - mean) G / (G - 1); its expectation equals G * grad J (checked numerically: 'rloo_check').
  EXACT  : grad J in closed form.
Update per state: (1/G) E[sum_g A_g (a_g - pi)] (the score of a Bernoulli logit).

Experiments (results -> runs/theory_enum.json when --out is given):
  E1 boundary map: finding 1's posterior sweeps (0.02 .. 0.98) with the other findings fixed; fixed lam in {0,.5,2},
     nu in {0.02, 0.1, 0.5}, G in {4, 8}; independent or latent-correlated Y; init z = -2 and z = +2.
     Reports the switching posterior t* where the converged pi_1 crosses 1/2, per estimator.
  E2 constrained population: a population of states resembling IU-Xray (55% normal), dual ascent on the deterministic
     FA to alpha; reports sens / FA / J = E[sens] - nu E[FP] (the NP objective) / lam trajectory end, per estimator, and
     the regret of each against the exact-gradient NP solution at the same nu and alpha.
  E3 group size: F = 2, G in {4, 8, 16, 32}.
"""
import itertools, json, math, argparse, sys
import numpy as np

EPS = 1e-4


def compositions(G, T):
    """all n in N^T with sum G (stars and bars), as an int array [M, T]."""
    out = []
    for c in itertools.combinations(range(G + T - 1), T - 1):
        prev, n = -1, []
        for x in c + (G + T - 1,):
            n.append(x - prev - 1); prev = x
        out.append(n)
    return np.array(out, dtype=np.int64)


class Problem:
    def __init__(self, F, G):
        self.F, self.G = F, G
        self.At = np.array(list(itertools.product([0, 1], repeat=F)), float)  # action types [T, F]
        self.Ys = self.At.copy()  # label outcomes [Y, F]
        self.T = len(self.At)
        self.Nc = compositions(G, self.T).astype(float)  # [M, T]
        self.logcoef = math.lgamma(G + 1) - np.vectorize(math.lgamma)(self.Nc + 1).sum(1)  # [M]
        npos = self.Ys.sum(1)
        tp = self.Ys @ self.At.T  # [Y, T]
        fp = (1 - self.Ys) @ self.At.T
        self.sens_c = np.where(npos[:, None] > 0, tp / np.maximum(npos, 1)[:, None], 0.0)
        self.fp_c = fp
        self.alarm_c = (npos[:, None] == 0) * (self.At.sum(1)[None, :] > 0)  # alarm counts only on normal studies
        self.normal = npos == 0

    def reward(self, lam, nu):  # [Y, T]
        return np.where(self.normal[:, None], -lam * self.alarm_c - nu * self.fp_c, self.sens_c - nu * self.fp_c)

    def W(self, est, lam, nu):
        """per label outcome y: W[y, M, F] = sum_t n_t A_t a_tf for each composition (sum_t n_t A_t = 0 for all
        estimators here, so the -pi term of the score vanishes)."""
        Nc, G = self.Nc, self.G
        def z(V):  # V [Y, T] -> standardised advantages per composition [Y, M, T]
            mu = (Nc @ V.T).T / G  # [Y, M]
            var = (Nc @ (V ** 2).T).T / G - mu ** 2
            sd = np.sqrt(np.maximum(var * G / (G - 1), 0))
            return (V[:, None, :] - mu[:, :, None]) / (sd[:, :, None] + EPS)
        if est == 'grpo':
            A = z(self.reward(lam, nu))
        elif est == 'cgrpo':
            A = z(self.sens_c) - lam * z(self.alarm_c.astype(float)) - nu * z(self.fp_c)
        elif est == 'rloo':
            V = self.reward(lam, nu)
            mu = (Nc @ V.T).T / G
            A = (V[:, None, :] - mu[:, :, None]) * G / (G - 1)
        else:
            raise ValueError(est)
        return np.einsum('mt,ymt,tf->ymf', Nc, A, self.At)

    def ptype(self, pi):  # pi [S, F] -> action-type probabilities [S, T]
        return np.prod(np.where(self.At[None] > 0, pi[:, None, :], 1 - pi[:, None, :]), -1)

    def update(self, est, z, PY, lam, nu, Wc=None):
        """expected update for logits z [S, F] given label posteriors PY [S, Y]."""
        pi = 1 / (1 + np.exp(-z))
        pt = self.ptype(pi)
        if est == 'exact':
            R = self.reward(lam, nu)  # [Y, T]
            Er = PY @ R  # [S, T]: E_Y[r(a=t)]
            return np.einsum('st,st,tf->sf', pt, Er, self.At) - pi * (pt * Er).sum(1, keepdims=True)
        W = self.W(est, lam, nu) if Wc is None else Wc
        logP = self.logcoef[None, :] + np.log(np.maximum(pt, 1e-300)) @ self.Nc.T  # [S, M]
        PM = np.exp(logP)
        Y_, M_, F_ = W.shape
        PMW = (PM @ W.transpose(1, 0, 2).reshape(M_, Y_ * F_)).reshape(-1, Y_, F_)  # [S, Y, F]
        return (PY[:, :, None] * PMW).sum(1) / self.G


def py_indep(eta, Ys):  # eta [S, F] -> [S, Y]
    return np.prod(np.where(Ys[None] > 0, eta[:, None, :], 1 - eta[:, None, :]), -1)


def py_latent(p_ab, theta, Ys):
    """correlated: normal with prob 1 - p_ab, else Y_f ~ Bern(theta_f) conditioned on >= 1 positive."""
    q = py_indep(theta, Ys)
    q[:, 0] = 0
    q = q / q.sum(1, keepdims=True)
    out = p_ab[:, None] * q
    out[:, 0] += 1 - p_ab
    return out


def run_fixed(pb, est, PY, lam, nu, z0, steps, lr):
    z = np.full((PY.shape[0], pb.F), float(z0))
    Wc = None if est == 'exact' else pb.W(est, lam, nu)
    for _ in range(steps):
        z = np.clip(z + lr * pb.update(est, z, PY, lam, nu, Wc), -12, 12)
    return 1 / (1 + np.exp(-z))


def switch_point(xs, p1):
    """first posterior value where the converged pi_1 crosses 1/2 (linear interpolation); None if it never does."""
    d = p1 > 0.5
    for i in range(1, len(xs)):
        if d[i] != d[i - 1]:
            x0, x1, y0, y1 = xs[i - 1], xs[i], p1[i - 1] - 0.5, p1[i] - 0.5
            return round(float(x0 + (x1 - x0) * (-y0) / (y1 - y0 + 1e-12)), 4)
    return None if not d.any() else 0.0


LR = {'grpo': 0.5, 'cgrpo': 0.5, 'rloo': 4.0, 'exact': 4.0}


def e1(args):
    res = []
    grid = np.round(np.arange(0.02, 0.981, 0.02), 4)
    for G in args.G:
        pb = Problem(3, G)
        for corr, others in itertools.product(args.corr, [0.05, 0.3]):
            if corr == 'indep':
                eta = np.stack([grid, np.full_like(grid, others), np.full_like(grid, others)], 1)
                PY = py_indep(eta, pb.Ys)
            else:  # sweep theta_1 with p_ab = 0.5; others' theta fixed -> marginals reported
                th = np.stack([grid, np.full_like(grid, others), np.full_like(grid, others)], 1)
                PY = py_latent(np.full(len(grid), args.pab), th, pb.Ys)
            eta1 = PY @ pb.Ys[:, 0]
            for lam, nu in itertools.product([0.0, 0.5, 2.0], [0.02, 0.1, 0.5]):
                row = {'G': G, 'corr': corr, 'others': others, 'lam': lam, 'nu': nu}
                for est in ['grpo', 'cgrpo', 'exact']:
                    for z0 in [-2.0, 2.0]:
                        p = run_fixed(pb, est, PY, lam, nu, z0, args.steps, LR[est])
                        row[f'{est}_z{int(z0)}'] = switch_point(eta1, p[:, 0])
                res.append(row)
                print('E1', json.dumps(row), flush=True)
    return res


def population(F, n, seed):
    """IU-Xray-like population: 55% normal studies; abnormal studies have 1-2 findings; the evidence of each finding is a
    noisy score, so the posterior is a known function of the state. Returns label posteriors PY [S, Y] and weights."""
    rng = np.random.default_rng(seed)
    Ys = np.array(list(itertools.product([0, 1], repeat=F)), float)
    prior = np.array([0.55 if y.sum() == 0 else (0.45 * (0.7 / F if y.sum() == 1 else 0.3 / max(1, math.comb(F, 2))) if y.sum() <= 2 else 0.0) for y in Ys])
    prior = prior / prior.sum()
    PY = []
    for _ in range(n):  # a state = a noisy evidence vector; posterior by Bayes over the 2^F outcomes
        y = Ys[rng.choice(len(Ys), p=prior)]
        e = rng.normal(1.2 * y, 1.0)
        lik = np.exp(-0.5 * ((e[None] - 1.2 * Ys) ** 2).sum(1))
        post = prior * lik
        PY.append(post / post.sum())
    return np.array(PY), Ys


def evaluate(pb, pi, PY, nu):
    dec = (pi > 0.5).astype(float)
    pt = np.prod(np.where(pb.At[None] > 0, dec[:, None, :], 1 - dec[:, None, :]), -1)  # deterministic action type
    pn = PY[:, 0]
    alarm = (dec.sum(1) > 0).astype(float)
    fa = float((pn * alarm).sum() / pn.sum())
    npos = pb.Ys.sum(1)
    tp = PY[:, 1:] @ (pb.Ys[1:] / npos[1:, None])  # [S, F]: E[Y_f / |Y| ; abnormal]
    sens = float((dec * tp).sum() / PY[:, 1:].sum())
    efp = float((dec * (1 - PY @ pb.Ys)).sum() / len(PY))
    J = float(((dec * tp).sum(1) - nu * (dec * (1 - PY @ pb.Ys)).sum(1)).mean())
    return {'sens': round(100 * sens, 2), 'FA': round(100 * fa, 2), 'FP_per_study': round(efp, 4), 'J': round(J, 5)}


def run_dual(pb, est, PY, nu, alpha, steps, lr, lam_lr=0.2, z0=-2.0, lam_max=50.0):
    z = np.full((PY.shape[0], pb.F), z0)
    lam, pn, traj = 0.5, PY[:, 0], []
    for it in range(steps):
        pi_ = 1 / (1 + np.exp(-z))
        # Bernoulli natural-gradient step (update / pi(1-pi)), clipped: same fixed points and signs as the plain update,
        # but saturated tabular logits keep moving when the multiplier changes (plain steps vanish as pi(1-pi) -> 0)
        step = np.clip(pb.update(est, z, PY, lam, nu) / (pi_ * (1 - pi_) + 1e-6), -50, 50)
        z = np.clip(z + lr * step / 50, -8, 8)
        dec = (1 / (1 + np.exp(-z)) > 0.5)
        fa = float((pn * dec.any(1)).sum() / pn.sum())
        lam = min(lam_max, max(0.0, lam + lam_lr * (fa - alpha)))
        if it % 100 == 0:
            traj.append(round(lam, 3))
    return 1 / (1 + np.exp(-z)), lam, traj


def e2(args):
    res = []
    pb = Problem(3, 8)
    PY, _ = population(3, args.pop, 0)
    for nu, alpha in itertools.product(args.nus, args.alphas):
        row = {'nu': nu, 'alpha': alpha}
        for est in ['grpo', 'cgrpo', 'exact']:
            pi, lam, traj = run_dual(pb, est, PY, nu, alpha, args.steps, 1.0)
            row[est] = {**evaluate(pb, pi, PY, nu), 'lam': round(lam, 3), 'lam_traj': traj}
        for est in ['grpo', 'cgrpo']:  # regret vs the exact-gradient NP solution, among feasible solutions
            row[est]['regret_J'] = round(row['exact']['J'] - row[est]['J'], 5)
        print('E2', json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'lam_traj'}) for k, v in row.items()}), flush=True)
        res.append(row)
    return res


def e3(args):
    res = []
    grid = np.round(np.arange(0.02, 0.981, 0.02), 4)
    for G in [4, 8, 16, 32]:
        pb = Problem(2, G)
        eta = np.stack([grid, np.full_like(grid, 0.3)], 1)
        PY = py_indep(eta, pb.Ys)
        for lam, nu in [(0.5, 0.1), (2.0, 0.02)]:
            row = {'G': G, 'lam': lam, 'nu': nu}
            for est in ['grpo', 'exact']:
                p = run_fixed(pb, est, PY, lam, nu, -2.0, args.steps, LR[est])
                row[est] = switch_point(grid, p[:, 0])
            res.append(row)
            print('E3', json.dumps(row), flush=True)
    return res


def rloo_check():
    pb = Problem(3, 4)
    rng = np.random.default_rng(1)
    z = rng.normal(0, 1, (5, 3))
    PY = py_indep(rng.uniform(0.05, 0.9, (5, 3)), pb.Ys)
    a = pb.update('rloo', z, PY, 0.7, 0.1)
    b = pb.update('exact', z, PY, 0.7, 0.1)
    err = float(np.abs(a - b).max())
    print('RLOO expected update == exact gradient: max abs err', err, flush=True)
    # single-varying-coordinate identity: other findings deterministic -> GRPO update = c * E_k[sqrt(k(G-k))] * (2 eta - 1)
    G = 8
    pb = Problem(3, G)
    eta = np.array([[0.3, 0.05, 0.05], [0.7, 0.05, 0.05], [0.5, 0.2, 0.9]])
    PY = py_indep(eta, pb.Ys)
    z = np.array([[0.4, -12, -12], [-1.0, -12, -12], [0.0, -12, 12]])
    u = pb.update('grpo', z, PY, 2.0, 0.1)[:, 0]
    pi = 1 / (1 + np.exp(-z[:, 0]))
    ks = np.arange(G + 1)
    Ek = np.array([sum(math.comb(G, k) * p ** k * (1 - p) ** (G - k) * math.sqrt(k * (G - k)) for k in ks) for p in pi])
    pred = math.sqrt((G - 1) / G) * Ek * (2 * eta[:, 0] - 1) / G
    print('single-coordinate identity: enum', np.round(u, 6), 'formula', np.round(pred, 6), flush=True)
    return {'rloo_vs_exact_max_err': err, 'identity_enum': u.tolist(), 'identity_formula': pred.tolist()}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', default='check,e1,e2,e3')
    ap.add_argument('--G', type=int, nargs='+', default=[4, 8])
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--pop', type=int, default=300)
    ap.add_argument('--out', default='')
    ap.add_argument('--corr', nargs='+', default=['indep', 'latent'])
    ap.add_argument('--nus', type=float, nargs='+', default=[0.05, 0.2, 0.5])
    ap.add_argument('--alphas', type=float, nargs='+', default=[0.05, 0.1, 0.2, 0.3])
    ap.add_argument('--pab', type=float, default=0.9, help='latent model: P(abnormal study)')
    a = ap.parse_args()
    R = {}
    for e in a.exp.split(','):
        R[e] = {'check': lambda: rloo_check(), 'e1': lambda: e1(a), 'e2': lambda: e2(a), 'e3': lambda: e3(a)}[e]()
    if a.out:
        json.dump(R, open(a.out, 'w'), indent=1)
        print('wrote', a.out)
