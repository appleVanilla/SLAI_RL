"""Synthetic check of the 'sign-vote' proposition (no GPU, numpy only).

Bandit: each study has m findings; finding f has a calibrated posterior eta_f (the policy sees logit eta_f) and
Y_f ~ Bernoulli(eta_f). A study is 'normal' if no finding is positive (we draw a study-level normal flag so that ~40%
of studies are normal, as in IU-Xray). Policy: pi_f = sigmoid(w * logit(eta_f) + b), one shared (w, b).
Reward = the NP Lagrangian of arb_rl.study_reward (sens - nu*FP on abnormal; -lam*alarm - nu*FP on normal).
Credit estimators (G samples per study):
  cf        (a_f - pi_f) * [R(a, f<-1) - R(a, f<-0)]          (ours; unbiased, decision-local)
  grpo      (R - mean_G R) / std_G R  shared by all decisions   (study-level, group-standardised)
  grpo_mean (R - mean_G R)            shared by all decisions   (study-level, no standardisation)
Prediction: grpo's learned assertion threshold sits near eta = 1/2 and does not move with lam;
cf's threshold is near nu*n/(1+nu*n) on abnormal studies and rises with lam.
Prints the learned threshold eta* (pi = 0.5) and the operating point for several lam.
"""
import numpy as np

rng = np.random.default_rng(0)
m, N, G = 13, 4000, 16


def make(n):
    normal = rng.random(n) < 0.4
    # posterior quality: weak evidence (most etas small), a few informative findings per abnormal study
    eta = rng.beta(0.5, 6.0, size=(n, m))
    Y = (rng.random((n, m)) < eta).astype(float)
    Y[normal] = 0.0
    eta = np.where(normal[:, None], eta * 0.5, eta)  # normals look a bit more normal to the evidence
    abn_empty = (~normal) & (Y.sum(1) == 0)  # 'unlabelled' abnormal studies: treat as normal-like (no positive)
    return np.clip(eta, 1e-3, 1 - 1e-3), Y, normal | abn_empty


def reward(a, Y, normal, lam, nu):
    npos = Y.sum(-1)
    tp = (a * Y).sum(-1); fp = (a * (1 - Y)).sum(-1)
    sens = np.where(npos > 0, tp / np.maximum(npos, 1), 0.0)
    alarm = (a.sum(-1) > 0).astype(float)
    return np.where(normal, -lam * alarm - nu * fp, sens - nu * fp)


def train(mode, lam, nu=0.05, steps=3000, bs=64, lr=0.05, seed=0):
    r_ = np.random.default_rng(seed)
    eta, Y, normal = make(N)
    x = np.log(eta / (1 - eta))
    w, b = 1.0, -2.0
    for t in range(steps):
        i = r_.integers(0, N, bs)
        xi, Yi, Ni = x[i], Y[i], normal[i]
        pi = 1 / (1 + np.exp(-(w * xi + b)))  # [bs, m]
        A = (r_.random((bs, G, m)) < pi[:, None, :]).astype(float)
        if mode == 'cf':
            gz = np.zeros((bs, G, m))
            for f in range(m):
                on = A.copy(); on[:, :, f] = 1; off = A.copy(); off[:, :, f] = 0
                D = reward(on, Yi[:, None], Ni[:, None], lam, nu) - reward(off, Yi[:, None], Ni[:, None], lam, nu)
                gz[:, :, f] = (A[:, :, f] - pi[:, None, f]) ** 2 * D
        else:
            R = reward(A, Yi[:, None], Ni[:, None], lam, nu)  # [bs, G]
            adv = R - R.mean(1, keepdims=True)
            if mode == 'grpo':
                adv = adv / (R.std(1, keepdims=True) + 1e-4)
            gz = adv[:, :, None] * (A - pi[:, None, :])
        gz = gz.mean(1)  # [bs, m] gradient wrt z
        w += lr * (gz * xi).mean(); b += lr * gz.mean()
    pi = 1 / (1 + np.exp(-(w * x + b)))
    a = (pi > 0.5).astype(float)
    ab = Y.sum(1) > 0
    sens = ((a * Y).sum(1) / np.maximum(Y.sum(1), 1))[ab].mean() * 100
    fa = (a.sum(1) > 0)[normal].mean() * 100
    thr = 1 / (1 + np.exp(b / w)) if w > 0 else float('nan')  # eta at which pi = 0.5
    return thr, sens, fa, w, b


if __name__ == '__main__':
    print(f"{'mode':10s} {'lam':>5s} {'eta*':>6s} {'sens':>6s} {'FA':>6s}")
    for mode in ['cf', 'grpo', 'grpo_mean']:
        for lam in [0.0, 0.5, 2.0]:
            thr, sens, fa, w, b = train(mode, lam)
            print(f'{mode:10s} {lam:5.1f} {thr:6.3f} {sens:6.1f} {fa:6.1f}   (w={w:.2f}, b={b:.2f})', flush=True)
