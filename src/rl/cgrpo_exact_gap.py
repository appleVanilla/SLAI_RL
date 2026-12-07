import sys, itertools, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'E:/hku/medhallu/src/rl')
import cgrpo_isolate as C

def go(job):
    F, mode, nu, lam, seed = job
    Y, Nn = C.population(F, 100 + seed)
    z = np.full((C.S, F), -2.0); m_, v_ = np.zeros_like(z), np.zeros_like(z)
    for t in range(1, 6001):
        g = C.exact_grad(z, Y, Nn, lam, nu, mode)
        m_ = .9 * m_ + .1 * g; v_ = .999 * v_ + .001 * g * g
        z = np.clip(z + .05 * (m_ / (1 - .9 ** t)) / (np.sqrt(v_ / (1 - .999 ** t)) + 1e-8), -10, 10)
    B = 1 - Nn; w = Y / np.maximum(Y.sum(-1, keepdims=True), 1) if mode == 'norm' else Y
    m = (B[..., None] * w).mean(1) - nu * (1 - Y).mean(1); c = lam * Nn.mean(1)
    a = z > 0; val = (a * m).sum(1) - c * a.any(1); opt = np.maximum(0, np.clip(m, 0, None).sum(1) - c)
    gap = opt - val
    silent = (~a.any(1)) & (opt > 1e-12) & (m.max(1) < c)
    alarmed_subopt = a.any(1) & (gap > 1e-9)
    return gap.sum(), gap[silent].sum(), gap[alarmed_subopt].sum(), int(alarmed_subopt.sum())

if __name__ == '__main__':
    jobs = list(itertools.product([3, 6, 13], ['norm', 'count'], [0.05, 0.2], [0.25, 1.0, 4.0], range(3)))
    with ProcessPoolExecutor(12) as ex:
        R = list(ex.map(go, jobs))
    tot = sum(r[0] for r in R); sil = sum(r[1] for r in R); al = sum(r[2] for r in R)
    print('runs', len(R), 'total gap', round(tot, 4), 'silent-local share', round(sil / tot, 4), 'alarmed-suboptimal share', round(al / tot, 4))
    print('min per-run silent share', min((r[1] / r[0]) if r[0] > 1e-9 else 1 for r in R), 'max alarmed-subopt states in a run', max(r[3] for r in R))