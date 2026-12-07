"""E1b (Codex round-5 must-fix 1): full posterior -> action curves of the converged tabular policy, with EVERY crossing of
pi_1 = 1/2 reported, three initialisations, a fine lambda grid, and a convergence / stability check.
Known posteriors, exact expected updates (theory_enum.Problem). Per configuration
(G, corr, others, nu, lam, z0, estimator): run S steps, record pi_1 over the eta_1 grid; run 3S more steps, record again.
  crossings: list of (eta, direction) where the final pi_1 curve crosses 1/2 (+1 = starts asserting as eta grows)
  stable: max |pi_1(S) - pi_1(4S)| over the grid < 0.02 and the same crossing count
  curve: final pi_1 over the grid (3 decimals)
Writes runs/rl/arb/theory_e1b.json (or --out). Usage: python theory_e1b.py --workers 64
"""
import os, sys, json, itertools, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import theory_enum as T

GRID = np.round(np.arange(0.02, 0.981, 0.02), 4)
LAMS = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
NUS = [0.02, 0.1, 0.5]
LR = {'grpo': 0.5, 'exact': 4.0}
PB = {}


def prob(G):
    if G not in PB:
        PB[G] = T.Problem(3, G)
    return PB[G]


def crossings(p, x_axis=GRID):
    """crossings of pi = 1/2 against x_axis, which must be the POSTERIOR eta1 (for latent-correlated labels eta1 != GRID;
    Codex round 6). Returns [eta, +1 (starts asserting as eta grows) / -1]."""
    d = p > 0.5
    out = []
    for i in range(1, len(x_axis)):
        if d[i] != d[i - 1]:
            y0, y1 = p[i - 1] - 0.5, p[i] - 0.5
            x = x_axis[i - 1] + (x_axis[i] - x_axis[i - 1]) * (-y0) / (y1 - y0 + 1e-12)
            out.append([round(float(x), 4), 1 if d[i] else -1])
    return out


def one(job):
    G, corr, others, nu, lam, z0, est, S = job
    pb = prob(G)
    th = np.stack([GRID, np.full_like(GRID, others), np.full_like(GRID, others)], 1)
    PY = T.py_indep(th, pb.Ys) if corr == 'indep' else T.py_latent(np.full(len(GRID), 0.9), th, pb.Ys)
    eta1 = PY @ pb.Ys[:, 0]
    Wc = None if est == 'exact' else pb.W(est, lam, nu)
    z = np.full((len(GRID), 3), float(z0))
    curves = []
    for steps in [S, 3 * S]:
        for _ in range(steps):
            z = np.clip(z + LR[est] * pb.update(est, z, PY, lam, nu, Wc), -12, 12)
        curves.append(1 / (1 + np.exp(-z[:, 0])))
    c0, c1 = curves
    cr0, cr1 = crossings(c0, eta1), crossings(c1, eta1)
    return {'G': G, 'corr': corr, 'others': others, 'nu': nu, 'lam': lam, 'z0': z0, 'est': est,
            'eta1': [round(float(x), 4) for x in eta1], 'curve': [round(float(x), 3) for x in c1],
            'curve0': [round(float(x), 3) for x in c0], 'crossings0': cr0,
            'crossings': cr1, 'stable': bool(np.abs(c0 - c1).max() < 0.02 and len(cr0) == len(cr1)),
            'max_change': round(float(np.abs(c0 - c1).max()), 4),
            'co_pi_mean': round(float((1 / (1 + np.exp(-z[:, 1:]))).mean()), 3)}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--out', default='/mnt/afs/260010240/medhallu/runs/rl/arb/theory_e1b.json')
    ap.add_argument('--cache', default='', help='directory of per-job results; finished jobs are skipped (resumable across container restarts)')
    ap.add_argument('--shard', default='0/1', help='i/n: run only every n-th unfinished job starting at i (with --cache; split across machines)')
    a = ap.parse_args()
    si, sn = (int(x) for x in a.shard.split('/'))
    jobs = list(itertools.product([4, 8], ['indep', 'latent'], [0.05, 0.3], NUS, LAMS, [-2.0, 0.0, 2.0], ['grpo', 'exact'], [a.steps]))
    jobs.sort(key=lambda j: -j[0])  # G = 8 first (slowest)
    if a.cache:
        os.makedirs(a.cache, exist_ok=True)
        key = lambda j: '_'.join(str(x) for x in j) + '.json'
        todo = [j for j in jobs if not os.path.exists(os.path.join(a.cache, key(j)))]
        print('cached', len(jobs) - len(todo), 'todo', len(todo), 'shard', a.shard, flush=True)
        todo = todo[si::sn]
        with ProcessPoolExecutor(a.workers) as ex:
            futs = {ex.submit(one, j): j for j in todo}
            for k, fu in enumerate(as_completed(futs)):
                j = futs[fu]
                tmp = os.path.join(a.cache, key(j) + '.tmp')
                json.dump(fu.result(), open(tmp, 'w'))
                os.replace(tmp, os.path.join(a.cache, key(j)))
                if k % 50 == 0:
                    print('done', k + 1, 'of', len(todo), flush=True)
        missing = [j for j in jobs if not os.path.exists(os.path.join(a.cache, key(j)))]
        if missing:
            print('shard finished;', len(missing), 'jobs still missing (other shards)', flush=True)
            sys.exit(0)
        rows = [json.load(open(os.path.join(a.cache, key(j)))) for j in jobs]
    else:
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(one, jobs, chunksize=1))
    json.dump(rows, open(a.out, 'w'))
    print('wrote', a.out, len(rows), 'runs; unstable', sum(not r['stable'] for r in rows), flush=True)
