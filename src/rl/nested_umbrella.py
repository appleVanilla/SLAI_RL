"""NP-umbrella gate on top of every trained decision layer, evaluated in the nested design of nested_val.py.

Finding of nested_val.py: dual ascent / threshold search control the FA of the *training-feature* distribution, but the
deployed features come from a probe refitted on more data, and every FA-controlled method overshoots alpha by 4-6
points on the held-out fold. Fix (Neyman-Pearson umbrella algorithm, Tong, Feng & Li 2018): calibrate a study-level
gate on labelled normal studies drawn from the deployment feature distribution.
  study score m(s) = max_f z_f(s) - t, where the base decision alarms iff m > 0 (t = the method's logit threshold, or
  its study gate for the two-threshold plug-in);
  on n calibration normals with sorted scores m_(1) <= ... <= m_(n), tau = m_(k*), k* = min{k : sum_{j=k}^{n}
  C(n,j) (1-alpha)^j alpha^(n-j) <= delta}; final decision a' = a AND 1[m > max(tau, 0)].
  Then P(FA(a') > alpha) <= delta over the calibration draw (the gate only removes alarms).
Design: outer fold V of the training split (features from a probe fitted on T only); V is split at random into a
calibration half (normals only are used) and an evaluation half; 5 random splits x 2 folds x 3 training seeds.
Reports, per method and alpha: evaluation FA, sensitivity, macro-F1, the share of (fold, seed, split) runs with
FA > alpha (should be <= delta), and the gate's effect. Writes runs/rl/arb/nested_umbrella.json.
"""
import os, sys, json, argparse, itertools, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor
import nested_val as NV

DELTA = 0.05


def umbrella_k(n, alpha, delta=DELTA):
    """smallest 1-based order statistic index k with P(Bin(n, 1-alpha) >= k) <= delta; None if n is too small."""
    for k in range(1, n + 1):
        tail = sum(math.comb(n, j) * (1 - alpha) ** j * alpha ** (n - j) for j in range(k, n + 1))
        if tail <= delta:
            return k
    return None


def one(job):
    import arb_rl
    vk, name, alpha, seed = job
    mode, nu, ep, extra = NV.CONFIGS[name]
    torch.set_num_threads(2)
    T, V = NV.DATA[vk]
    a = argparse.Namespace(mode=mode, alpha=alpha, nu=nu, lam0=0.5, lam_lr=0.05, lam_max=5.0, G=16, bs=64, epochs=ep,
                           lr=3e-3, hidden=32, pos_w=3.0, keep_draft=1, bias0=-2.0, inputs='pc', pre_epochs=0,
                           pre_pos_w=4.0, rl_lr=1e-3, seed=seed, unl_w=1.0, **extra)
    try:
        dec = arb_rl.fit(a, T, log=False)
    except SystemExit as e:
        return [{'fold': vk, 'cfg': name, 'alpha': alpha, 'seed': seed, 'error': str(e)}]
    with torch.no_grad():
        z = dec.net(V['P'], V['Q'], V['D'], V['C'])
        base = dec(V['P'], V['Q'], V['D'], V['C'])
    t = dec.info.get('gate_logit', dec.info.get('thr_logit', 0.0))
    m = z.max(-1).values - t  # base alarms iff m > 0
    assert bool(((base.sum(-1) > 0) == (m > 0)).all()), 'study score inconsistent with the base decisions'
    out = []
    n = len(m)
    for r in range(5):
        cal = np.random.default_rng(100 + r).permutation(n) < n // 2
        calN = torch.tensor(cal) & V['N']
        ev = torch.tensor(~cal)
        sc = np.sort(m[calN].numpy())
        k = umbrella_k(len(sc), alpha)
        tau = float(sc[k - 1]) if k is not None else float('inf')
        gated = base * (m > max(tau, 0.0)).float().unsqueeze(-1)
        Ve = {kk: (vv[ev] if torch.is_tensor(vv) else vv) for kk, vv in V.items()}
        o_base = arb_rl.op(base[ev], Ve['Y'], Ve['N'])
        o_gate = arb_rl.op(gated[ev], Ve['Y'], Ve['N'])
        out.append({'fold': vk, 'cfg': name, 'alpha': alpha, 'seed': seed, 'split': r, 'n_cal_normals': len(sc),
                    'k': k, 'tau': round(tau, 4), 'base': o_base, 'gated': o_gate})
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--est', action='store_true', help='estimator comparison on pc (PREREG_ESTIMATORS.md H3): adds a2c / ppo / bstd, writes nested_umbrella_est.json')
    a = ap.parse_args()
    if a.est:
        NV.CONFIGS.update({'a2c': ('a2c', 0.05, 20, {}), 'ppo': ('ppo', 0.05, 20, {}), 'bstd': ('bstd', 0.05, 20, {})})
    NV.DATA = NV.build()
    jobs = list(itertools.product(['0', '1'], NV.CONFIGS, [0.1, 0.15, 0.2], range(a.seeds)))
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for rs in ex.map(one, jobs) for r in rs]
    res = {'delta': DELTA, 'rows': rows, 'summary': {}}
    for alpha in [0.1, 0.15, 0.2]:
        tab = {}
        for name in NV.CONFIGS:
            R = [r for r in rows if r['cfg'] == name and r['alpha'] == alpha and 'error' not in r]
            if not R:
                continue
            g = lambda which, k: round(float(np.mean([r[which][k] for r in R])), 2)
            tab[name] = {'base_FA': g('base', 'normal_FA'), 'base_sens': g('base', 'abn_sens'), 'base_macroF1': g('base', 'macroF1_label'),
                         'gated_FA': g('gated', 'normal_FA'), 'gated_sens': g('gated', 'abn_sens'), 'gated_macroF1': g('gated', 'macroF1_label'),
                         'gated_FA_violation_pct': round(100 * float(np.mean([r['gated']['normal_FA'] > 100 * alpha for r in R])), 1),
                         'n_runs': len(R)}
        res['summary'][str(alpha)] = tab
        print('ALPHA', alpha, flush=True)
        for k_, v in tab.items():
            print(f'  {k_:12s}', json.dumps(v), flush=True)
    OUT = f'{NV.A}/nested_umbrella_est.json' if a.est else f'{NV.A}/nested_umbrella.json'
    json.dump(res, open(OUT, 'w'), indent=1)
    print('wrote', OUT)
