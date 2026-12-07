"""Run the preregistered estimator grid (prereg/PREREG_ESTIMATORS.md) on the pc inputs. Resumable: a job whose
runs/rl/arb/arb_<tag>.json exists is skipped. --shard i/n splits the job list across machines (CCI quota: 8 CPUs).
  grid : est in {rloo, exact, a2c, ppo, bstd, grpo, cgrpo} x alpha in {0.1, 0.15, 0.2} x seeds 0-9 -> g_<est>pc_a<alpha>_s<seed>
  fixed: est in {rloo, a2c, ppo, bstd, grpo} x lambda in {0.1, 1.0, 5.0} x seeds 0-2 (no dual ascent) -> g_fix_<est>pc_l<lambda>_s<seed>
Usage: python est_grid.py [--shard 0/2] [--workers 8] [--check]"""
import os, sys, json, argparse, subprocess, itertools
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
A = '/mnt/afs/260010240/medhallu/runs/rl/arb'
PY = sys.executable


def jobs(sfx=''):
    if sfx:  # prereg Amendment 1, A2: second evidence model (feats<sfx>.pt); H1/H2 grid + references, no fixed-lambda runs
        J = []
        for est, al, s in itertools.product(['rloo', 'exact', 'a2c', 'ppo', 'bstd', 'grpo', 'cgrpo'], [0.1, 0.15, 0.2], range(10)):
            nu, ep = (0.2, 30) if est == 'cgrpo' else (0.05, 20)
            J.append((f'g_{est}pc{sfx}_a{al}_s{s}', ['--mode', est, '--alpha', str(al), '--nu', str(nu), '--epochs', str(ep), '--seed', str(s)]))
        for al, s in itertools.product([0.1, 0.15, 0.2], range(10)):
            J.append((f'g_inpc{sfx}_a{al}_s{s}', ['--mode', 'rl', '--alpha', str(al), '--nu', '0.05', '--epochs', '20', '--seed', str(s)]))
            J.append((f'g_np2pc{sfx}_n0.05_a{al}_s{s}', ['--mode', 'sup_np2', '--alpha', str(al), '--nu', '0.05', '--epochs', '30', '--seed', str(s)]))
        return J
    J = []
    for est, al, s in itertools.product(['rloo', 'exact', 'a2c', 'ppo', 'bstd', 'grpo', 'cgrpo'], [0.1, 0.15, 0.2], range(10)):
        nu, ep = (0.2, 30) if est == 'cgrpo' else (0.05, 20)
        J.append((f'g_{est}pc_a{al}_s{s}', ['--mode', est, '--alpha', str(al), '--nu', str(nu), '--epochs', str(ep), '--seed', str(s)]))
    for al, s in itertools.product([0.1, 0.15, 0.2], range(10)):  # complete the references to 10 seeds per alpha (same settings)
        J.append((f'g_inpc_a{al}_s{s}', ['--mode', 'rl', '--alpha', str(al), '--nu', '0.05', '--epochs', '20', '--seed', str(s)]))
        J.append((f'g_np2pc_n0.05_a{al}_s{s}', ['--mode', 'sup_np2', '--alpha', str(al), '--nu', '0.05', '--epochs', '30', '--seed', str(s)]))
    for est, lam, s in itertools.product(['rloo', 'a2c', 'ppo', 'bstd', 'grpo'], [0.1, 1.0, 5.0], range(3)):
        J.append((f'g_fix_{est}pc_l{lam}_s{s}', ['--mode', est, '--alpha', '0.15', '--nu', '0.05', '--epochs', '20', '--seed', str(s),
                                                 '--lam0', str(lam), '--lam_lr', '0']))
    return J


FEATS = ''


def run(job):
    tag, args = job
    env = dict(os.environ, ARB_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', ARB_FEATS=FEATS)
    p = subprocess.run([PY, '-u', os.path.join(HERE, 'arb_rl.py'), 'train', '--tag', tag, '--inputs', 'pc'] + args,
                       capture_output=True, text=True, env=env, cwd=HERE)
    ok = os.path.exists(f'{A}/arb_{tag}.json')
    return tag, ok, (p.stdout.strip().splitlines() or [''])[-1][:200] if ok else (p.stderr or p.stdout)[-600:]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--feats', default='', help='feature-file suffix (e.g. _llv); sets ARB_FEATS and the tag suffix')
    a = ap.parse_args()
    FEATS = a.feats
    J = jobs(a.feats)
    todo = [j for j in J if not os.path.exists(f'{A}/arb_{j[0]}.json')]
    if a.check:
        import glob
        for p in ['g_inpc_a0.1', 'g_inpc_a0.15', 'g_inpc_a0.2', 'g_np2pc_n0.05_a0.1', 'g_np2pc_n0.05_a0.15', 'g_np2pc_n0.05_a0.2']:
            print(p, len(glob.glob(f'{A}/arb_{p}_s*.json')), 'json', len(glob.glob(f'{A}/arb_{p}_s*.pt')), 'pt')
        print('grid jobs', len(J), 'todo', len(todo))
        sys.exit(0)
    si, sn = (int(x) for x in a.shard.split('/'))
    todo = todo[si::sn]
    print('todo', len(todo), 'shard', a.shard, flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run, j) for j in todo]
        for k, fu in enumerate(as_completed(futs)):
            tag, ok, msg = fu.result()
            print(k + 1, '/', len(todo), tag, 'OK' if ok else 'FAIL', msg if not ok else '', flush=True)
    print('EST_GRID_DONE', a.shard, flush=True)
