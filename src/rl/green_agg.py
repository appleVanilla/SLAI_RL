"""Aggregate GREEN per-study results (green_eval.py) into one table with paired bootstrap differences vs a base system.
Usage: python green_agg.py --base MedAlign NAME=path/X.green.jsonl ... [--out runs/rl/arb/green_table.json]
Per system: mean GREEN (parsed studies), significant errors per study by type (a false finding, b missing finding,
c location, d severity, e false comparison, f missing comparison), matched findings per study; also split by
abnormal / normal reference (arb_rl conventions). Paired bootstrap (B = 2000) over the studies all systems share.
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--base', default='MedAlign')
ap.add_argument('--B', type=int, default=2000)
ap.add_argument('--out', default='/mnt/afs/260010240/medhallu/runs/rl/arb/green_table.json')
ap.add_argument('sys', nargs='+')
a = ap.parse_args()

R = {}
for spec in a.sys:
    n, p = spec.split('=', 1)
    R[n] = {}
    for l in open(p):
        r = json.loads(l)
        R[n][r['id']] = r
ids = sorted(set.intersection(*[set(v) for v in R.values()]))
try:
    from arb_rl import load_split
    te = load_split()['test']
    ab = {i: bool(y.any()) for i, y in zip(te['ids'], te['Y'] > 0)}
    nm = {i: bool(x) for i, x in zip(te['ids'], te['N'])}
except Exception as e:  # label split unavailable: overall only
    print('no split labels:', e); ab, nm = {}, {}
print(len(ids), 'shared studies;', {n: len(v) for n, v in R.items()})


def feats(n):
    g = np.array([np.nan if R[n][i]['green'] is None else 100 * R[n][i]['green'] for i in ids])
    E = np.array([[e or 0 for e in R[n][i]['errors']] for i in ids], float)
    m = np.array([R[n][i]['matched'] or 0 for i in ids], float)
    return {'GREEN': g, 'false': E[:, 0], 'missing': E[:, 1], 'sig_errors': E.sum(1), 'matched': m}


F = {n: feats(n) for n in R}
rng = np.random.default_rng(0)
idx = rng.integers(0, len(ids), size=(a.B, len(ids)))
masks = {'all': np.ones(len(ids), bool)}
if ab:
    masks['abnormal'] = np.array([ab.get(i, False) for i in ids])
    masks['normal'] = np.array([nm.get(i, False) for i in ids])
out = {'n_shared': len(ids), 'base': a.base, 'systems': {}}
for n in R:
    out['systems'][n] = {}
    for sub, mk in masks.items():
        row = {}
        for k, v in F[n].items():
            x = v[mk]
            row[k] = round(float(np.nanmean(x)), 3)
            if n != a.base:
                d = v - F[a.base][k]
                bs = [np.nanmean(d[j][mk[j]]) for j in idx]
                row[k + '_diff'] = [round(float(np.nanmean(d[mk])), 3), round(float(np.percentile(bs, 2.5)), 3),
                                    round(float(np.percentile(bs, 97.5)), 3)]
        row['n'] = int(mk.sum())
        out['systems'][n][sub] = row
    s = out['systems'][n]['all']
    print(f"{n:28s} GREEN {s['GREEN']:6.2f} false {s['false']:.3f} missing {s['missing']:.3f} sig {s['sig_errors']:.3f} matched {s['matched']:.2f}"
          + ('' if n == a.base else f"  dGREEN {s['GREEN_diff']} dfalse {s['false_diff']} dmissing {s['missing_diff']}"), flush=True)
json.dump(out, open(a.out, 'w'), indent=1)
print('wrote', a.out)
