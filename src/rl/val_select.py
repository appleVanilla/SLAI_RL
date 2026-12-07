"""Model selection without the test split: arbiters trained on one 2-fold of train and evaluated on the other
(ARB_VAL runs, tags v{0,1}_<method>_<inputs>[_n<nu>]_a<alpha>_s<seed>). For each alpha, rank configurations by held-out
macro-F1 (label space) among those whose held-out FA <= alpha + tol; mean over 2 folds x 3 seeds.
Usage: python val_select.py [tol=2]  -> runs/rl/arb/val_select.json"""
import os, sys, re, json, glob, collections
import numpy as np
A = '/mnt/afs/260010240/medhallu/runs/rl/arb'
tol = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
R = collections.defaultdict(list)
for f in glob.glob(f'{A}/arb_v[01]_*.json'):
    t = os.path.basename(f)[4:-5]
    m = re.match(r'v([01])_(.+)_a([0-9.]+)_s(\d)$', t)
    if not m:
        continue
    d = json.load(open(f))
    R[(m.group(2), float(m.group(3)))].append(d['test'])
out = {}
for al in sorted({k[1] for k in R}):
    rows = []
    for (cfg, a2), L in R.items():
        if a2 != al:
            continue
        mm = {k: float(np.mean([x[k] for x in L])) for k in ['abn_sens', 'normal_FA', 'macroF1_label']}
        mm['n'] = len(L); mm['sd_mF1'] = float(np.std([x['macroF1_label'] for x in L]))
        rows.append((cfg, mm))
    ok = sorted([r for r in rows if r[1]['normal_FA'] <= 100 * al + tol], key=lambda r: -r[1]['macroF1_label'])
    bad = sorted([r for r in rows if r[1]['normal_FA'] > 100 * al + tol], key=lambda r: -r[1]['macroF1_label'])
    print(f'== alpha {al}: feasible (val FA <= {100 * al + tol:.0f})')
    for cfg, mm in ok:
        print(f'   {cfg:22s} n={mm["n"]} sens {mm["abn_sens"]:5.1f} FA {mm["normal_FA"]:5.1f} macroF1 {mm["macroF1_label"]:5.2f} (sd {mm["sd_mF1"]:.2f})')
    for cfg, mm in bad:
        print(f'   [infeasible] {cfg:22s} sens {mm["abn_sens"]:5.1f} FA {mm["normal_FA"]:5.1f} macroF1 {mm["macroF1_label"]:5.2f}')
    out[str(al)] = {'selected': ok[0][0] if ok else None, 'feasible': ok, 'infeasible': bad}
json.dump(out, open(f'{A}/val_select.json', 'w'), indent=1)