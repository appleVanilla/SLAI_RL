"""Summarise the arbiter grid (runs/rl/arb/arb_g_*.json): mean +- std over seeds of train FA and the test operating
point (abnormal sensitivity, any-hit, normal false alarm, label-space macro-F1)."""
import json, glob, re, collections
import numpy as np

A = '/mnt/afs/260010240/medhallu/runs/rl/arb'
groups = collections.defaultdict(list)
for fn in sorted(glob.glob(f'{A}/arb_g_*.json')):
    tag = fn.split('/arb_')[-1][:-5]
    base = re.sub(r'_s\d+$', '', tag)
    groups[base].append(json.load(open(fn)))
print(f"{'config':24s} n  trainFA | test: abn_sens  any_hit  normal_FA  macroF1")
for base in sorted(groups):
    R = groups[base]
    f = lambda k, s: np.array([r[s][k] for r in R])
    def ms(k, s='test'):
        x = f(k, s); return f'{x.mean():5.1f}+-{x.std():3.1f}'
    print(f"{base:24s} {len(R)}  {f('normal_FA', 'train').mean():5.1f} | {ms('abn_sens')} {ms('abn_any_hit')} {ms('normal_FA')} {ms('macroF1_label')}")
