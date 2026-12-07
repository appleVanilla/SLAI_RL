"""Arbiter decisions as generator prompts (rl_train --hint_input arb). Train studies get the decisions of the arbiter
trained on the other 2-fold of train (ARB_VAL runs v0_/v1_, honest); test studies get the arbiter trained on all of train.
Usage: python make_arb_hints.py <val tag stem, e.g. rl_pc_n0.05_a0.15_s0> <test tag, e.g. g_inpc_a0.15_s0> <out.json>
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from arb_rl import F13, op

stem, ttag, out = sys.argv[1:4]
H, stats = {}, {}
for k in ['0', '1', '']:
    os.environ['ARB_VAL'] = k
    from realize import decisions
    vtag = stem.format(k=k) if '{k}' in stem else f'v{k}_{stem}'  # e.g. 'g_val{k}_inpc_n0.05_a0.15_s0' (nu_val.py names)
    S, dec = decisions(vtag if k else ttag)
    for i, a, p in zip(S['ids'], dec.tolist(), S['P'].tolist()):
        H[i] = sorted([[F13[j], round(p[j], 2)] for j in range(13) if a[j]], key=lambda x: -x[1])
    stats['fold' + k if k else 'test'] = op(dec, S['Y'], S['N'])
json.dump(H, open(out, 'w'))
print(json.dumps(stats), len(H), 'studies ->', out)