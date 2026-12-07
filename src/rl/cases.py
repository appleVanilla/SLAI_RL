"""Real test cases for the report: MedAlign draft vs arbitrated report vs reference, with reader evidence.
Categories: fixed omission (MedAlign all-negative on an abnormal study, arbiter asserts a reference finding),
false alarm introduced on a normal study, and remaining miss. Prints a few of each (deterministic order).
Usage: python cases.py --tag g_cf_n0.05_a0.15_s0 --real real_g_cf_n0.05_a0.15_s0_sample_r2 [--n 4]
"""
import json, argparse, random
import numpy as np
import torch
from arb_rl import A, D, F13, NF, load_split
from realize import decisions

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--real', required=True)
ap.add_argument('--n', type=int, default=4)
a = ap.parse_args()
S, dec = decisions(a.tag)
items = {x['id']: x for x in json.load(open(f'{D}/test.json'))}
real = {json.loads(l)['question_id']: json.loads(l)['text'] for l in open(f'{A}/{a.real}.preds.jsonl')}
from report_reward import CheXbert
cx = CheXbert(device='cuda' if torch.cuda.is_available() else 'cpu')
ids = S['ids']
L = dict(zip(ids, cx.label([real[i] for i in ids])))
cats = {'fixed_omission': [], 'new_false_alarm': [], 'still_missed': []}
for k, i in enumerate(ids):
    ref = {F13[j] for j in range(13) if S['Y'][k, j] > 0}
    drf = {F13[j] for j in range(13) if S['D'][k, j] > 0}
    out = set(L[i]) & set(F13)
    if ref and not drf and (out & ref):
        cats['fixed_omission'].append(k)
    elif bool(S['N'][k]) and out and not drf:
        cats['new_false_alarm'].append(k)
    elif ref and not (out & ref):
        cats['still_missed'].append(k)
print({c: len(v) for c, v in cats.items()}, 'of', len(ids))
rng = random.Random(0)
for c, ks in cats.items():
    print(f'\n########## {c}')
    for k in rng.sample(ks, min(a.n, len(ks))):
        i = ids[k]
        ev = sorted(((float(S['P'][k, j]), float(S['Q'][k, j]), F13[j]) for j in range(13)), reverse=True)[:3]
        print(json.dumps({'id': i, 'image': items[i]['image'],
                          'reference_labels': sorted({F13[j] for j in range(13) if S['Y'][k, j] > 0}) or ['No Finding'],
                          'medalign_labels': sorted({F13[j] for j in range(13) if S['D'][k, j] > 0}) or ['(none)'],
                          'arbiter_decision': sorted({F13[j] for j in range(13) if dec[k, j] > 0}) or ['(none)'],
                          'top_reader2_p_reader1_q': [(f, round(p, 2), round(q, 2)) for p, q, f in ev],
                          'reader2_pNF': round(float(S['C'][k]), 2),
                          'reference': items[i]['answer'], 'medalign': S['greedy'][k], 'arbitrated': real[i]}, indent=1))
