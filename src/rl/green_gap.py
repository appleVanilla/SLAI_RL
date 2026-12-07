"""Why do CheXbert recall and GREEN omissions disagree? (review round 1, W1)
For abnormal test studies, compare MedAlign (final_greedy) and the edited NP-RL report (seed 0, alpha 0.15, no
calibration): R = reference findings NP-RL asserts and MedAlign does not (CheXbert, 13 findings). Report GREEN's
per-study matched count and error counts (a false, b missing, c location, d severity) for studies with |R|>=1 and
|R|=0. Writes runs/rl/arb/green_gap.json.
"""
import os, sys, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from arb_rl import A, F13, load_split
from report_reward import CheXbert, LABELS

M = '/mnt/afs/260010240/medhallu'
te = load_split()['test']
ids = list(te['ids'])
cx = CheXbert(device='cpu')
j13 = [LABELS.index(f) for f in F13]


def read(fn):
    pr = {json.loads(l)['question_id']: json.loads(l)['text'] for l in open(fn)}
    return [pr[i] for i in ids]


def lab(T):
    return np.array([[l in s for l in LABELS] for s in cx.label(T, bs=128)])[:, j13]


ref = {x['id']: x['answer'] for x in json.load(open(f'{M}/data_proc/iuxray-report/test.json'))}
Y = lab([ref[i] for i in ids])
LM = lab(read(f'{M}/runs/p/llava_iuxray-report/medalign/final_greedy.preds.jsonl'))
LN = lab(read(f'{A}/real_g_inpc_a0.15_s0_sample_r2v2.preds.jsonl'))
cand = [f for f in glob.glob(f'{M}/runs/**/*.green.jsonl', recursive=True) if 'medalign' in f.lower() or 'final_greedy' in f]
print('MedAlign GREEN candidates:', cand, flush=True)
gm = {json.loads(l)['id']: json.loads(l) for l in open(cand[0])}
gn = {json.loads(l)['id']: json.loads(l) for l in open(f'{A}/real_g_inpc_a0.15_s0_sample_r2v2.green.jsonl')}
abn = Y.any(1)
R = (LN & Y & ~LM).sum(1)
F = (LN & ~Y & ~LM).sum(1)
out = {'medalign_green_file': cand[0], 'n_abnormal': int(abn.sum()),
       'recovered_per_abnormal': float(R[abn].mean()), 'new_false_per_abnormal': float(F[abn].mean()),
       'abnormal_with_recovered': int((abn & (R > 0)).sum())}
for name, msk in [('abn_recovered', abn & (R > 0)), ('abn_none', abn & (R == 0))]:
    rows = [k for k, i in enumerate(ids) if msk[k] and i in gm and i in gn and gm[i]['errors'] and gn[i]['errors']]
    d = {}
    for key, f in [('matched', lambda r: r['matched'] or 0)] + [(e, (lambda q: (lambda r: r['errors'][q] or 0))(q)) for q, e in enumerate(['a_false', 'b_missing', 'c_location', 'd_severity'])]:
        d[key] = [round(float(np.mean([f(gm[ids[k]]) for k in rows])), 3), round(float(np.mean([f(gn[ids[k]]) for k in rows])), 3)]
    d['n'] = len(rows)
    d['chexbert_recovered_mean'] = round(float(R[rows].mean()), 3) if rows else None
    d['chexbert_new_false_mean'] = round(float(F[rows].mean()), 3) if rows else None
    out[name] = d
print(json.dumps(out, indent=1), flush=True)
json.dump(out, open(f'{A}/green_gap.json', 'w'), indent=1)
