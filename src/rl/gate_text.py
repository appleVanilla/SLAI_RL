"""Language metrics of the umbrella-calibrated edited reports (paper main table).
Same halvings, calibration and gate as gate_reports.py: for NP-RL pc (alpha, seeds 0-2) and halvings r < R, the
evaluation-half report of a study is its saved edit if the study keeps its positive call, and the edit of the
all-negative decision otherwise. Writes, under runs/rl/arb/gtext/, preds files restricted to the evaluation half:
  gated_<tag>_r<r>.preds.jsonl, base_<tag>_r<r>.preds.jsonl (ungated edit), medalign_r<r>.preds.jsonl,
plus zero.preds.jsonl (all-negative edit, full test). report_metrics.py scores each file on its matched subset.
Usage: python gate_text.py [--alpha 0.15] [--R 5]
"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from arb_rl import A, load_split
from diag_theory import load, logits
from nested_umbrella import umbrella_k
from arb_real import Env, load_samples
from report_reward import CheXbert

ap = argparse.ArgumentParser()
ap.add_argument('--alpha', type=float, default=0.15)
ap.add_argument('--R', type=int, default=5)
ap.add_argument('--fam', default='g_inpc')
a = ap.parse_args()
al = a.alpha
O = f'{A}/gtext'
os.makedirs(O, exist_ok=True)
MEDALIGN = f"/mnt/afs/260010240/medhallu/runs/p/llava_{os.environ.get('MH_DATA', 'iuxray-report')}/medalign/final_greedy.preds.jsonl"
te = load_split()['test']
ids = list(te['ids'])
n = len(ids)


def read(fn):
    pr = {json.loads(l)['question_id']: json.loads(l)['text'] for l in open(fn)}
    return [pr[i] for i in ids]


def write(fn, texts, mask):
    with open(fn, 'w') as f:
        for i, t, m in zip(ids, texts, mask):
            if m:
                f.write(json.dumps({'question_id': i, 'text': t}) + '\n')


cx = CheXbert(device='cpu')
env = Env(te, load_samples('test'), cx, repair=2, v2=True, min_n=1)
zero = tuple([0] * 13)
keys0 = [(k, zero) for k in range(n)]
env.run(keys0)
T0 = [env.cache[key][1] for key in keys0]
write(f'{O}/zero.preds.jsonl', T0, [True] * n)
MED = read(MEDALIGN)
info = {}
for s in range(3):
    tag = f'{a.fam}_a{al}_s{s}'
    P = read(f'{A}/real_{tag}_sample_r2v2.preds.jsonl')
    net, cfg = load(tag)
    z = logits(net, te)
    t = cfg.get('gate_logit', cfg.get('thr_logit', 0.0))
    msc = (z.max(-1).values - t).numpy()
    for r in range(a.R):
        cal = np.random.default_rng(1000 + r).permutation(n) < n // 2  # identical halvings to gate_reports.py
        sc = np.sort(msc[cal & te['N'].numpy()])
        k = umbrella_k(len(sc), al)
        tau = float(sc[k - 1]) if k else float('inf')
        keep = msc > max(tau, 0.0)
        ev = ~cal
        G = [p if kp else t0 for p, t0, kp in zip(P, T0, keep)]
        write(f'{O}/gated_{tag}_r{r}.preds.jsonl', G, ev)
        write(f'{O}/base_{tag}_r{r}.preds.jsonl', P, ev)
        if s == 0:
            write(f'{O}/medalign_r{r}.preds.jsonl', MED, ev)
        info[f'{tag}_r{r}'] = {'tau': tau, 'n_eval': int(ev.sum()), 'gated_off_eval': int((~keep & ev).sum())}
        print(tag, r, info[f'{tag}_r{r}'], flush=True)
json.dump(info, open(f'{O}/gate_text_info.json', 'w'), indent=1)
print('GATE_TEXT_DONE', flush=True)
