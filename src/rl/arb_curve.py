"""Do two readers rank findings better than one? Matched-operating-point comparison of per-finding scores.
For each score function s_f(study) (higher = more likely), the decision is a_f = 1[s_f > t] OR draft_f, with one
global t swept so that the deterministic normal false-alarm rate hits a target. Reports label-space abnormal
sensitivity / macro-F1 on the test split at each target, and per-finding AUROC on test.
Scores: reader 2 (probe p), reader 1 (self-consistency q), logistic double reading fitted on the TRAINING split
(honest features) with inputs [logit p, q, draft], per finding.
"""
import sys, json
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
sys.path.insert(0, '/mnt/afs/260010240/medhallu/src/rl')
from arb_rl import op, F13

st = torch.load('/mnt/afs/260010240/medhallu/runs/rl/arb/feats.pt', weights_only=False)
sp = np.array(st['split']); tr, te = sp == 'train', sp == 'test'
P, Q, Dd, Y, YNF = st['P'], st['Q'], st['D'], st['Y'], st['YNF']
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def feats(m, j):
    return np.stack([lg(P[m, j]), Q[m, j], Dd[m, j], lg(P[m, j]) * Q[m, j]], 1)


S = {'reader2_p': P[te], 'reader1_q': Q[te] + 0.01 * Dd[te], 'avg': (lg(P[te]) + lg(np.clip(Q[te], 0.03, 0.97))) / 2}
dbl = np.zeros_like(P[te])
for j in range(13):
    if Y[tr, j].sum() >= 5:
        clf = LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced').fit(feats(tr, j), Y[tr, j])
        dbl[:, j] = clf.decision_function(feats(te, j))
    else:
        dbl[:, j] = -10
S['double_lr'] = dbl
Yt, Nt, Dt = torch.tensor(Y[te]), torch.tensor(YNF[te, 0]) > 0, torch.tensor(Dd[te])
print('draft', op(Dt, Yt, Nt))
au = {}
for name, s in S.items():
    au[name] = {F13[j]: round(roc_auc_score(Y[te, j], s[:, j]), 3) for j in range(13) if 10 <= Y[te, j].sum()}
    au[name]['mean'] = round(float(np.mean(list(au[name].values()))), 3)
print('AUROC', json.dumps(au))
for target in [0.20, 0.25, 0.30, 0.35]:
    row = {}
    for name, s in S.items():
        best = None
        for t in np.quantile(s, np.linspace(0.5, 0.999, 300)):
            a = torch.tensor(((s > t) | (Dd[te] > 0)).astype(np.float32))
            o = op(a, Yt, Nt)
            if o['normal_FA'] <= 100 * target and (best is None or o['macroF1_label'] > best['macroF1_label']):
                best = o
        row[name] = best
    print('FA<=', target, json.dumps(row))
