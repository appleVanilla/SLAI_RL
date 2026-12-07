"""Report diagnostics.
(A) Exploration: can on-policy sampling find the reference findings?  For abnormal studies: greedy sensitivity,
    mean sampled sensitivity, pass@G (best sample) sensitivity, fraction of studies where >=1 sample names >=1 true
    finding. For normal studies: greedy / mean / best false-alarm.
(B) Visual evidence: linear probes (logistic regression, train split -> test split) on pooled image features of
    (i) the LLaVA-Med vision tower (CLIP ViT-L/14-336, penultimate layer, mean of patches) and (ii) UniMed-CLIP
    (MedAlign's expert; last block, mean of patches). Per-label AUROC for labels with >= 15 test positives.
Usage: python diag_report.py --adapter <medalign_report_dir> --out <json> [--items test|<fold.json>] [--n_abn 150]
"""
import os, sys, json, argparse, random, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pilot'))
import numpy as np
import torch
import common as C
from common import load_json, seed_all, AFS
from backend import get_backend
from eval_report import load_model_with_adapter
from report_reward import CheXbert, clinical, LABELS

ap = argparse.ArgumentParser()
ap.add_argument('--adapter', required=True)
ap.add_argument('--items', default='test')
ap.add_argument('--n_abn', type=int, default=150)
ap.add_argument('--n_norm', type=int, default=80)
ap.add_argument('--G', type=int, default=16)
ap.add_argument('--probe', type=int, default=1)
ap.add_argument('--out', required=True)
a = ap.parse_args()
seed_all(0)
d = f'{AFS}/data_proc/iuxray-report'
be = get_backend('llava', suffix=False)
model = load_model_with_adapter(be, a.adapter)
cx = CheXbert()
items = load_json(f'{d}/test.json') if a.items == 'test' else load_json(a.items)
REF = dict(zip([x['id'] for x in items], cx.label([x['answer'] for x in items])))
abn = [x for x in items if REF[x['id']] != {'No Finding'} and REF[x['id']]]
nor = [x for x in items if REF[x['id']] == {'No Finding'}]
rng = random.Random(0)
rng.shuffle(abn); rng.shuffle(nor)
sel = abn[:a.n_abn] + nor[:a.n_norm]
res = []
t0 = time.time()
for s in range(0, len(sel), 4):
    ch = sel[s:s + 4]
    its = [be.make(it, f'{d}/images', 'image') for it in ch]
    _, gt = be.generate(model, its, max_new_tokens=160, do_sample=False)
    _, sm = be.generate(model, its, max_new_tokens=160, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                        num_return_sequences=a.G)
    lg = cx.label(gt)
    ls = cx.label(sm)
    for i, it in enumerate(ch):
        P = REF[it['id']]
        g = clinical(lg[i], P)
        ss = [clinical(m, P) for m in ls[i * a.G:(i + 1) * a.G]]
        res.append({'id': it['id'], 'abn': P != {'No Finding'}, 'P': sorted(P), 'greedy_sens': g[1], 'greedy_alarm': g[2],
                    'mean_sens': float(np.mean([x[1] for x in ss])), 'max_sens': max(x[1] for x in ss),
                    'mean_alarm': float(np.mean([x[2] for x in ss])), 'min_alarm': min(x[2] for x in ss),
                    'any_hit': any(len(m & (P - {'No Finding'})) > 0 for m in ls[i * a.G:(i + 1) * a.G]),
                    'greedy_hit': len(lg[i] & (P - {'No Finding'})) > 0})
    print(f'{len(res)}/{len(sel)} {time.time() - t0:.0f}s', flush=True)
A = [r for r in res if r['abn']]
N = [r for r in res if not r['abn']]
m = lambda L, k: 100 * float(np.mean([r[k] for r in L])) if L else None
summ = {'abnormal': {k: m(A, k) for k in ['greedy_sens', 'mean_sens', 'max_sens', 'greedy_hit', 'any_hit']},
        'normal': {k: m(N, k) for k in ['greedy_alarm', 'mean_alarm', 'min_alarm']}, 'n_abn': len(A), 'n_norm': len(N),
        'G': a.G}
print('EXPLORATION', json.dumps(summ), flush=True)

probe = {}
if a.probe:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from expert import load_expert
    tr = load_json(f'{d}/train.json')
    te = load_json(f'{d}/test.json')
    Ytr = cx.label([x['answer'] for x in tr])
    Yte = cx.label([x['answer'] for x in te])
    ex = load_expert()
    vt = model.get_vision_tower()

    @torch.no_grad()
    def feats(L):
        fl, fe = [], []
        for s in range(0, len(L), 32):
            px = torch.stack([C.load_image_tensor(os.path.join(f'{d}/images', x['image']), be.ip, model.config)
                              for x in L[s:s + 32]]).cuda()
            out = vt.vision_tower(px.to(device=vt.device, dtype=vt.dtype), output_hidden_states=True)
            fl.append(out.hidden_states[-2][:, 1:].float().mean(1).cpu())
            f, _ = ex(px.half())
            fe.append(f.float().mean(1).cpu())
        return torch.cat(fl).numpy(), torch.cat(fe).numpy()
    Ltr, Etr = feats(tr)
    Lte, Ete = feats(te)
    for name, Xtr, Xte in [('llava_vit', Ltr, Lte), ('unimed_clip', Etr, Ete)]:
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr_, Xte_ = (Xtr - mu) / sd, (Xte - mu) / sd
        probe[name] = {}
        for lab in LABELS:
            ytr = np.array([lab in y for y in Ytr]); yte = np.array([lab in y for y in Yte])
            if ytr.sum() < 10 or yte.sum() < 15:
                continue
            clf = LogisticRegression(C=0.05, max_iter=2000, class_weight='balanced').fit(Xtr_, ytr)
            probe[name][lab] = {'auroc': float(roc_auc_score(yte, clf.decision_function(Xte_))), 'n_pos_test': int(yte.sum())}
        print('PROBE', name, json.dumps({k: round(v['auroc'], 3) for k, v in probe[name].items()}), flush=True)
json.dump({'args': vars(a), 'exploration': summ, 'probe': probe, 'per_study': res}, open(a.out, 'w'), indent=1)
