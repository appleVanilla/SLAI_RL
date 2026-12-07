"""Nested held-out model selection for the expert-evidence (pc) decision layers (Codex review round 4, item 4).

ARB_VAL in arb_rl.py partitions training studies whose reader-2 features were cross-fitted on the SAME 2-fold split:
when fold A is held out, the features of the arbiter-training fold B came from a probe fitted on A, so the validation
labels leak into training features. Here every quantity is refitted inside the training part:
  for each outer fold V (f0of2 / f1of2 of the training split), T = the other fold;
    inner 2-fold split of T (seeded): probe fitted on one inner half -> features of the other half (honest T features);
    probe fitted on all of T -> features of V;
    decision layers trained on T, evaluated on V.
Probe: UniMed-CLIP mean-pooled patch features (second_reader cache), standardised, L2 logistic regression C = 0.05,
balanced classes; 13 findings + No Finding (as second_reader.fit). Only the pc inputs are used (reader 1 is masked).
Selection rule (as val_select.py): best mean held-out macro-F1 among configurations with mean held-out FA <= alpha + 2.
Writes runs/rl/arb/nested_val.json.
"""
import os, sys, json, argparse, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from concurrent.futures import ProcessPoolExecutor

AFS = '/mnt/afs/260010240/medhallu'
D = f'{AFS}/data_proc/iuxray-report'
A = f'{AFS}/runs/rl/arb'
CACHE = f'{AFS}/runs/rl/second_reader/feats.pt'

CONFIGS = {  # name -> (mode, nu, epochs, extra)
    'nprl_cf': ('rl', 0.05, 20, {}),
    'exact': ('exact', 0.05, 20, {}),
    'rloo': ('rloo', 0.05, 20, {}),
    'grpo': ('grpo', 0.05, 20, {}),
    'cgrpo_n0.1': ('cgrpo', 0.1, 30, {}),
    'cgrpo_n0.2': ('cgrpo', 0.2, 30, {}),
    'sup_np': ('sup_np', 0.05, 30, {}),
    'plugin2': ('sup_np2', 0.05, 30, {}),
}


def fit_probe(X, Y):
    from sklearn.linear_model import LogisticRegression
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = (X - mu) / sd
    W, b = np.zeros((Y.shape[1], X.shape[1])), np.full(Y.shape[1], -10.0)
    for j in range(Y.shape[1]):
        if Y[:, j].sum() >= 5:
            c = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit(Xs, Y[:, j])
            W[j], b[j] = c.coef_[0], c.intercept_[0]
    return lambda Xn: 1 / (1 + np.exp(-(((Xn - mu) / sd) @ W.T + b)))


def build(seed_inner=0):
    st = torch.load(f'{A}/feats.pt', weights_only=False)
    items = {x['id']: x for x in json.load(open(f'{D}/train.json'))}
    feats = torch.load(CACHE)
    sp = np.array(st['split'])
    tr = np.where(sp == 'train')[0]
    ids = [st['ids'][i] for i in tr]
    X = torch.stack([feats[items[i]['image']] for i in ids]).numpy().astype(np.float64)
    Y13 = np.array(st['Y'])[tr]
    YNF = np.array(st['YNF'])[tr]
    Yp = np.concatenate([Y13, YNF[:, :1]], 1) > 0  # 13 findings + No Finding (normal reference)
    fold0 = {x['id'] for x in json.load(open(f'{D}/folds/f0of2.json'))}
    in0 = np.array([i in fold0 for i in ids])
    out = {}
    for vk, vmask in [('0', in0), ('1', ~in0)]:
        T, V = np.where(~vmask)[0], np.where(vmask)[0]
        rng = np.random.default_rng(seed_inner)
        half = rng.permutation(len(T)) < len(T) // 2
        PT = np.zeros((len(T), 14))
        for m in [half, ~half]:  # inner cross-fit inside T
            pr = fit_probe(X[T[~m]], Yp[T[~m]])
            PT[m] = pr(X[T[m]])
        PV = fit_probe(X[T], Yp[T])(X[V])
        mk = lambda idx, P: dict(P=torch.tensor(P[:, :13], dtype=torch.float32), C=torch.tensor(P[:, 13], dtype=torch.float32),
                                 Q=torch.zeros(len(idx), 13), D=torch.zeros(len(idx), 13),
                                 Y=torch.tensor(Y13[idx], dtype=torch.float32), N=torch.tensor(YNF[idx, 0] > 0),
                                 U=torch.tensor(YNF[idx, 1] > 0))
        out[vk] = (mk(T, PT), mk(V, PV))
        from sklearn.metrics import roc_auc_score
        au = [roc_auc_score(Yp[V, j], PV[:, j]) for j in range(13) if Yp[V, j].sum() >= 10]
        print(f'fold {vk}: T {len(T)} V {len(V)}; V mean AUROC (findings with >= 10 positives) {np.mean(au):.3f}', flush=True)
    return out


def one(job):
    import arb_rl
    vk, name, alpha, seed = job
    mode, nu, ep, extra = CONFIGS[name]
    torch.set_num_threads(2)
    S = DATA[vk]
    a = argparse.Namespace(mode=mode, alpha=alpha, nu=nu, lam0=0.5, lam_lr=0.05, lam_max=5.0, G=16, bs=64, epochs=ep,
                           lr=3e-3, hidden=32, pos_w=3.0, keep_draft=1, bias0=-2.0, inputs='pc', pre_epochs=0,
                           pre_pos_w=4.0, rl_lr=1e-3, seed=seed, unl_w=1.0, **extra)
    try:
        dec = arb_rl.fit(a, S[0], log=False)
    except SystemExit as e:
        return {'fold': vk, 'cfg': name, 'alpha': alpha, 'seed': seed, 'error': str(e)}
    with torch.no_grad():
        o = arb_rl.op(dec(S[1]['P'], S[1]['Q'], S[1]['D'], S[1]['C']), S[1]['Y'], S[1]['N'])
    return {'fold': vk, 'cfg': name, 'alpha': alpha, 'seed': seed, **o}


DATA = None

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=24)
    ap.add_argument('--seeds', type=int, default=3)
    a = ap.parse_args()
    DATA = build()
    jobs = list(itertools.product(['0', '1'], CONFIGS, [0.1, 0.15, 0.2], range(a.seeds)))
    with ProcessPoolExecutor(a.workers) as ex:  # fork: workers inherit DATA
        rows = list(ex.map(one, jobs))
    res = {'rows': rows, 'selected': {}}
    for alpha in [0.1, 0.15, 0.2]:
        agg = {}
        for name in CONFIGS:
            R = [r for r in rows if r['cfg'] == name and r['alpha'] == alpha and 'error' not in r]
            if R:
                agg[name] = {k: round(float(np.mean([r[k] for r in R])), 2) for k in ['macroF1_label', 'normal_FA', 'abn_sens']}
                agg[name]['n'] = len(R)
        feas = {k: v for k, v in agg.items() if v['normal_FA'] <= 100 * alpha + 2}
        sel = max(feas, key=lambda k: feas[k]['macroF1_label']) if feas else None
        res['selected'][str(alpha)] = {'selected': sel, 'table': agg}
        print('ALPHA', alpha, 'selected', sel, json.dumps(agg), flush=True)
    json.dump(res, open(f'{A}/nested_val.json', 'w'), indent=1)
    print('wrote', f'{A}/nested_val.json')
