"""Second reader: UniMed-CLIP linear probes for the 13 CheXbert findings + No Finding (IU-Xray).

Cross-fitted like the policy: the probe used on fold k is fitted on the other folds only, so its predictions on the
fold the RL policy explores are honest. A full-train probe is also fitted (for test-set diagnostics).
Features: mean-pooled last-block patch features of MedAlign's expert (src/pilot/expert.py), standardised.
Output: models/second_reader/iuxray_{full,minus_f0of2,minus_f1of2}.pt  (W [14, 1024], b [14], mu, sd, labels)
        + per-image cache runs/rl/second_reader/feats.pt  ({image_path: feature})
Usage: python second_reader.py fit           # extract features, fit probes, report held-out AUROC
       (library) SecondReader(name).probs(image_paths) -> [N, 14] probabilities
"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pilot'))
import numpy as np
import torch

AFS = '/mnt/afs/260010240/medhallu'
DATA = os.environ.get('MH_DATA', 'iuxray-report')  # dataset switch; unset = IU-Xray (all paths unchanged)
D = f'{AFS}/data_proc/{DATA}'
PFX = 'iuxray' if DATA == 'iuxray-report' else DATA.split('-')[0]  # probe file prefix: iuxray_* / mimic_*
OUTD = f'{AFS}/models/second_reader'
# evidence encoder: '' = UniMed-CLIP (MedAlign's expert; default), 'llv' = LLaVA-Med v1.5 vision tower (general-domain
# CLIP ViT-L/14-336, the LVLM's own frozen encoder; prereg Amendment 1, A2). Selected by the environment variable SR_ENC.
ENC = os.environ.get('SR_ENC', '')
SFX = f'_{ENC}' if ENC else ''
CACHE = f'{AFS}/runs/rl/second_reader/feats{"" if PFX == "iuxray" else "_" + PFX}{SFX}.pt'
LABELS = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
          "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture",
          "Support Devices", "No Finding"]


def extract_llv(paths, bs=32):
    """mean-pooled last-block patch features of the LLaVA-Med vision tower (weights from the LLaVA-Med checkpoint, as in
    common.load_model), same image preprocessing as the policy. Loads the vision tower only."""
    import common as C
    from transformers import CLIPVisionModel, CLIPImageProcessor, AutoConfig
    from safetensors.torch import load_file
    vt = CLIPVisionModel.from_pretrained(C.DEFAULT_VT, torch_dtype=torch.float16)
    wm = json.load(open(os.path.join(C.DEFAULT_MODEL, 'model.safetensors.index.json')))['weight_map']
    pref = 'model.vision_tower.vision_tower.'
    sd = {}
    for sh in sorted({v for k, v in wm.items() if k.startswith(pref)}):
        sd.update({k[len(pref):]: v for k, v in load_file(os.path.join(C.DEFAULT_MODEL, sh)).items() if k.startswith(pref)})
    missing, unexpected = vt.load_state_dict(sd, strict=False)
    print('llv vision tower: loaded', len(sd), 'tensors; missing', len(missing), 'unexpected', len(unexpected), flush=True)
    assert len(sd) > 0 and len(missing) == 0, 'LLaVA-Med vision-tower weights not found'
    vt = vt.cuda().eval()
    ip, cfg = CLIPImageProcessor.from_pretrained(C.DEFAULT_VT), AutoConfig.from_pretrained(C.DEFAULT_MODEL)
    out = {}
    with torch.no_grad():
        for s in range(0, len(paths), bs):
            px = torch.stack([C.load_image_tensor(os.path.join(D, 'images', p), ip, cfg) for p in paths[s:s + bs]])
            h = vt(px.cuda().half()).last_hidden_state[:, 1:]  # patch tokens of the last block (CLS dropped)
            for p, v in zip(paths[s:s + bs], h.float().mean(1).cpu()):
                out[p] = v
    return out


def extract(paths, bs=32):
    if ENC == 'llv':
        return extract_llv(paths, bs)
    import common as C
    from backend import get_backend
    from expert import load_expert
    be = get_backend('llava', suffix=False)  # identical preprocessing to the policy (pad-to-square, CLIP-336)
    ip, cfg = be.ip, be.model.config
    be.model.cpu(); torch.cuda.empty_cache()
    ex = load_expert()
    out = {}
    for s in range(0, len(paths), bs):
        px = torch.stack([C.load_image_tensor(os.path.join(D, 'images', p), ip, cfg) for p in paths[s:s + bs]])
        f, _ = ex(px.cuda().half())
        for p, v in zip(paths[s:s + bs], f.float().mean(1).cpu()):
            out[p] = v
    return out


def fit():
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from report_reward import CheXbert
    tr = json.load(open(f'{D}/train.json'))
    te = json.load(open(f'{D}/test.json'))
    paths = sorted({x['image'] for x in tr + te})
    feats = torch.load(CACHE) if os.path.exists(CACHE) else {}
    todo = [p for p in paths if p not in feats]
    if todo:
        feats.update(extract(todo))
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        torch.save(feats, CACHE)
    cx = CheXbert()
    lab = dict(zip([x['id'] for x in tr + te], cx.label([x['answer'] for x in tr + te])))
    Y = lambda L: np.array([[l in lab[x['id']] for l in LABELS] for x in L], dtype=bool)
    X = lambda L: torch.stack([feats[x['image']] for x in L]).numpy()
    folds = {k: json.load(open(f'{D}/folds/{k}.json')) for k in ['f0of2', 'f1of2', 'minus_f0of2', 'minus_f1of2']}
    os.makedirs(OUTD, exist_ok=True)
    rep = {}
    for name, fit_set, eval_set in [('full', tr, te), ('minus_f0of2', folds['minus_f0of2'], folds['f0of2']),
                                    ('minus_f1of2', folds['minus_f1of2'], folds['f1of2'])]:
        Xf, Yf = X(fit_set), Y(fit_set)
        mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
        W, b, au = np.zeros((len(LABELS), Xf.shape[1]), np.float32), np.zeros(len(LABELS), np.float32), {}
        Xe, Ye = (X(eval_set) - mu) / sd, Y(eval_set)
        for j, l in enumerate(LABELS):
            if Yf[:, j].sum() < 5:
                b[j] = -10.0  # never predicted
                continue
            clf = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit((Xf - mu) / sd, Yf[:, j])
            W[j], b[j] = clf.coef_[0], clf.intercept_[0]
            if Ye[:, j].sum() >= 10:
                au[l] = round(float(roc_auc_score(Ye[:, j], Xe @ W[j] + b[j])), 3)
        torch.save({'W': torch.tensor(W), 'b': torch.tensor(b), 'mu': torch.tensor(mu), 'sd': torch.tensor(sd),
                    'labels': LABELS}, f'{OUTD}/{PFX}_{name}{SFX}.pt')
        rep[name] = au
        print('PROBE', name, json.dumps(au), flush=True)
    json.dump(rep, open(f'{OUTD}/auroc{"" if PFX == "iuxray" else "_" + PFX}{SFX}.json', 'w'), indent=1)


def view2(p):
    """the other view of a study: 'CXRxxx/0.png' -> 'CXRxxx/1.png' (every IU-Xray study has two views)."""
    d, f = p.rsplit('/', 1)
    return f'{d}/1.png' if f == '0.png' else f'{d}/0.png'


def feat2v(feats, p):
    """dual-view feature: concatenation of the two views' mean-pooled expert features."""
    return torch.cat([feats[p], feats.get(view2(p), feats[p])])


def fit2v():
    """dual-view probes (frontal + lateral). Same folds, labels and regulariser as fit(); names *_2v."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from report_reward import CheXbert
    tr = json.load(open(f'{D}/train.json'))
    te = json.load(open(f'{D}/test.json'))
    feats = torch.load(CACHE)
    paths = sorted({view2(x['image']) for x in tr + te} - set(feats))
    paths = [p for p in paths if os.path.exists(os.path.join(D, 'images', p))]
    if paths:
        feats.update(extract(paths))
        torch.save(feats, CACHE)
    print('second views available', sum(view2(x['image']) in feats for x in tr + te), '/', len(tr + te), flush=True)
    cx = CheXbert()
    lab = dict(zip([x['id'] for x in tr + te], cx.label([x['answer'] for x in tr + te])))
    Y = lambda L: np.array([[l in lab[x['id']] for l in LABELS] for x in L], dtype=bool)
    folds = {k: json.load(open(f'{D}/folds/{k}.json')) for k in ['f0of2', 'f1of2', 'minus_f0of2', 'minus_f1of2']}
    rep = {}
    for view, X in [('1v', lambda L: torch.stack([feats[x['image']] for x in L]).numpy()),
                    ('2v', lambda L: torch.stack([feat2v(feats, x['image']) for x in L]).numpy())]:
        for name, fit_set, eval_set in [('full', tr, te), ('minus_f0of2', folds['minus_f0of2'], folds['f0of2']),
                                        ('minus_f1of2', folds['minus_f1of2'], folds['f1of2'])]:
            Xf, Yf = X(fit_set), Y(fit_set)
            mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
            W, b, au = np.zeros((len(LABELS), Xf.shape[1]), np.float32), np.zeros(len(LABELS), np.float32), {}
            Xe, Ye = (X(eval_set) - mu) / sd, Y(eval_set)
            for j, l in enumerate(LABELS):
                if Yf[:, j].sum() < 5:
                    b[j] = -10.0
                    continue
                clf = LogisticRegression(C=0.05, max_iter=3000, class_weight='balanced').fit((Xf - mu) / sd, Yf[:, j])
                W[j], b[j] = clf.coef_[0], clf.intercept_[0]
                if Ye[:, j].sum() >= 10:
                    au[l] = round(float(roc_auc_score(Ye[:, j], Xe @ W[j] + b[j])), 3)
            if view == '2v':
                torch.save({'W': torch.tensor(W), 'b': torch.tensor(b), 'mu': torch.tensor(mu), 'sd': torch.tensor(sd),
                            'labels': LABELS, 'views': 2}, f'{OUTD}/{PFX}_{name}_2v.pt')
            rep[f'{name}_{view}'] = au
            print('PROBE', name, view, 'mean', round(float(np.mean(list(au.values()))), 3), json.dumps(au), flush=True)
    json.dump(rep, open(f'{OUTD}/auroc_2v.json', 'w'), indent=1)


class SecondReader:
    """probabilities of the 14 labels for images (paths relative to data_proc/iuxray-report/images)."""

    def __init__(self, name='full'):
        """name: full | minus_f0of2 | minus_f1of2 | xfit (training images: each scored by the probe that did not see
        its fold; images outside the training folds are rejected)."""
        self.name = name
        self.v2 = name.endswith('_2v')
        self.feats = torch.load(CACHE)
        if name in ('xfit', 'xfit_2v'):
            sfx = '_2v' if self.v2 else ''
            self.parts = {k: SecondReader(f'minus_{k}{sfx}') for k in ['f0of2', 'f1of2']}
            self.fold = {x['image']: k for k in self.parts for x in json.load(open(f'{D}/folds/{k}.json'))}
            self.labels = self.parts['f0of2'].labels
            return
        st = torch.load(f'{OUTD}/{PFX}_{name}{SFX}.pt')
        self.W, self.b, self.mu, self.sd, self.labels = st['W'], st['b'], st['mu'], st['sd'], st['labels']

    def probs(self, paths):
        if self.name in ('xfit', 'xfit_2v'):
            return torch.cat([self.parts[self.fold[p]].probs([p]) for p in paths])
        x = torch.stack([feat2v(self.feats, p) if self.v2 else self.feats[p] for p in paths])
        z = ((x - self.mu) / self.sd) @ self.W.T + self.b
        return torch.sigmoid(z)

    def hint(self, path, k=2, thr=0.5):
        """names of up to k findings (No Finding excluded) with probability > thr, most likely first."""
        p = self.probs([path])[0]
        idx = [j for j in torch.argsort(p, descending=True).tolist() if self.labels[j] != 'No Finding' and p[j] > thr]
        return [self.labels[j] for j in idx[:k]]


if __name__ == '__main__':
    if sys.argv[1:] == ['fit']:
        fit()
    if sys.argv[1:] == ['fit2v']:
        fit2v()
