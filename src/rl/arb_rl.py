"""Double-reading arbitration trained by constrained RL (radiology double reading + Neyman-Pearson control).

Reader 1 = the LVLM report generator: greedy draft d_f and self-consistency q_f (fraction of K sampled reports that
           are CheXbert-positive for finding f).
Reader 2 = the UniMed-CLIP second reader: probe probability p_f.
Arbiter  = stochastic per-finding policy pi(a_f = 1 | logit p_f, q_f, d_f, finding f) (small MLP). a_f = 1 means the
           final report asserts f; the draft is edited accordingly (sentences about f dropped / a templated positive
           sentence inserted, as in cad_rule.py).
Training = GRPO in label space on the training split with honest (cross-fitted) features: training studies are read
           by the fold policy and the probe that never saw their labels. Reward per study: sensitivity on abnormal
           studies - nu * #false findings; on normal studies -lam * [any finding asserted]; lam by dual ascent toward
           a target normal false-alarm rate alpha (operating-point control). The policy is deterministic (a = 1[pi > .5])
           at evaluation; the dual uses the deterministic false-alarm rate.
Test     = drafts / samples of full MedAlign, full-train probe; edited reports written for rmetrics.sh / CheXbert.

Usage: python arb_rl.py prep                       # CheXbert-label drafts/samples/references -> runs/rl/arb/feats.pt
       python arb_rl.py train --alpha 0.2 --tag a20 [--mode rl|sup|rule] ...
"""
import os, sys, json, glob, math, argparse, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import torch.nn as nn

AFS = '/mnt/afs/260010240/medhallu'
DATA = os.environ.get('MH_DATA', 'iuxray-report')  # dataset switch; unset = IU-Xray (all paths unchanged)
D = f'{AFS}/data_proc/{DATA}'
A = f'{AFS}/runs/rl/arb' + ('' if DATA == 'iuxray-report' else '_' + DATA.split('-')[0])
if os.environ.get('MH_ARB'):  # explicit run directory under runs/rl (MIMIC-CXR full official test split: arb_mimic_full)
    A = f'{AFS}/runs/rl/' + os.environ['MH_ARB']
NF = 'No Finding'
F13 = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
       "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices"]


def prep():
    from report_reward import CheXbert
    from second_reader import SecondReader
    cx = CheXbert(device='cuda' if torch.cuda.is_available() else 'cpu')
    items = {x['id']: x for x in json.load(open(f'{D}/train.json')) + json.load(open(f'{D}/test.json'))}
    rows = []
    # whitelist: reader-1 files of the LLaVA-MedAlign fold policies (train) and full model (test) only; external
    # readers (gen_huatuo_*) are handled by prep_ext and must never enter feats.pt
    # training-fold files: gen_f<k>_* (IU-Xray) or gen_train_f<k>_* (MIMIC-CXR)
    for fn in sorted(glob.glob(f'{A}/gen_train_*.jsonl') + glob.glob(f'{A}/gen_f[0-9]_*.jsonl') + glob.glob(f'{A}/gen_test_*.jsonl')):
        split = 'test' if '/gen_test_' in fn else 'train'
        rows += [dict(json.loads(l), split=split) for l in open(fn)]
    seen, R = set(), []
    for r in rows:  # resumable generation may have duplicated lines
        if r['id'] not in seen:
            seen.add(r['id']); R.append(r)
    print('studies', len(R), {s: sum(r['split'] == s for r in R) for s in ['train', 'test']}, flush=True)
    K = len(R[0]['samples'])
    assert K > 0 and all(len(r['samples']) == K for r in R), 'every study needs the same number of samples'
    texts = []
    for r in R:
        texts += [r['greedy']] + r['samples'] + [items[r['id']]['answer']]
    labs = []
    for s in range(0, len(texts), 512):
        labs += cx.label(texts[s:s + 512])
        print('labelled', len(labs), '/', len(texts), flush=True)
    srx, srf = SecondReader('xfit'), SecondReader('full')
    N = len(R)
    P, Q, Dd, Y, YNF = (np.zeros((N, 13), np.float32) for _ in range(5))
    for i, r in enumerate(R):
        L = labs[i * (K + 2):(i + 1) * (K + 2)]
        g, sm, ref = L[0], L[1:K + 1], L[K + 1]
        sr = srf if r['split'] == 'test' else srx
        p = sr.probs([items[r['id']]['image']])[0]
        pd = dict(zip(sr.labels, p.tolist()))
        for j, f in enumerate(F13):
            P[i, j] = pd[f]
            Q[i, j] = sum(f in m for m in sm) / K
            Dd[i, j] = float(f in g)
            Y[i, j] = float(f in ref)
        YNF[i, 0] = float(ref == {NF})  # normal study
        YNF[i, 1] = float(len(ref) == 0)  # unlabelled reference
    torch.save({'ids': [r['id'] for r in R], 'split': [r['split'] for r in R], 'greedy': [r['greedy'] for r in R],
                'P': P, 'Q': Q, 'D': Dd, 'Y': Y, 'YNF': YNF, 'K': K}, f'{A}/feats.pt')
    print('saved', f'{A}/feats.pt', flush=True)


def prep_ctx():
    """study-level context: reader-2 No-Finding probability (xfit probe on training studies, full probe on test)."""
    from second_reader import SecondReader
    st = torch.load(f'{A}/feats.pt', weights_only=False)
    items = {x['id']: x for x in json.load(open(f'{D}/train.json')) + json.load(open(f'{D}/test.json'))}
    out = np.zeros(len(st['ids']), np.float32)
    for split, name in [('train', 'xfit'), ('test', 'full')]:
        sr = SecondReader(name); j = sr.labels.index(NF)
        idx = [i for i, s in enumerate(st['split']) if s == split]
        p = sr.probs([items[st['ids'][i]]['image'] for i in idx])
        out[idx] = p[:, j].numpy()
    torch.save({'ids': st['ids'], 'pNF': out}, f'{A}/ctx.pt')
    print('saved ctx', out.mean(), flush=True)


def prep_2v():
    """dual-view reader 2 (frontal + lateral expert features): feats_2v.pt / ctx_2v.pt = feats.pt with P and the
    No-Finding context replaced by the *_2v probes (xfit_2v on training studies, full_2v on test)."""
    from second_reader import SecondReader
    st = torch.load(f'{A}/feats.pt', weights_only=False)
    items = {x['id']: x for x in json.load(open(f'{D}/train.json')) + json.load(open(f'{D}/test.json'))}
    P, C = np.array(st['P']).copy(), np.zeros(len(st['ids']), np.float32)
    for split, name in [('train', 'xfit_2v'), ('test', 'full_2v')]:
        sr = SecondReader(name)
        idx = [i for i, s in enumerate(st['split']) if s == split]
        pr = sr.probs([items[st['ids'][i]]['image'] for i in idx]).numpy()
        for j, f in enumerate(F13):
            P[idx, j] = pr[:, sr.labels.index(f)]
        C[idx] = pr[:, sr.labels.index(NF)]
    torch.save(dict(st, P=P), f'{A}/feats_2v.pt')
    torch.save({'ids': st['ids'], 'pNF': C}, f'{A}/ctx_2v.pt')
    print('saved feats_2v / ctx_2v', P.mean(0).round(3).tolist(), flush=True)


def prep_enc():
    """second evidence model (prereg Amendment 1, A2): feats<SFX>.pt / ctx<SFX>.pt = feats.pt with the reader-2
    probabilities P and the No-Finding context replaced by the probes of the encoder selected by SR_ENC (xfit probes
    on training studies, full-train probe on test). Reader-1 fields are unchanged (unused by inputs='pc')."""
    import second_reader as SRm
    assert SRm.ENC, 'set SR_ENC (e.g. llv) and run "SR_ENC=llv python second_reader.py fit" first'
    st = torch.load(f'{A}/feats.pt', weights_only=False)
    items = {x['id']: x for x in json.load(open(f'{D}/train.json')) + json.load(open(f'{D}/test.json'))}
    P, C = np.array(st['P']).copy(), np.zeros(len(st['ids']), np.float32)
    for split, name in [('train', 'xfit'), ('test', 'full')]:
        sr = SRm.SecondReader(name)
        idx = [i for i, s in enumerate(st['split']) if s == split]
        pr = sr.probs([items[st['ids'][i]]['image'] for i in idx]).numpy()
        for j, f in enumerate(F13):
            P[idx, j] = pr[:, sr.labels.index(f)]
        C[idx] = pr[:, sr.labels.index(NF)]
    torch.save(dict(st, P=P), f'{A}/feats{SRm.SFX}.pt')
    torch.save({'ids': st['ids'], 'pNF': C}, f'{A}/ctx{SRm.SFX}.pt')
    print('saved', f'feats{SRm.SFX}.pt / ctx{SRm.SFX}.pt', P.mean(0).round(3).tolist(), flush=True)


def prep_ext(name):
    """features of an external reader 1 (e.g. HuatuoGPT-Vision + MedAlign) on the TEST split, for transferring
    arbiters trained on LLaVA-MedAlign features: gen_<name>_*.jsonl -> feats_<name>.pt (CheXbert-labelled draft,
    samples and references; full-train reader-2 probe and its No-Finding probability)."""
    from report_reward import CheXbert
    from second_reader import SecondReader
    cx = CheXbert(device='cuda' if torch.cuda.is_available() else 'cpu')
    items = {x['id']: x for x in json.load(open(f'{D}/test.json'))}
    R, seen = [], set()
    for fn in sorted(glob.glob(f'{A}/gen_{name}_*.jsonl')):
        for l in open(fn):
            r = json.loads(l)
            if r['id'] not in seen:
                seen.add(r['id']); R.append(r)
    K = len(R[0]['samples'])
    assert all(len(r['samples']) == K for r in R)
    texts = []
    for r in R:
        texts += [r['greedy']] + r['samples'] + [items[r['id']]['answer']]
    labs = []
    for s in range(0, len(texts), 512):
        labs += cx.label(texts[s:s + 512])
    sr = SecondReader('full'); jnf = sr.labels.index(NF)
    pr = sr.probs([items[r['id']]['image'] for r in R])
    N = len(R)
    P, Q, Dd, Y, YNF = (np.zeros((N, 13), np.float32) for _ in range(5))
    Cn = pr[:, jnf].numpy().astype(np.float32)
    for i, r in enumerate(R):
        L = labs[i * (K + 2):(i + 1) * (K + 2)]
        pd = dict(zip(sr.labels, pr[i].tolist()))
        for j, f in enumerate(F13):
            P[i, j] = pd[f]; Q[i, j] = sum(f in m for m in L[1:K + 1]) / K
            Dd[i, j] = float(f in L[0]); Y[i, j] = float(f in L[K + 1])
        YNF[i, 0] = float(L[K + 1] == {NF}); YNF[i, 1] = float(len(L[K + 1]) == 0)
    torch.save({'ids': [r['id'] for r in R], 'greedy': [r['greedy'] for r in R], 'P': P, 'Q': Q, 'D': Dd, 'Y': Y,
                'YNF': YNF, 'C': Cn, 'K': K}, f'{A}/feats_{name}.pt')
    print('saved', f'{A}/feats_{name}.pt', N, flush=True)


def load_ext(name):
    st = torch.load(f'{A}/feats_{name}.pt', weights_only=False)
    T = lambda x: torch.tensor(x)
    return dict(P=T(st['P']), Q=T(st['Q']), D=T(st['D']), Y=T(st['Y']), C=T(st['C']), N=T(st['YNF'][:, 0]) > 0,
                U=T(st['YNF'][:, 1]) > 0, ids=st['ids'], greedy=st['greedy'])


class Arbiter(nn.Module):
    """per-finding policy pi(a_f = 1 | s_f). s_f = [logit p_f, q_f, d_f] (+ study context [logit pNF, mean_g q_g,
    sum_g d_g]) and a finding embedding. 'inputs' masks evidence sources for the single-reader ablations."""
    def __init__(self, h=32, inputs='pqdc'):
        super().__init__()
        self.inputs = inputs
        self.emb = nn.Embedding(13, 8)
        self.net = nn.Sequential(nn.Linear(6 + 8, h), nn.Tanh(), nn.Linear(h, 1))

    def forward(self, P, Q, Dd, C=None):  # [N,13] each, C [N] reader-2 No-Finding prob -> logits [N,13]
        N = P.shape[0]
        lp = torch.logit(P.clamp(1e-4, 1 - 1e-4))
        z = torch.zeros_like(P)
        ctx = [torch.logit(C.clamp(1e-4, 1 - 1e-4)).unsqueeze(-1).expand(-1, 13) if C is not None else z,
               Q.mean(-1, keepdim=True).expand(-1, 13), Dd.sum(-1, keepdim=True).expand(-1, 13)]
        if 'c' not in self.inputs:
            ctx = [z, z, z]
        else:
            if 'p' not in self.inputs: ctx[0] = z
            if 'q' not in self.inputs: ctx[1] = z
            if 'd' not in self.inputs: ctx[2] = z
        feats = [lp if 'p' in self.inputs else z, Q if 'q' in self.inputs else z, Dd if 'd' in self.inputs else z] + ctx
        e = self.emb.weight.unsqueeze(0).expand(N, -1, -1)
        x = torch.cat([t.unsqueeze(-1) for t in feats] + [e], -1)
        return self.net(x).squeeze(-1)


RL_MODES = ('rl', 'grpo', 'rloo', 'exact', 'bstd', 'cgrpo', 'a2c', 'ppo')  # modes trained by constrained RL (dual ascent)


class Critic(nn.Module):
    """study-level state value V(s; lambda) for the actor-critic estimators (a2c, ppo). Input: the arbiter's evidence
    (masked by 'inputs' exactly as in Arbiter) for all 13 findings, the study context and the current multiplier."""
    def __init__(self, h=64, inputs='pqdc'):
        super().__init__()
        self.inputs = inputs
        self.net = nn.Sequential(nn.Linear(13 * 3 + 2, h), nn.Tanh(), nn.Linear(h, 1))

    def forward(self, P, Q, Dd, C, lam):
        z = torch.zeros_like(P)
        lp = torch.logit(P.clamp(1e-4, 1 - 1e-4)) if 'p' in self.inputs else z
        lc = torch.logit(C.clamp(1e-4, 1 - 1e-4)).unsqueeze(-1) if (C is not None and 'c' in self.inputs) else P[:, :1] * 0
        x = torch.cat([lp, Q if 'q' in self.inputs else z, Dd if 'd' in self.inputs else z, lc,
                       torch.full_like(lc, float(lam))], -1)
        return self.net(x).squeeze(-1)


def bern_logp(acts, pr):
    """log-probability of sampled joint decisions acts [B,G,13] under independent Bernoulli(pr [B,13]) -> [B,G]."""
    return (acts * torch.log(pr.unsqueeze(1) + 1e-8) + (1 - acts) * torch.log(1 - pr.unsqueeze(1) + 1e-8)).sum(-1)


def study_reward(a, Y, normal, unl, lam, nu):
    """label-space clinical reward per study. a, Y: [..., 13] in {0,1}; normal/unl: [...] bool."""
    tp = (a * Y).sum(-1)
    fp = (a * (1 - Y)).sum(-1)
    npos = Y.sum(-1)
    sens = tp / npos.clamp(min=1)
    alarm = (a.sum(-1) > 0).float()
    r = torch.where(npos > 0, sens - nu * fp, torch.zeros_like(sens))
    r = torch.where(normal, -lam * alarm - nu * fp, r)
    r = torch.where(unl & (npos == 0), -UNL_W * nu * fp, r)
    return r, sens, alarm


UNL_W = 1.0  # weight of the false-finding penalty on studies whose reference has no CheXbert label (0 = ignore them)


def expected_reward(pr, Y, normal, unl, lam, nu):
    """closed-form E_{a ~ Bernoulli(pr)}[study_reward] (label space only; used by the 'exact' baseline)."""
    npos = Y.sum(-1)
    efp = (pr * (1 - Y)).sum(-1)
    esens = (pr * Y).sum(-1) / npos.clamp(min=1)
    p_alarm = 1 - torch.prod(1 - pr, -1)
    r = torch.where(npos > 0, esens - nu * efp, torch.zeros_like(esens))
    r = torch.where(normal, -lam * p_alarm - nu * efp, r)
    r = torch.where(unl & (npos == 0), -UNL_W * nu * efp, r)
    return r


def counterfactual_loss(logits, Y, normal, unl, lam, nu, G, reward=study_reward):
    """Policy gradient with a per-finding counterfactual baseline (difference rewards / Clarke-pivot marginal
    contribution). For each sampled joint decision a and finding f, the reward is re-evaluated with a_f forced to
    1 and to 0 (black-box calls); r(a) - b_f = (a_f - pi_f) * [r(a_f=1) - r(a_f=0)] with b_f the pi-weighted
    counterfactual baseline. Unbiased for grad E[r]; no group normalisation."""
    pr = torch.sigmoid(logits)  # [B,13]
    acts = torch.bernoulli(pr.detach().unsqueeze(1).expand(-1, G, -1))  # [B,G,13]
    eye = torch.eye(13)
    A_ = acts.unsqueeze(2).expand(-1, -1, 13, -1)  # [B,G,f,13]
    Y_, N_, U_ = Y[:, None, None, :], normal[:, None, None], unl[:, None, None]
    r_on = reward(torch.maximum(A_, eye), Y_, N_, U_, lam, nu)[0]  # [B,G,f]
    r_off = reward(A_ * (1 - eye), Y_, N_, U_, lam, nu)[0]
    coef = ((acts - pr.detach().unsqueeze(1)) * (r_on - r_off)).detach()
    logp = acts * torch.log(pr.unsqueeze(1) + 1e-8) + (1 - acts) * torch.log(1 - pr.unsqueeze(1) + 1e-8)
    return -(coef * logp).sum(-1).mean()


def op(a, Y, normal):
    """operating point of deterministic decisions (percent): abnormal sensitivity / any-hit, normal false alarm,
    macro-F1 over the 13 findings (label space)."""
    ab = Y.sum(-1) > 0
    sens = ((a * Y).sum(-1) / Y.sum(-1).clamp(min=1))[ab].mean().item() * 100
    hit = (((a * Y).sum(-1) > 0).float())[ab].mean().item() * 100
    fa = ((a.sum(-1) > 0).float())[normal].mean().item() * 100
    f1 = []
    for j in range(13):
        tp = (a[:, j] * Y[:, j]).sum(); fp = (a[:, j] * (1 - Y[:, j])).sum(); fn = ((1 - a[:, j]) * Y[:, j]).sum()
        if Y[:, j].sum() > 0:
            f1.append((2 * tp / (2 * tp + fp + fn).clamp(min=1)).item())
    return {'abn_sens': round(sens, 2), 'abn_any_hit': round(hit, 2), 'normal_FA': round(fa, 2),
            'macroF1_label': round(100 * float(np.mean(f1)), 2)}


def edit_reports(greedy, a, Dd):
    from cad_rule import SENT, KEY
    import re
    out = []
    for t, ai, di in zip(greedy, a.tolist(), Dd.tolist()):
        sents = [s.strip() for s in re.split(r'(?<=\.)\s+', t) if s.strip()]
        add = []
        for j, f in enumerate(F13):
            if ai[j] and not di[j]:  # assert f: drop sentences about f (e.g. its negation), add a positive sentence
                sents = [s for s in sents if not re.search(KEY[f], s.lower())]
                add.append(SENT[f])
            elif not ai[j] and di[j]:  # retract f: drop sentences about f
                sents = [s for s in sents if not re.search(KEY[f], s.lower())]
        for j, f in enumerate(F13):  # a kept draft finding whose only sentence was dropped by another edit is restated
            if ai[j] and di[j] and not any(re.search(KEY[f], s.lower()) for s in sents):
                add.append(SENT[f])
        out.append(' '.join(sents + add))
    return out


def load_split():
    sfx = os.environ.get('ARB_FEATS', '')  # '' = single-view reader 2; '_2v' = dual-view reader 2 (prep_2v)
    st = torch.load(f'{A}/feats{sfx}.pt', weights_only=False)  # our own feature file (numpy arrays)
    sp = np.array(st['split'])
    cx = torch.load(f'{A}/ctx{sfx}.pt', weights_only=False) if os.path.exists(f'{A}/ctx{sfx}.pt') else None
    assert cx is None or list(cx['ids']) == list(st['ids']), 'ctx.pt is stale: rerun prep_ctx after prep'
    st['C'] = cx['pNF'] if cx is not None else np.full(len(sp), 0.5, np.float32)
    T = lambda x, m: torch.tensor(x[m])
    out = {}
    for name, m in [('train', sp == 'train'), ('test', sp == 'test')]:
        out[name] = dict(P=T(st['P'], m), Q=T(st['Q'], m), D=T(st['D'], m), Y=T(st['Y'], m), C=T(st['C'], m),
                         N=T(st['YNF'][:, 0], m) > 0, U=T(st['YNF'][:, 1], m) > 0,
                         ids=[i for i, s in zip(st['ids'], st['split']) if s == name],
                         greedy=[g for g, s in zip(st['greedy'], st['split']) if s == name])
    vk = os.environ.get('ARB_VAL', '')  # model selection without the test split: '0'/'1' = hold out that 2-fold of train
    if vk != '':
        fold0 = {x['id'] for x in json.load(open(f'{D}/folds/f0of2.json'))}
        tr = out['train']
        m = torch.tensor([(i in fold0) == (vk == '0') for i in tr['ids']])
        out = {'train': sub(tr, ~m), 'test': sub(tr, m)}
    return out


def sub(S, m):
    return {k: (v[m] if torch.is_tensor(v) else [x for x, keep in zip(v, m.tolist()) if keep]) for k, v in S.items()}


def fit(a, S, log=True):
    """train an arbiter on study set S; returns a deterministic decision function dec(P, Q, D) -> {0,1}^13."""
    torch.manual_seed(a.seed); random.seed(a.seed)
    if a.mode == 'rule':  # reader-2 threshold (+ keep the draft's findings), threshold picked on S
        best = None
        for thr in np.arange(0.3, 0.99, 0.02):
            at = ((S['P'] > thr) | (S['D'] > 0)).float() if a.keep_draft else (S['P'] > thr).float()
            o = op(at, S['Y'], S['N'])
            if o['normal_FA'] <= 100 * a.alpha and (best is None or o['macroF1_label'] > best[1]['macroF1_label']):
                best = (thr, o)
        if best is None:
            raise SystemExit(f'rule: no threshold reaches train FA <= {a.alpha} (the kept draft alone exceeds it)')
        thr = best[0]
        dec = lambda P, Q, Dd, C: (((P > thr) | (Dd > 0)) if a.keep_draft else (P > thr)).float()
        dec.info = {'thr': float(thr)}
        return dec
    net = Arbiter(a.hidden, a.inputs)
    with torch.no_grad():
        net.net[-1].bias.fill_(a.bias0)
    n = S['P'].shape[0]
    if a.pre_epochs and a.mode in RL_MODES:  # supervised warm start (cost-sensitive BCE), then constrained RL
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)
        for ep in range(a.pre_epochs):
            perm = torch.randperm(n)
            for s in range(0, n, a.bs):
                idx = perm[s:s + a.bs]
                Y = S['Y'][idx]
                loss = nn.functional.binary_cross_entropy_with_logits(
                    net(S['P'][idx], S['Q'][idx], S['D'][idx], S['C'][idx]), Y, weight=1 + (a.pre_pos_w - 1) * Y)
                opt.zero_grad(); loss.backward(); opt.step()
        if log:
            with torch.no_grad():
                dtr = (torch.sigmoid(net(S['P'], S['Q'], S['D'], S['C'])) > 0.5).float()
            print('warm start', op(dtr, S['Y'], S['N']), flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=a.rl_lr if (a.pre_epochs and a.mode in RL_MODES) else a.lr)
    lam = a.lam0
    if a.mode in ('a2c', 'ppo'):  # hyper-parameters fixed a priori (PREREG_ESTIMATORS.md), not tuned on any split
        critic = Critic(getattr(a, 'critic_h', 64), a.inputs)
        opt_c = torch.optim.Adam(critic.parameters(), lr=getattr(a, 'critic_lr', 3e-3))
    for ep in range(a.epochs):
        perm = torch.randperm(n)
        for s in range(0, n, a.bs):
            idx = perm[s:s + a.bs]
            logits = net(S['P'][idx], S['Q'][idx], S['D'][idx], S['C'][idx])
            Y, Nm, Um = S['Y'][idx], S['N'][idx], S['U'][idx]
            if a.mode in ('sup', 'sup_np', 'sup_np2'):  # supervised ablation: per-finding BCE against reference labels
                w = 1 + (a.pos_w - 1) * Y
                loss = nn.functional.binary_cross_entropy_with_logits(logits, Y, weight=w)
            elif a.mode == 'rl':  # policy gradient, counterfactual (difference-reward) baseline
                loss = counterfactual_loss(logits, Y, Nm, Um, lam, a.nu, a.G)
            elif a.mode == 'exact':  # analytic gradient of the closed-form expected label-space reward (no sampling)
                loss = -expected_reward(torch.sigmoid(logits), Y, Nm, Um, lam, a.nu).mean()
            elif a.mode in ('a2c', 'ppo'):  # actor-critic: advantage r - V(s; lambda) from a learned critic, no group statistics
                pr = torch.sigmoid(logits)
                acts = torch.bernoulli(pr.detach().unsqueeze(1).expand(-1, a.G, -1))
                r, _, _ = study_reward(acts, Y.unsqueeze(1), Nm.unsqueeze(1), Um.unsqueeze(1), lam, a.nu)
                v = critic(S['P'][idx], S['Q'][idx], S['D'][idx], S['C'][idx], lam)
                closs = ((v.unsqueeze(1) - r) ** 2).mean()
                opt_c.zero_grad(); closs.backward(); opt_c.step()
                adv = r - v.detach().unsqueeze(1)
                if a.mode == 'a2c':
                    loss = -(adv * bern_logp(acts, pr)).mean()
                else:  # PPO-clip: minibatch advantage normalisation (one scale per batch), K epochs on the batch
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
                    lp_old = bern_logp(acts, pr).detach()
                    K, eps = getattr(a, 'ppo_epochs', 4), getattr(a, 'ppo_clip', 0.2)
                    for k in range(K):
                        prk = pr if k == 0 else torch.sigmoid(net(S['P'][idx], S['Q'][idx], S['D'][idx], S['C'][idx]))
                        ratio = torch.exp(bern_logp(acts, prk) - lp_old)
                        loss = -torch.min(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv).mean()
                        if k < K - 1:  # the last step is taken by the shared optimiser call below
                            opt.zero_grad(); loss.backward(); opt.step()
            else:  # study-level advantages (ablations): 'grpo' group-standardised, 'rloo' leave-one-out, unnormalised
                pr = torch.sigmoid(logits)
                acts = torch.bernoulli(pr.detach().unsqueeze(1).expand(-1, a.G, -1))
                r, _, _ = study_reward(acts, Y.unsqueeze(1), Nm.unsqueeze(1), Um.unsqueeze(1), lam, a.nu)
                if a.mode == 'grpo':
                    adv = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)
                elif a.mode == 'bstd':  # group-mean baseline, one batch-level std (REINFORCE++-style global normalisation)
                    c = r - r.mean(1, keepdim=True)
                    adv = c / (c.std() + 1e-4)
                elif a.mode == 'cgrpo':  # Constrained GRPO (Girgis et al., ScAdv): standardise each component, then weight
                    Yg, Ng, Ug = Y.unsqueeze(1), Nm.unsqueeze(1), Um.unsqueeze(1)
                    npos = Yg.sum(-1)
                    sens_c = (acts * Yg).sum(-1) / npos.clamp(min=1)
                    fp_c = (acts * (1 - Yg)).sum(-1) * torch.where(Ug.expand_as(npos) & (npos == 0), UNL_W, 1.0)
                    alarm_c = (acts.sum(-1) > 0).float() * Ng.float()
                    z = lambda x: (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-4)
                    adv = z(sens_c) - lam * z(alarm_c) - a.nu * z(fp_c)
                else:
                    adv = (r - r.mean(1, keepdim=True)) * a.G / (a.G - 1)  # r_g - mean of the other G-1 samples
                logp = (acts * torch.log(pr.unsqueeze(1) + 1e-8) + (1 - acts) * torch.log(1 - pr.unsqueeze(1) + 1e-8)).sum(-1)
                loss = -(adv * logp).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if a.mode in RL_MODES:  # dual ascent on the deterministic false-alarm rate of the batch's normal studies
                with torch.no_grad():
                    det = (torch.sigmoid(net(S['P'][idx], S['Q'][idx], S['D'][idx], S['C'][idx])) > 0.5).float()
                    if Nm.any():
                        fa = (det.sum(-1) > 0).float()[Nm].mean().item()
                        lam = min(a.lam_max, max(0.0, lam + a.lam_lr * (fa - a.alpha)))
        if log and (ep % 10 == 9 or ep == 0):
            with torch.no_grad():
                dtr = (torch.sigmoid(net(S['P'], S['Q'], S['D'], S['C'])) > 0.5).float()
            print('epoch', ep, 'lam', round(lam, 3), 'fit-set', op(dtr, S['Y'], S['N']), flush=True)
    thr = 0.0
    if a.mode == 'sup_np':  # Neyman-Pearson plug-in: one global logit threshold, the lowest with fit-set FA <= alpha
        with torch.no_grad():
            lg = net(S['P'], S['Q'], S['D'], S['C'])
        ok = [t for t in np.arange(-8, 8.001, 0.02) if op((lg > t).float(), S['Y'], S['N'])['normal_FA'] <= 100 * a.alpha]
        if not ok:
            raise SystemExit(f'sup_np: no threshold reaches FA <= {a.alpha}')
        thr = float(min(ok))
        if log:
            print('np threshold (logit)', round(thr, 2), 'fit-set', op((lg > thr).float(), S['Y'], S['N']), flush=True)
    if a.mode == 'sup_np2':  # coupled two-threshold plug-in: study gate t1 (sets FA), within-study threshold t2 <= t1
        with torch.no_grad():
            lg = net(S['P'], S['Q'], S['D'], S['C'])
        mx = lg.max(-1, keepdim=True).values
        ok = [t for t in np.arange(-8, 8.001, 0.02) if op((lg > t).float(), S['Y'], S['N'])['normal_FA'] <= 100 * a.alpha]
        if not ok:
            raise SystemExit(f'sup_np2: no gate reaches FA <= {a.alpha}')
        t1 = float(min(ok))
        best = None
        for t2 in np.arange(-8, t1 + 0.001, 0.02):  # FA depends on t1 only; t2 maximises the NP objective at fixed nu
            at = ((lg > t2) & (mx > t1)).float()
            j = study_reward(at, S['Y'], S['N'], S['U'], 0.0, a.nu)[0].mean().item()
            if best is None or j > best[0]:
                best = (j, float(t2))
        t2 = best[1]
        if log:
            print('np2 gate', round(t1, 2), 'inner', round(t2, 2), 'fit-set', op(((lg > t2) & (mx > t1)).float(), S['Y'], S['N']), flush=True)
        dec = lambda P, Q, Dd, C: (lambda z: ((z > t2) & (z.max(-1, keepdim=True).values > t1)).float())(net(P, Q, Dd, C))
        dec.info = {'lam': lam, 'thr_logit': t2, 'gate_logit': t1}
        dec.net = net
        return dec
    dec = lambda P, Q, Dd, C: (net(P, Q, Dd, C) > thr).float()
    dec.info = {'lam': lam, 'thr_logit': thr}
    dec.net = net
    return dec


def train(a):
    Sp = load_split()
    tr, te = Sp['train'], Sp['test']
    res = {'args': vars(a), 'test_draft': op(te['D'], te['Y'], te['N'])}
    dec = fit(a, tr)
    with torch.no_grad():
        ate = dec(te['P'], te['Q'], te['D'], te['C'])
        res['train'] = op(dec(tr['P'], tr['Q'], tr['D'], tr['C']), tr['Y'], tr['N'])
    res['test'] = op(ate, te['Y'], te['N'])
    res.update(dec.info)
    print('RESULT', a.tag, json.dumps({k: res[k] for k in ['test_draft', 'train', 'test']}), flush=True)
    if hasattr(dec, 'net'):
        torch.save(dec.net.state_dict(), f'{A}/arb_{a.tag}.pt')
    with open(f'{A}/arb_{a.tag}.preds.jsonl', 'w') as f:
        for i, t in zip(te['ids'], edit_reports(te['greedy'], ate, te['D'])):
            f.write(json.dumps({'question_id': i, 'text': t}) + '\n')
    if a.sft:  # apprentice targets: cross-fitted decisions on the training split (arbiter never saw the study's labels)
        fold0 = {x['id'] for x in json.load(open(f'{D}/folds/f0of2.json'))}
        m0 = torch.tensor([i in fold0 for i in tr['ids']])
        atr = torch.zeros_like(tr['Y'])
        for fit_m, app_m in [(~m0, m0), (m0, ~m0)]:
            if a.sft == 'gt':
                atr[app_m] = tr['Y'][app_m]
            else:
                d_ = fit(a, sub(tr, fit_m), log=False)
                with torch.no_grad():
                    atr[app_m] = d_(tr['P'][app_m], tr['Q'][app_m], tr['D'][app_m], tr['C'][app_m])
        res['train_xfit'] = op(atr, tr['Y'], tr['N'])
        print('XFIT', a.tag, json.dumps(res['train_xfit']), flush=True)
        items = {x['id']: x for x in json.load(open(f'{D}/train.json'))}
        txt = edit_reports(tr['greedy'], atr, tr['D'])
        json.dump([dict(items[i], answer=t) for i, t in zip(tr['ids'], txt)], open(f'{A}/sft_{a.tag}.json', 'w'))
        print('wrote', f'{A}/sft_{a.tag}.json', len(txt), flush=True)
    json.dump(res, open(f'{A}/arb_{a.tag}.json', 'w'), indent=1)

if __name__ == '__main__':
    torch.set_num_threads(int(os.environ.get('ARB_THREADS', '4')))
    if sys.argv[1] == 'prep':
        prep(); sys.exit(0)
    if sys.argv[1] == 'prep_2v':
        prep_2v(); sys.exit(0)
    if sys.argv[1] == 'prep_ctx':
        prep_ctx(); sys.exit(0)
    if sys.argv[1] == 'prep_ext':
        prep_ext(sys.argv[2]); sys.exit(0)
    if sys.argv[1] == 'prep_enc':
        prep_enc(); sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd')
    ap.add_argument('--mode', default='rl', choices=['rl', 'grpo', 'rloo', 'bstd', 'cgrpo', 'exact', 'a2c', 'ppo', 'sup', 'sup_np', 'sup_np2', 'rule'])
    ap.add_argument('--critic_h', type=int, default=64, help='a2c/ppo: critic hidden width')
    ap.add_argument('--critic_lr', type=float, default=3e-3, help='a2c/ppo: critic learning rate')
    ap.add_argument('--ppo_epochs', type=int, default=4, help='ppo: optimisation epochs per sampled batch')
    ap.add_argument('--ppo_clip', type=float, default=0.2, help='ppo: clipping range')
    ap.add_argument('--tag', required=True)
    ap.add_argument('--alpha', type=float, default=0.2, help='target normal false-alarm rate (deterministic decisions)')
    ap.add_argument('--nu', type=float, default=0.1)
    ap.add_argument('--lam0', type=float, default=0.5)
    ap.add_argument('--lam_lr', type=float, default=0.05)
    ap.add_argument('--lam_max', type=float, default=5.0)
    ap.add_argument('--G', type=int, default=16)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--hidden', type=int, default=32)
    ap.add_argument('--pos_w', type=float, default=3.0)
    ap.add_argument('--keep_draft', type=int, default=1)
    ap.add_argument('--bias0', type=float, default=-2.0, help='initial logit (start conservative, not spamming)')
    ap.add_argument('--sft', default='', choices=['', 'arb', 'gt'], help='also write apprentice targets runs/rl/arb/sft_<tag>.json')
    ap.add_argument('--inputs', default='pqdc', help='evidence used by the arbiter: p (reader 2), q, d (reader 1), c (study context)')
    ap.add_argument('--pre_epochs', type=int, default=0, help='rl/grpo: supervised BCE warm start epochs before RL')
    ap.add_argument('--pre_pos_w', type=float, default=4.0)
    ap.add_argument('--rl_lr', type=float, default=1e-3, help='RL learning rate after a warm start')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--unl_w', type=float, default=1.0, help='false-finding penalty weight on unlabelled-reference studies')
    a = ap.parse_args()
    UNL_W = a.unl_w
    train(a)
