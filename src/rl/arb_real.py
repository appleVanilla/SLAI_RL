"""Closed-loop double-reading arbitration: RL with the realised report in the loop.

The label-space arbiter (arb_rl.py) is rewarded on its intended decisions a in {0,1}^13. What is evaluated, however,
is the report the realiser writes from a: reader 1's own sentences (sample realisation) plus closed-loop repair,
labelled by CheXbert. Realisation is a black box (sentence selection, deletion by anatomy keywords, labeller
negation/uncertainty handling), so E[R] has no closed form and the policy gradient is estimated by sampling. Here the
environment is
    a  ->  text = Realise_R(draft, samples, a)  ->  z = CheXbert(text) in {0,1}^13  ->  R = NP-Lagrangian(z; Y, lam, nu)
and the counterfactual per-finding credit uses the realised outcome of the two counterfactual decision vectors:
    D_f = R(Realise(a, f<-1)) - R(Realise(a, f<-0)).
The realiser is a faithful port of realize.py --mode sample --repair R (checked by --check), with a label cache keyed by
(study, decision vector). The dual variable follows the realised false-alarm rate of the deterministic policy.

Usage:
  python arb_real.py --init g_cf_n0.05_a0.15_s0 --alpha 0.15 --tag cl_a0.15_s0 [--reward real|label] [--epochs 6]
  python arb_real.py --check g_cf_n0.05_a0.15_s0     # realise a label-space arbiter on test via Env and diff with realize.py
Outputs runs/rl/arb/arb_<tag>.json/.pt and real_<tag>_sample_r<R>.preds.jsonl (test, deterministic policy).
"""
import os, sys, json, re, glob, argparse, collections, random, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import arb_rl
from arb_rl import A, F13, NF, Arbiter, load_split, study_reward, op
from cad_rule import SENT, KEY

KRE = {f: re.compile(KEY[f]) for f in F13}
# realiser v2: organ-level normal statements that contradict an asserted finding (the keyword map misses them, e.g.
# 'The lungs are clear.' next to an asserted opacity). Dropped when a finding of the group is asserted; a retraction
# sentence may not match the group of an asserted finding either.
_LUNG = (r"lungs? (are|is|appear|appears|remain|remains)\b[^.]*\b(clear|normal|unremarkable|free)|clear lungs|"
         r"no (focal |acute |active )?(airspace|air space|infiltrat|consolidat|pulmonary (opacit|disease|infiltrat))|"
         r"without (evidence of )?(focal |acute )?(airspace|air space|infiltrat|consolidat)|no acute cardiopulmonary|"
         r"no (active|acute) (lung|pulmonary|cardiopulmonary) disease")
_HEART = (r"(cardiomediastinal|cardiac|heart|mediastinal)[^.]*\b(normal|unremarkable|within normal)|"
          r"normal (heart|cardiac|cardiomediastinal|mediastinal)|heart size is normal")
_BONE = r"(osseous|bony|skeletal) structures?[^.]*\b(intact|normal|unremarkable)|no (acute )?(bony|osseous|skeletal) (abnormalit|injur)"
NORM = {"Lung Opacity": _LUNG, "Consolidation": _LUNG, "Pneumonia": _LUNG, "Atelectasis": _LUNG, "Edema": _LUNG,
        "Lung Lesion": _LUNG, "Cardiomegaly": _HEART, "Enlarged Cardiomediastinum": _HEART, "Fracture": _BONE}
NRE = {f: re.compile(p) for f, p in NORM.items()}


def contradicts(s, f):
    return f in NRE and bool(NRE[f].search(s.lower()))


def sents(t):
    return [s.strip() for s in re.split(r'(?<=\.)\s+', t) if s.strip()]


def load_samples(prefix):
    out = {}
    for fn in sorted(glob.glob(f'{A}/gen_{prefix}_*.jsonl')):
        for l in open(fn):
            r = json.loads(l); out.setdefault(r['id'], r['samples'])
    return out


class Env:
    """deterministic realiser (port of realize.py sample mode + repair) with a CheXbert cache."""

    def __init__(self, S, samples, cx, repair=2, v2=False, min_n=1):
        self.S, self.cx, self.R, self.v2, self.min_n = S, cx, repair, v2, min_n  # min_n: a sampled sentence must occur in >= min_n samples
        self.D = [tuple(int(x) for x in r) for r in S['D'].tolist()]
        self.draft = [sents(t) for t in S['greedy']]
        self.cand = []
        need = set(SENT.values())
        for k, sid in enumerate(S['ids']):
            ss_all = [set(sents(x)) for x in samples.get(sid, [])]
            c = []
            for f in F13:
                cj = collections.Counter(s for st in ss_all for s in st if KRE[f].search(s.lower()))
                c.append(cj); need |= set(cj)
            self.cand.append(c)
            need |= set(self.draft[k])
        self.slab = {}
        self.slabels(sorted(need))
        self.cache = {}
        self.n_lab = 0

    def slabels(self, ss):
        new = [s for s in dict.fromkeys(ss) if s not in self.slab]
        if new:
            for s, l in zip(new, self.cx.label(new, bs=256)):
                self.slab[s] = frozenset(l)
        return [self.slab[s] for s in ss]

    def text(self, k, a):
        d = self.D[k]
        ss, add = list(self.draft[k]), []
        asserted = {F13[j] for j in range(13) if a[j]}
        for j, f in enumerate(F13):
            if a[j] == d[j]:
                continue
            ss = [s for s in ss if not KRE[f].search(s.lower()) and not (self.v2 and a[j] and contradicts(s, f))]
            c = self.cand[k][j]
            if a[j]:
                ok = [(n, -len(s), s) for s, n in c.items() if n >= self.min_n and f in self.slab[s] and not ((self.slab[s] - {NF}) - asserted)]
                add.append(max(ok)[2] if ok else SENT[f])
            else:
                ok = [(n, -len(s), s) for s, n in c.items() if n >= self.min_n and not (self.slab[s] - {NF})
                      and not any(KRE[g].search(s.lower()) or (self.v2 and contradicts(s, g)) for g in asserted if g != f)]
                if ok:
                    add.append(max(ok)[2])
        if self.v2:  # a kept (asserted) draft finding must not sit next to a normal statement about its organ
            for j, f in enumerate(F13):
                if a[j]:
                    ss = [s for s in ss if not contradicts(s, f)]
        for j, f in enumerate(F13):
            if a[j] and d[j] and not any(KRE[f].search(s.lower()) for s in ss + add):
                add.append(SENT[f])
        add = list(dict.fromkeys(add))
        return ' '.join(ss + add)

    def run(self, keys):
        """keys: iterable of (k, a-tuple). Fills the cache with (realised positive labels, text)."""
        todo = [key for key in dict.fromkeys(keys) if key not in self.cache]
        if not todo:
            return
        txt = [self.text(k, a) for k, a in todo]
        L = [set(l) for l in self.cx.label(txt, bs=256)]
        self.n_lab += len(txt)
        for rnd in range(self.R):
            fix = []
            for i, ((k, a), t) in enumerate(zip(todo, txt)):
                want = {F13[j] for j in range(13) if a[j]}
                got = L[i] & set(F13)
                extra, miss = got - want, want - got
                if not extra and not miss:
                    continue
                ss = sents(t)
                if extra:
                    keep = []
                    for s_, l_ in zip(ss, self.slabels(ss)):
                        if set(l_) & extra:
                            miss |= (set(l_) & want)
                        else:
                            keep.append(s_)
                    ss = keep
                for f in F13:
                    if f in miss and SENT[f] not in ss:
                        ss.append(SENT[f])
                new = ' '.join(ss)
                if new != t:
                    txt[i] = new; fix.append(i)
            if fix:
                for i, l in zip(fix, self.cx.label([txt[i] for i in fix], bs=256)):
                    L[i] = set(l)
                self.n_lab += len(fix)
        for key, l, t in zip(todo, L, txt):
            self.cache[key] = (frozenset(l), t)

    def z(self, k, a):
        l = self.cache[(k, a)][0]
        return [float(f in l) for f in F13]


def realised_reward(env, ks, acts, Y, Nm, Um, lam, nu):
    """acts [B,M,13] (0/1) for studies ks -> realised rewards [B,M] and realised label tensor."""
    B, M, _ = acts.shape
    keys = [(ks[b], tuple(int(x) for x in acts[b, m].tolist())) for b in range(B) for m in range(M)]
    env.run(keys)
    Z = torch.tensor([env.z(k, a) for k, a in keys]).view(B, M, 13)
    r = study_reward(Z, Y[:, None, :], Nm[:, None], Um[:, None], lam, nu)[0]
    return r, Z


def det_eval(env, net, S, idx=None):
    idx = list(range(len(S['ids']))) if idx is None else idx
    with torch.no_grad():
        a = (net(S['P'][idx], S['Q'][idx], S['D'][idx], S['C'][idx]) > 0).float()
    keys = [(k, tuple(int(x) for x in a[i].tolist())) for i, k in enumerate(idx)]
    env.run(keys)
    Z = torch.tensor([env.z(k, aa) for k, aa in keys])
    return a, Z, [env.cache[key][1] for key in keys]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True, help='label-space arbiter tag to start from (arb_<init>.pt/.json)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--check', action='store_true', help='only realise --init on test via Env and diff with realize.py output')
    ap.add_argument('--reward', default='real', choices=['real', 'label'])
    ap.add_argument('--alpha', type=float, default=0.15)
    ap.add_argument('--nu', type=float, default=0.05)
    ap.add_argument('--lam_lr', type=float, default=0.05)
    ap.add_argument('--lam_max', type=float, default=5.0)
    ap.add_argument('--G', type=int, default=8)
    ap.add_argument('--bs', type=int, default=64)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--repair', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--v2', type=int, default=0, help='realiser v2 (organ-level contradiction filter); 3 = v2 + sampled sentences need >= 2 of K samples')
    a = ap.parse_args()
    torch.manual_seed(a.seed); random.seed(a.seed)
    torch.set_num_threads(int(os.environ.get('ARB_THREADS', '4')))
    from report_reward import CheXbert
    cx = CheXbert(device='cuda' if torch.cuda.is_available() else 'cpu')
    Sp = load_split()
    tr, te = Sp['train'], Sp['test']
    cfg0 = json.load(open(f'{A}/arb_{a.init}.json'))
    c0 = cfg0['args']
    net = Arbiter(c0['hidden'], c0.get('inputs', 'pqdc'))
    net.load_state_dict(torch.load(f'{A}/arb_{a.init}.pt'))
    t0 = time.time()
    env_te = Env(te, load_samples('test'), cx, a.repair, v2=bool(a.v2), min_n=2 if a.v2 >= 3 else 1)
    print('test env ready', round(time.time() - t0), 's, sentences', len(env_te.slab), flush=True)
    if a.check:
        _, Z, txt = det_eval(env_te, net, te)
        ref = {json.loads(l)['question_id']: json.loads(l)['text'] for l in open(f'{A}/real_{a.init}_sample_r{a.repair}.preds.jsonl')}
        same = sum(ref[i] == t for i, t in zip(te['ids'], txt))
        print('CHECK identical texts', same, '/', len(txt), 'realised', json.dumps(op(Z, te['Y'], te['N'])), flush=True)
        for i, t in zip(te['ids'], txt):
            if ref[i] != t:
                print('DIFF', i, '\n  realize.py:', ref[i], '\n  env      :', t); break
        return
    env_tr = Env(tr, load_samples('train'), cx, a.repair, v2=bool(a.v2), min_n=2 if a.v2 >= 3 else 1)
    print('train env ready', round(time.time() - t0), 's', flush=True)
    lam = float(cfg0.get('lam', 0.5))
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    n = len(tr['ids'])
    hist = []
    _, Z0, _ = det_eval(env_tr, net, tr)
    print('init train realised', json.dumps(op(Z0, tr['Y'], tr['N'])), 'lam', round(lam, 3), flush=True)
    for ep in range(a.epochs):
        perm = torch.randperm(n).tolist()
        for s in range(0, n, a.bs):
            idx = perm[s:s + a.bs]
            logits = net(tr['P'][idx], tr['Q'][idx], tr['D'][idx], tr['C'][idx])
            pr = torch.sigmoid(logits)
            Y, Nm, Um = tr['Y'][idx], tr['N'][idx], tr['U'][idx]
            acts = torch.bernoulli(pr.detach().unsqueeze(1).expand(-1, a.G, -1))  # [B,G,13]
            eye = torch.eye(13)
            A_ = acts.unsqueeze(2).expand(-1, -1, 13, -1)  # [B,G,f,13]
            on, off = torch.maximum(A_, eye), A_ * (1 - eye)
            B = len(idx)
            if a.reward == 'real':
                r_on, _ = realised_reward(env_tr, idx, on.reshape(B, -1, 13), Y, Nm, Um, lam, a.nu)
                r_off, _ = realised_reward(env_tr, idx, off.reshape(B, -1, 13), Y, Nm, Um, lam, a.nu)
                r_on, r_off = r_on.view(B, a.G, 13), r_off.view(B, a.G, 13)
            else:
                Y_, N_, U_ = Y[:, None, None, :], Nm[:, None, None], Um[:, None, None]
                r_on = study_reward(on, Y_, N_, U_, lam, a.nu)[0]
                r_off = study_reward(off, Y_, N_, U_, lam, a.nu)[0]
            coef = ((acts - pr.detach().unsqueeze(1)) * (r_on - r_off)).detach()
            logp = acts * torch.log(pr.unsqueeze(1) + 1e-8) + (1 - acts) * torch.log(1 - pr.unsqueeze(1) + 1e-8)
            loss = -(coef * logp).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            nidx = [k for k, m in zip(idx, Nm.tolist()) if m]
            if nidx:  # dual ascent on the realised (or intended, for --reward label) FA of the deterministic policy
                ad, Zd, _ = det_eval(env_tr, net, tr, nidx) if a.reward == 'real' else (None, None, None)
                if a.reward == 'label':
                    with torch.no_grad():
                        Zd = (net(tr['P'][nidx], tr['Q'][nidx], tr['D'][nidx], tr['C'][nidx]) > 0).float()
                fa = (Zd.sum(-1) > 0).float().mean().item()
                lam = min(a.lam_max, max(0.0, lam + a.lam_lr * (fa - a.alpha)))
        ai, Zt, _ = det_eval(env_tr, net, tr)
        h = {'epoch': ep, 'lam': round(lam, 3), 'train_realised': op(Zt, tr['Y'], tr['N']),
             'train_intended': op(ai, tr['Y'], tr['N']), 'cache': len(env_tr.cache), 'labelled': env_tr.n_lab,
             'sec': round(time.time() - t0)}
        hist.append(h)
        print(json.dumps(h), flush=True)
    ai, Zt, txt = det_eval(env_te, net, te)
    res = {'args': dict(vars(a), mode='closed_loop', hidden=c0['hidden'], inputs=c0.get('inputs', 'pqdc')),
           'init': a.init, 'lam': lam, 'hist': hist,
           'train': hist[-1]['train_realised'] if hist else None,
           'test': op(Zt, te['Y'], te['N']), 'test_intended': op(ai, te['Y'], te['N'])}
    print('RESULT', a.tag, json.dumps({k: res[k] for k in ['train', 'test', 'test_intended']}), flush=True)
    torch.save(net.state_dict(), f'{A}/arb_{a.tag}.pt')
    json.dump(res, open(f'{A}/arb_{a.tag}.json', 'w'), indent=1)
    out_f = f'{A}/real_{a.tag}_sample_r{a.repair}' + (f'v{a.v2}' if a.v2 else '') + '.preds.jsonl'
    with open(out_f, 'w') as fo:
        for i, t in zip(te['ids'], txt):
            fo.write(json.dumps({'question_id': i, 'text': t}) + '\n')
    print('wrote', out_f, flush=True)


if __name__ == '__main__':
    main()
