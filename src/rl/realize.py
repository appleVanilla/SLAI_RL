"""Realise arbiter decisions as a report, in reader 1's own words.
For each test study, start from the LVLM draft (greedy). For a finding f the arbiter asserts but the draft does not, drop
the draft's sentences about f's anatomy (cad_rule.KEY) and add the consensus sentence among the LVLM's K sampled reports
that CheXbert labels positive for f (and for no finding the arbiter rejected); fall back to the template sentence.
For a finding the draft asserts but the arbiter rejects, drop its sentences and add the consensus sampled sentence about
the same anatomy that CheXbert labels negative/normal (if any).
Usage: python realize.py --tag <arbiter tag> [--mode sample|template]   -> runs/rl/arb/real_<tag>_<mode>.preds.jsonl
"""
import os, sys, json, re, glob, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
import arb_rl
from arb_rl import A, F13, NF, Arbiter, load_split, load_ext, edit_reports
from cad_rule import SENT, KEY


def decisions(tag, ext=''):
    """test decisions of a saved arbiter; ext = name of an external reader-1 feature set (feats_<ext>.pt)."""
    cfg = json.load(open(f'{A}/arb_{tag}.json'))['args']
    S = load_ext(ext) if ext else load_split()['test']
    if cfg['mode'] == 'rule':
        thr = json.load(open(f'{A}/arb_{tag}.json'))['thr']
        a = ((S['P'] > thr) | (S['D'] > 0)).float() if cfg.get('keep_draft', 1) else (S['P'] > thr).float()
    else:
        net = Arbiter(cfg['hidden'], cfg.get('inputs', 'pqd'))
        net.load_state_dict(torch.load(f'{A}/arb_{tag}.pt'))
        thr = json.load(open(f'{A}/arb_{tag}.json')).get('thr_logit', 0.0)  # 0 = probability 0.5; sup_np calibrates it
        gate = json.load(open(f'{A}/arb_{tag}.json')).get('gate_logit')  # sup_np2: coupled two-threshold plug-in
        with torch.no_grad():
            z = net(S['P'], S['Q'], S['D'], S['C'])
            a = (z > thr).float()
            if gate is not None:
                a = a * (z.max(-1, keepdim=True).values > gate).float()
    return S, a


def sents(t):
    return [s.strip() for s in re.split(r'(?<=\.)\s+', t) if s.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--mode', default='sample', choices=['sample', 'template'])
    ap.add_argument('--ext', default='', help='external reader 1 (e.g. huatuo): features feats_<ext>.pt, samples gen_<ext>_*.jsonl')
    ap.add_argument('--repair', type=int, default=0, help='closed-loop rounds: relabel the realised report; restate a missing intended finding (template), drop sentences carrying an unintended one')
    a = ap.parse_args()
    S, dec = decisions(a.tag, a.ext)
    out_f = f'{A}/real_{a.tag}' + (f'_{a.ext}' if a.ext else '') + f'_{a.mode}' + (f'_r{a.repair}' if a.repair else '') + '.preds.jsonl'
    if a.mode == 'template':
        txt = edit_reports(S['greedy'], dec, S['D'])
    else:
        samples = {}
        gname = a.ext or 'test'
        for fn in sorted(glob.glob(f'{A}/gen_{gname}_*.jsonl')):
            for l in open(fn):
                r = json.loads(l); samples.setdefault(r['id'], r['samples'])
        # candidate sentences per (study, finding) and their frequency across samples
        need, cand = [], {}
        for k, (sid, ai, di) in enumerate(zip(S['ids'], dec.tolist(), S['D'].tolist())):
            for j, f in enumerate(F13):
                if ai[j] != di[j]:
                    c = collections.Counter(s for smp in samples.get(sid, []) for s in set(sents(smp)) if re.search(KEY[f], s.lower()))
                    cand[(k, j)] = c
                    need += list(c)
        uniq = sorted(set(need))
        from report_reward import CheXbert
        cx = CheXbert(device='cuda' if torch.cuda.is_available() else 'cpu')
        lab = dict(zip(uniq, cx.label(uniq))) if uniq else {}
        txt, n_samp, n_tmpl, n_neg = [], 0, 0, 0
        for k, (t, ai, di) in enumerate(zip(S['greedy'], dec.tolist(), S['D'].tolist())):
            ss, add = sents(t), []
            asserted = {F13[j] for j in range(13) if ai[j]}
            for j, f in enumerate(F13):
                if ai[j] == di[j]:
                    continue
                ss = [s for s in ss if not re.search(KEY[f], s.lower())]
                c = cand[(k, j)]
                if ai[j]:  # assert f in reader 1's words: positive for f, no rejected finding
                    ok = [(n, -len(s), s) for s, n in c.items() if f in lab[s] and not ((lab[s] - {NF}) - asserted)]
                    if ok:
                        add.append(max(ok)[2]); n_samp += 1
                    else:
                        add.append(SENT[f]); n_tmpl += 1
                else:  # retract f: the consensus normal statement about the same anatomy, if any; it must not
                    # touch the anatomy of a finding that stays asserted (it could negate it)
                    ok = [(n, -len(s), s) for s, n in c.items() if not (lab[s] - {NF})
                          and not any(re.search(KEY[g], s.lower()) for g in asserted if g != f)]
                    if ok:
                        add.append(max(ok)[2]); n_neg += 1
            for j, f in enumerate(F13):  # kept draft findings whose sentence was dropped by another edit are restated
                if ai[j] and di[j] and not any(re.search(KEY[f], s.lower()) for s in ss + add):
                    add.append(SENT[f])
            add = list(dict.fromkeys(add))
            txt.append(' '.join(ss + add))
        print(f'assert from samples {n_samp}, template {n_tmpl}; retractions with a normal statement {n_neg}', flush=True)
    if a.repair:
        from report_reward import CheXbert
        cx = CheXbert(device='cuda' if torch.cuda.is_available() else 'cpu')
        for rnd in range(a.repair):
            L = cx.label(txt)
            n_add = n_drop = 0
            for k, ai in enumerate(dec.tolist()):
                want = {F13[j] for j in range(13) if ai[j]}
                got = set(L[k]) & set(F13)
                extra, miss = got - want, want - got
                if not extra and not miss:
                    continue
                ss = sents(txt[k])
                if extra:
                    sl = cx.label(ss) if ss else []
                    keep = []
                    for s_, l_ in zip(ss, sl):
                        if set(l_) & extra:
                            n_drop += 1
                            miss |= (set(l_) & want)  # an intended finding in a dropped sentence is restated
                        else:
                            keep.append(s_)
                    ss = keep
                for f in F13:
                    if f in miss and SENT[f] not in ss:
                        ss.append(SENT[f]); n_add += 1
                txt[k] = ' '.join(ss)
            print(f'repair round {rnd}: dropped {n_drop} sentences, restated {n_add} findings', flush=True)
    with open(out_f, 'w') as fo:
        for i, t in zip(S['ids'], txt):
            fo.write(json.dumps({'question_id': i, 'text': t}) + '\n')
    # label-space check of the realised text
    from report_reward import CheXbert
    cx = CheXbert(device='cuda' if torch.cuda.is_available() else 'cpu')
    L = cx.label(txt)
    R = torch.tensor([[float(f in m) for f in F13] for m in L])
    print('realised', a.mode, json.dumps(arb_rl.op(R, S['Y'], S['N'])), 'intended', json.dumps(arb_rl.op(dec, S['Y'], S['N'])), flush=True)
    print('wrote', out_f, flush=True)


if __name__ == '__main__':
    main()
