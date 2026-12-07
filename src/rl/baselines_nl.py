"""Non-RL, labeller-independent baselines (reviewer: the CheXbert-in-the-loop realiser makes CheXbert evaluation
circular, and the arbiter's gain may not need the LVLM or RL at all). Decisions come from a saved arbiter tag.
  lex   : realiser v2 with the lexical labeller (lexlab.py) as sentence labeller, no closed-loop repair. CheXbert is
          nowhere in the loop.
  tmpl  : probe/arbiter -> template report, no LVLM text: the most frequent normal training reference, with the
          sentences about each asserted finding (keyword or organ-level normal statement) replaced by one template
          sentence.
  rrlex : rerank, no editing: among MedAlign's greedy report and its K = 16 samples, the report whose lexical labels
          are closest (Hamming over 13 findings) to the decisions; ties -> greedy first, then sample order.
  rrcx  : the same with CheXbert report labels (labeller-dependent upper bound of reranking).
  retr  : retrieval realiser: the most frequent training reference whose 13-finding label set equals the decisions
          (else the nearest label set by Jaccard). Radiologist language, no LVLM text.
Writes runs/rl/arb/bl_<sys>_<tag>.preds.jsonl.  Usage: python baselines_nl.py [--sys lex,tmpl,rrlex,rrcx] tag1 ...
"""
import os, sys, json, collections, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from arb_rl import A, D, F13, NF, load_split
from arb_real import Env, load_samples, contradicts, KRE
from cad_rule import SENT
from realize import decisions
import lexlab


class LexEnv(Env):
    def slabels(self, ss):
        for s in dict.fromkeys(ss):
            if s not in self.slab:
                self.slab[s] = lexlab.sent_labels(s)
        return [self.slab[s] for s in ss]


def normal_template():
    items = {x['id']: x for x in json.load(open(f'{D}/train.json'))}
    tr = load_split()['train']
    c = collections.Counter(items[i]['answer'].strip() for i, n in zip(tr['ids'], tr['N'].tolist()) if n and i in items)
    t, n = c.most_common(1)[0]
    print('normal template', repr(t), n, 'of', sum(c.values()), flush=True)
    return t


def tmpl_text(t0, a):
    ss = lexlab.sents(t0)
    asserted = [f for j, f in enumerate(F13) if a[j]]
    for f in asserted:
        ss = [s for s in ss if not KRE[f].search(s.lower()) and not contradicts(s, f)]
    return ' '.join(ss + [SENT[f] for f in asserted])


def retr_bank():
    """retrieval realiser: training references indexed by their 13-finding CheXbert label set (the arbiter's Y).
    Unlabelled training references are excluded, so the empty set holds only normal studies."""
    items = {x['id']: x for x in json.load(open(f'{D}/train.json'))}
    tr = load_split()['train']
    bank = collections.defaultdict(collections.Counter)
    for i, y, n in zip(tr['ids'], tr['Y'].tolist(), tr['N'].tolist()):
        if i in items and (n or any(v > 0 for v in y)):
            bank[frozenset(f for f, v in zip(F13, y) if v > 0)][items[i]['answer'].strip()] += 1
    print('retrieval bank:', len(bank), 'label sets,', sum(sum(c.values()) for c in bank.values()), 'reports', flush=True)
    return bank


def retr_text(bank, a):
    """the most frequent training report with exactly the decided label set; else the label set with the highest
    Jaccard overlap (ties: the larger pool), then its most frequent report."""
    want = frozenset(f for f, v in zip(F13, a) if v)
    k = want if want in bank else max(bank, key=lambda s: (len(s & want) / max(1, len(s | want)), sum(bank[s].values())))
    return bank[k].most_common(1)[0][0]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--sys', default='lex,tmpl,rrlex,rrcx')
    ap.add_argument('tags', nargs='+')
    a = ap.parse_args()
    systems = a.sys.split(',')
    te = load_split()['test']
    samples = load_samples('test')
    env = LexEnv(te, samples, None, repair=0, v2=True, min_n=1) if 'lex' in systems else None
    t0 = normal_template() if 'tmpl' in systems else None
    bank = retr_bank() if 'retr' in systems else None
    cands = [[g] + samples.get(sid, []) for sid, g in zip(te['ids'], te['greedy'])]
    flat = [t for c in cands for t in c]
    vec = lambda L: torch.tensor([[float(f in l) for f in F13] for l in L])
    lab = {}
    if 'rrlex' in systems:
        lab['rrlex'] = vec([lexlab.report_labels(t) for t in flat])
    if 'rrcx' in systems:
        from report_reward import CheXbert
        cx = CheXbert(device='cuda' if torch.cuda.is_available() else 'cpu')
        lab['rrcx'] = vec(cx.label(flat, bs=256))
    off = [0]
    for c in cands:
        off.append(off[-1] + len(c))
    for tag in a.tags:
        S, dec = decisions(tag)
        assert list(S['ids']) == list(te['ids'])
        for sy in systems:
            out_f = f'{A}/bl_{sy}_{tag}.preds.jsonl'
            if sy == 'lex':
                txt = [env.text(k, tuple(int(x) for x in dec[k].tolist())) for k in range(len(te['ids']))]
            elif sy == 'tmpl':
                txt = [tmpl_text(t0, dec[k].tolist()) for k in range(len(te['ids']))]
            elif sy == 'retr':
                txt = [retr_text(bank, dec[k].tolist()) for k in range(len(te['ids']))]
            else:
                txt = []
                for k, c in enumerate(cands):
                    d = (lab[sy][off[k]:off[k + 1]] - dec[k]).abs().sum(-1)
                    txt.append(c[int(torch.argmin(d))])  # argmin returns the first minimum: greedy, then sample order
            with open(out_f, 'w') as fo:
                for i, t in zip(te['ids'], txt):
                    fo.write(json.dumps({'question_id': i, 'text': t}) + '\n')
            print('wrote', out_f, flush=True)
    print('BASELINES_DONE', flush=True)