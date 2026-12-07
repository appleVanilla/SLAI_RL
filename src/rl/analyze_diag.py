"""Offline analysis of diag_prior.py outputs: decision rules on candidate log-probs + RL saturation stats.

python analyze_diag.py <diag.json> [more.json ...]
Candidate scores s_img, s_blind, s_gray are sequence log-probs (incl. EOS) of each candidate answer.
Rules (argmax over the candidate set C):
  greedy-proxy  : s_img
  SP(beta)      : s_img - beta * s_blind                (surprisingly-popular / likelihood ratio vs. the no-image prior)
  SPgray(beta)  : s_img - beta * s_gray
  SP+plaus(tau) : SP restricted to candidates with p_img(a) >= tau * max_a p_img(a)   (adaptive plausibility, VCD-style)
Prior-locked items: argmax s_img == argmax s_blind.
"""
import sys, json, math, collections


def nrm(s):
    return ' '.join(s.lower().replace('.', ' ').split())


def lse(v):
    m = max(v)
    return m + math.log(sum(math.exp(x - m) for x in v))


def decide(c, rule, beta=1.0, tau=0.0):
    si = [x['img'] for x in c]
    if rule == 'img':
        sc = si
    elif rule == 'sp':
        sc = [x['img'] - beta * x['blind'] for x in c]
    elif rule == 'spg':
        sc = [x['img'] - beta * x['gray'] for x in c]
    else:
        raise ValueError(rule)
    if tau > 0:
        li = [s - lse(si) for s in si]
        mx = max(li)
        ok = [l >= mx + math.log(tau) for l in li]
        sc = [s if o else -1e9 for s, o in zip(sc, ok)]
    return max(range(len(c)), key=lambda k: sc[k])


def run(path):
    D = json.load(open(path))
    T = D['test']
    print('=' * 100)
    print(path, json.dumps(D['summary']))
    rules = [('img', {}), ('sp', {'beta': 0.5}), ('sp', {'beta': 1.0}), ('spg', {'beta': 0.5}), ('spg', {'beta': 1.0}),
             ('sp', {'beta': 0.5, 'tau': 0.1}), ('sp', {'beta': 1.0, 'tau': 0.1}), ('sp', {'beta': 1.0, 'tau': 0.3}),
             ('sp', {'beta': 2.0, 'tau': 0.1})]
    for part in ('closed', 'open'):
        items = [t for t in T if t['closed'] == (part == 'closed') and len(t['cands']) > 1]
        if not items:
            continue
        gt_in = [t for t in items if any(nrm(c['cand']) == nrm(t['gt']) for c in t['cands'])]
        locked = [t for t in gt_in if max(range(len(t['cands'])), key=lambda k: t['cands'][k]['img']) ==
                  max(range(len(t['cands'])), key=lambda k: t['cands'][k]['blind'])]
        lk = set(id(t) for t in locked)
        print(f'-- {part}: n={len(items)} gt-in-candidates={len(gt_in)} prior-locked(img argmax == blind argmax)={len(locked)}')
        base = None
        for r, kw in rules:
            hit = lambda t: nrm(t['cands'][decide(t['cands'], r, **kw)]['cand']) == nrm(t['gt'])
            acc = sum(hit(t) for t in gt_in) / max(1, len(gt_in))
            al = sum(hit(t) for t in locked) / max(1, len(locked))
            anl = sum(hit(t) for t in gt_in if id(t) not in lk) / max(1, len(gt_in) - len(locked))
            if base is None:
                base = {id(t): hit(t) for t in gt_in}
            fixed = sum(1 for t in gt_in if hit(t) and not base[id(t)])
            broke = sum(1 for t in gt_in if not hit(t) and base[id(t)])
            print(f'   {r:4s} {str(kw):28s} acc={100*acc:6.2f} locked={100*al:6.2f} unlocked={100*anl:6.2f} '
                  f'fixed={fixed:4d} broke={broke:4d}')
        # evidence strength of correct vs wrong greedy-proxy answers
        lr_c, lr_w = [], []
        for t in gt_in:
            k = decide(t['cands'], 'img')
            c = t['cands']
            li = [x['img'] for x in c]; lb = [x['blind'] for x in c]
            lr = (li[k] - lse(li)) - (lb[k] - lse(lb))
            (lr_c if nrm(c[k]['cand']) == nrm(t['gt']) else lr_w).append(lr)
        if lr_c and lr_w:
            auc = sum((a > b) + 0.5 * (a == b) for a in lr_c for b in lr_w) / (len(lr_c) * len(lr_w))
            print(f'   LR(img vs blind) of chosen answer: correct mean {sum(lr_c)/len(lr_c):.3f} (n={len(lr_c)}), '
                  f'wrong mean {sum(lr_w)/len(lr_w):.3f} (n={len(lr_w)}), AUROC(correct>wrong)={auc:.3f}')
    tr = D.get('train', [])
    if tr:
        bt = collections.Counter(r['type'] for r in tr)
        for ty in bt:
            rr = [r for r in tr if r['type'] == ty]
            inf = sum(1 for r in rr if max(r['rewards']) - min(r['rewards']) > 1e-6) / len(rr)
            ainf = sum(1 for r in rr if max(r['aug_rewards']) - min(r['aug_rewards']) > 1e-6) / len(rr)
            mr = sum(sum(r['rewards']) / len(r['rewards']) for r in rr) / len(rr)
            amr = sum(sum(r['aug_rewards']) / len(r['aug_rewards']) for r in rr) / len(rr)
            print(f'-- train {ty}: n={len(rr)} informative groups orig={100*inf:.1f}% aug={100*ainf:.1f}% '
                  f'mean reward orig={mr:.3f} aug={amr:.3f}')


if __name__ == '__main__':
    for p in sys.argv[1:]:
        run(p)
