"""Paper-rule scorer for any prediction files (same rule as src/pilot/gather_baselines.py).
SLAKE / VQA-RAD / PathVQA: closed := GT in {yes,no} (accuracy), others open (recall). IU-Xray-VQA / OmniMedVQA: closed by
answer_type. Usage: python score.py <dataset> <preds.jsonl> [more.jsonl ...]   (prints open, closed, n, file)"""
import os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pilot'))
from common import AFS, vqa_score


def score(f, gt, yn_rule):  # copied from gather_baselines.py (that module runs its collection at import time)
    o, c = [], []
    for l in open(f):
        try:
            p = json.loads(l)
        except json.JSONDecodeError:
            continue
        it = gt.get(p['question_id'])
        if it is None:
            continue
        closed = (it['answer'].strip().lower() in ('yes', 'no')) if yn_rule else it['answer_type'] == 'CLOSED'
        s = vqa_score(p['text'], it['answer'], 'CLOSED' if closed else 'OPEN')
        (c if closed else o).append(s['closed_hit'] if closed else s['recall'])
    if len(o) + len(c) < 0.98 * len(gt):
        return None
    m = lambda x: 100 * sum(x) / len(x) if x else None
    return m(o), m(c)


def score_file(D, f):
    gt = {x['id']: x for x in json.load(open(f'{AFS}/data_proc/{D}/test.json'))}
    return score(f, gt, D in ('SLAKE', 'vqa-rad', 'path-vqa'))


if __name__ == '__main__':
    D = sys.argv[1]
    for f in sys.argv[2:]:
        r = score_file(D, f)
        if r is None:
            print(f'   partial   {f}')
        else:
            o, c = r
            print(f'{o if o is not None else float("nan"):7.2f} {c if c is not None else float("nan"):7.2f}   {f}')
