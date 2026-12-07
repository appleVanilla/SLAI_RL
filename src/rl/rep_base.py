"""Clinical operating-point metrics (same labeller and definitions as the RL eval: report_reward.op_metrics) for
existing report prediction files.  Usage: python rep_base.py <preds.jsonl> [...]"""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report_reward import CheXbert, rouge_l, op_metrics
AFS = '/mnt/afs/260010240/medhallu'
items = {x['id']: x for x in json.load(open(f'{AFS}/data_proc/iuxray-report/test.json'))}
cx = CheXbert(os.environ.get('DEV', 'cpu'))
ids = list(items)
REF = dict(zip(ids, cx.label([items[i]['answer'] for i in ids])))
for f in sys.argv[1:]:
    P = [json.loads(l) for l in open(f)]
    P = [p for p in P if p['question_id'] in items]
    its = [items[p['question_id']] for p in P]
    texts = [p['text'] for p in P]
    labs = cx.label(texts)
    tp = fp = fn = 0
    for it, m in zip(its, labs):
        R = REF[it['id']]; tp += len(m & R); fp += len(m - R); fn += len(R - m)
    r = {'n': len(P), 'rougeL': 100 * sum(rouge_l(t, it['answer']) for t, it in zip(texts, its)) / len(its),
         'mF1_14': 100 * 2 * tp / max(1, 2 * tp + fp + fn), 'distinct': len(set(texts))}
    r.update(op_metrics(labs, [REF[it['id']] for it in its]))
    print(f.replace(AFS + '/runs/', ''), json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()}), flush=True)