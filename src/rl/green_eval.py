"""GREEN (Ostmeier et al., 2024; StanfordAIMI/GREEN-RadLlama2-7b) for one predictions file, resumable.
Uses the official green_score code (ext/GREEN_src) for the prompt, the chat template, generation and parsing; only the
`datasets` / sentence-transformers plumbing of its __call__ is bypassed (stubbed when missing).
Per study: GREEN = matched / (matched + clinically significant errors); error counts (a) false finding, (b) missing
finding, (c) location, (d) severity, (e) false comparison, (f) missing comparison.
Usage: python green_eval.py --preds X.preds.jsonl --out X.green [--bs 16] [--limit N]
Writes X.green.jsonl (per study, appended as it goes) and X.green.json (summary).
"""
import os, sys, json, types, argparse
E = '/mnt/afs/260010240/medhallu/ext'
sys.path.insert(0, f'{E}/GREEN_src/GREEN-main')
for name, attrs in [('datasets', {'Dataset': None}), ('datasets.distributed', {'split_dataset_by_node': None}),
                    ('sentence_transformers', {'SentenceTransformer': None})]:
    try:
        __import__(name)
    except Exception:
        m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m
import torch
from green_score.green import GREEN
from green_score.utils import make_prompt

ap = argparse.ArgumentParser()
ap.add_argument('--preds', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--bs', type=int, default=16)
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--data', default='/mnt/afs/260010240/medhallu/data_proc/iuxray-report/test.json')
a = ap.parse_args()

refs = {x['id']: x['answer'] for x in json.load(open(a.data))}
P = [json.loads(l) for l in open(a.preds)]
P = [(p['question_id'], p['text']) for p in P if p['question_id'] in refs]
if a.limit:
    P = P[:a.limit]
done = {}
if os.path.exists(a.out + '.jsonl'):
    for l in open(a.out + '.jsonl'):
        r = json.loads(l); done[r['id']] = r
todo = [(i, t) for i, t in P if i not in done]
print(f'{len(P)} studies, {len(done)} done, {len(todo)} to score', flush=True)
if todo:
    g = GREEN(f'{E}/models/GREEN-RadLlama2-7b', output_dir='/tmp', cpu=False, compute_summary_stats=False)
    with open(a.out + '.jsonl', 'a') as fo, torch.inference_mode():
        for k in range(0, len(todo), a.bs):
            chunk = todo[k:k + a.bs]
            resp = g.get_response({'prompt': [make_prompt(refs[i], t) for i, t in chunk]})
            for (i, t), r in zip(chunk, resp):
                cnt = g.compute_error_count(r)  # 6 significant-error counts + matched findings
                row = {'id': i, 'green': g.compute_green(r), 'errors': cnt[:6], 'matched': cnt[6], 'analysis': r}
                done[i] = row; fo.write(json.dumps(row) + '\n')
            fo.flush()
            print(f'{min(k + a.bs, len(todo))}/{len(todo)}', flush=True)
R = [done[i] for i, _ in P if i in done]
ok = [r for r in R if r['green'] is not None]
mean = lambda v: sum(v) / max(1, len(v))
summ = {'preds': a.preds, 'n': len(R), 'n_parsed': len(ok), 'green': 100 * mean([r['green'] for r in ok]),
        'false_finding_per_study': mean([(r['errors'][0] or 0) for r in R]),
        'missing_finding_per_study': mean([(r['errors'][1] or 0) for r in R]),
        'sig_errors_per_study': mean([sum(e or 0 for e in r['errors']) for r in R]),
        'matched_per_study': mean([(r['matched'] or 0) for r in R])}
json.dump(summ, open(a.out + '.json', 'w'), indent=1)
print('GREEN_DONE', json.dumps(summ), flush=True)
