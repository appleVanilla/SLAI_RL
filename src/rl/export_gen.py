"""Export generator-RL monitor curves (120-study eval every 50 steps) for the given tags.
Usage: python export_gen.py out.json tag [tag ...]   (tags are exact; all logs of a tag merged, later entries win)
"""
import json, glob, os, re, sys
P = '/mnt/afs/260010240/medhallu/logs/rl'
K = ['rougeL', 'distinct', 'abn_sens', 'abn_any_hit', 'abn_all_negative', 'normal_false_alarm']
out = {}
for t in sys.argv[2:]:
    pre = f'{P}/rl_llava_iuxray-report_{t}_'
    fs = sorted([f for f in glob.glob(pre + '*') if re.match(r'[a-z]{2}-[0-9a-f]{32}', f[len(pre):])], key=os.path.getmtime)
    seen = {}
    for fn in fs:
        for l in open(fn, errors='ignore'):
            if l.startswith('{') and '"eval"' in l:
                d = json.loads(l)
                seen[d['step']] = dict({k: d['eval']['image'][k] for k in K}, step=d['step'], lam=d.get('lam'))
    out[t] = [seen[s] for s in sorted(seen)]
    print(t, len(out[t]), 'evals')
json.dump(out, open(sys.argv[1], 'w'), indent=0)
