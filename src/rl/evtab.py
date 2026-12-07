import json, glob, os, re, sys
P = '/mnt/afs/260010240/medhallu/logs/rl'
for t in sys.argv[1:]:
    pre = f'{P}/rl_llava_iuxray-report_{t}_'
    # exact tag: the rest of the name must be the ACP job id (e.g. om-<32 hex>-worker-0.log), not another tag suffix
    fs = sorted([f for f in glob.glob(pre + '*') if re.match(r'[a-z]{2}-[0-9a-f]{32}', f[len(pre):])], key=os.path.getmtime)
    if not fs:
        print(t, 'no log'); continue
    print('==', t, f'({len(fs)} log)')
    seen = {}
    for fn in fs:  # all logs of the tag (spot restarts), later entries win
        for l in open(fn, errors='ignore'):
            if l.startswith('{') and '"eval"' in l:
                d = json.loads(l); seen[d['step']] = d
            elif 'Traceback' in l:
                print(' TRACEBACK in', os.path.basename(fn))
    for st in sorted(seen):
        d = seen[st]; e = d['eval']['image']
        print(' step', st, {k: round(e[k], 1) for k in ['rougeL', 'distinct', 'abn_sens', 'abn_any_hit', 'abn_all_negative', 'normal_false_alarm']}, 'lam', None if d.get('lam') is None else round(d['lam'], 3), 'cf', d.get('cf_frac'))