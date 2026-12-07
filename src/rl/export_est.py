"""Export the test metrics of the preregistered estimator grid (pc and pc_llv inputs, dual ascent and fixed lambda) to one
json for the paper's figure/table scripts: runs/rl/arb/export_est.json  {tag: test-metrics dict}."""
import glob, json, os, re

A = '/mnt/afs/260010240/medhallu/runs/rl/arb'
PAT = re.compile(r'arb_(g_(?:rloo|exact|a2c|ppo|bstd|grpo|cgrpo|in)pc(?:_llv)?_a0\.(?:1|15|2)_s\d'
                 r'|g_np2pc(?:_llv)?_n0\.05_a0\.(?:1|15|2)_s\d'
                 r'|g_fix_(?:rloo|a2c|ppo|bstd|grpo)pc_l(?:0\.1|1\.0|5\.0)_s\d)\.json$')
out = {}
for f in sorted(glob.glob(f'{A}/arb_g_*.json')):
    m = PAT.search(os.path.basename(f))
    if m:
        d = json.load(open(f))
        out[m.group(1)] = {k: d['test'][k] for k in ('abn_sens', 'normal_FA', 'macroF1_label') if k in d.get('test', {})}
json.dump(out, open(f'{A}/export_est.json', 'w'))
print('exported', len(out))
