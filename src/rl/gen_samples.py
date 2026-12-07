"""Reader-1 evidence for double-reading arbitration: for every study, the greedy draft report and K sampled reports
(temperature 1, top_k 0) of an LVLM report generator. Resumable (appends; skips ids already written).
Honest features on training studies come from the fold policy that was NOT trained on that fold.
Usage: python gen_samples.py --adapter <dir> --items <json|test> --out <jsonl> [--K 16] [--bs 4]
Output lines: {"id", "greedy", "samples": [K texts]}
"""
import os, sys, json, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pilot'))
import torch
from common import load_json, seed_all, AFS
from backend import get_backend
from eval_report import load_model_with_adapter

ap = argparse.ArgumentParser()
ap.add_argument('--adapter', required=True)
ap.add_argument('--items', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--K', type=int, default=16)
ap.add_argument('--bs', type=int, default=4)
ap.add_argument('--backend', default='llava', choices=['llava', 'huatuo'])
ap.add_argument('--max_new_tokens', type=int, default=160)  # 256 for MIMIC-CXR (Findings + Impression)
a = ap.parse_args()
seed_all(0)
d = f'{AFS}/data_proc/' + os.environ.get('MH_DATA', 'iuxray-report')  # dataset switch; unset = IU-Xray
items = load_json(f'{d}/test.json') if a.items == 'test' else load_json(a.items)
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        try:
            done.add(json.loads(l)['id'])
        except Exception:
            pass
todo = [x for x in items if x['id'] not in done]
print(f'{len(items)} items, {len(done)} done, {len(todo)} to go', flush=True)
if not todo:
    print('ALL DONE', flush=True); sys.exit(0)
be = get_backend(a.backend, suffix=False)
model = load_model_with_adapter(be, a.adapter)
be.model = model
t0 = time.time()
with open(a.out, 'a') as f:
    for s in range(0, len(todo), a.bs):
        ch = todo[s:s + a.bs]
        its = [be.make(it, f'{d}/images', 'image') for it in ch]
        with torch.no_grad():
            _, gt = be.generate(model, its, max_new_tokens=a.max_new_tokens, do_sample=False)
            _, sm = be.generate(model, its, max_new_tokens=a.max_new_tokens, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                num_return_sequences=a.K)
        for i, it in enumerate(ch):
            f.write(json.dumps({'id': it['id'], 'greedy': gt[i], 'samples': sm[i * a.K:(i + 1) * a.K]}) + '\n')
        f.flush()
        if (s // a.bs) % 20 == 0:
            print(f'{s + len(ch)}/{len(todo)} {time.time() - t0:.0f}s', flush=True)
print('ALL DONE', flush=True)
