"""Realise many saved arbiters on the test split with the shared Env (identical to realize.py --mode sample --repair 2,
checked 590/590), writing real_<tag>_sample_r2.preds.jsonl and printing realised vs intended operating points.
Usage: python real_many.py tag1 tag2 ...   (skips tags whose output exists)
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from arb_rl import A, op, load_split, load_ext
from arb_real import Env, load_samples
from realize import decisions

if __name__ == '__main__':
    from report_reward import CheXbert
    cx = CheXbert(device='cuda' if torch.cuda.is_available() else 'cpu')
    EXT = os.environ.get('REAL_EXT', '')  # external reader 1 (e.g. huatuo): feats_<ext>.pt + gen_<ext>_*.jsonl
    te = load_ext(EXT) if EXT else load_split()['test']
    VER = int(os.environ.get('REAL_V2', '0'))  # 0 = v1, 2 = contradiction filter, 3 = + min 2 supporting samples
    env = Env(te, load_samples(EXT or 'test'), cx, repair=2, v2=VER >= 2, min_n=2 if VER >= 3 else 1)
    for tag in sys.argv[1:]:
        out_f = f'{A}/real_{tag}' + (f'_{EXT}' if EXT else '') + '_sample_r2' + (f'v{VER}' if VER >= 2 else '') + '.preds.jsonl'
        if os.path.exists(out_f) or not os.path.exists(f'{A}/arb_{tag}.json'):
            continue
        S, dec = decisions(tag, EXT)
        keys = [(k, tuple(int(x) for x in dec[k].tolist())) for k in range(len(S['ids']))]
        env.run(keys)
        Z = torch.tensor([env.z(k, a) for k, a in keys])
        with open(out_f + '.tmp', 'w') as fo:
            for i, key in zip(S['ids'], keys):
                fo.write(json.dumps({'question_id': i, 'text': env.cache[key][1]}) + '\n')
        os.replace(out_f + '.tmp', out_f)
        print('realised', tag, json.dumps(op(Z, S['Y'], S['N'])), 'intended', json.dumps(op(dec, S['Y'], S['N'])), flush=True)
    print('REAL_MANY_DONE', flush=True)
