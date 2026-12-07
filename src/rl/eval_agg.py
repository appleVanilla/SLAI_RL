"""Evaluate a MedAlign checkpoint plus a weighted sum of RL LoRA deltas (cross-fitted aggregation), or a weight-average of
several merged policies (soup).

  delta mode : theta = merge(base, init) + sum_k w_k * Delta_k        (--deltas d1,d2 --weights 0.5,0.5)
  soup  mode : theta = sum_j v_j * merge(base, init_j, delta_j)        (--soup init1:delta1,init2:delta2)
The steering matrix W of MedAlign is taken from --init (delta mode) or averaged over the soup members' inits.
Writes <out>.{image,blind}.preds.jsonl and <out>.metrics.json like eval_vqa.py.
"""
import os, sys, json, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pilot'))
import torch
from peft import PeftModel
from safetensors.torch import load_file
import common as C
from common import load_json, seed_all, AFS
from backend import get_backend
from eval_vqa import evaluate, summarize

ap = argparse.ArgumentParser()
ap.add_argument('--backend', default='llava')
ap.add_argument('--dataset', default='SLAKE')
ap.add_argument('--init', default=None)
ap.add_argument('--deltas', default='')
ap.add_argument('--weights', default='')
ap.add_argument('--soup', default='')
ap.add_argument('--modes', default='image,blind')
ap.add_argument('--beams', type=int, default=1)
ap.add_argument('--out', required=True)
ap.add_argument('--hint_input', default='none', choices=['none', 'expert'], help='reports: second-reader flags in the prompt (as rl_train --hint_input)')
ap.add_argument('--sr_test', default='full')
ap.add_argument('--hint_thr', type=float, default=0.5)
ap.add_argument('--hint_k', type=int, default=2)
a = ap.parse_args()
seed_all(0)


def merge_scaled(model, ad, w):
    pm = PeftModel.from_pretrained(model, ad)
    for m in pm.modules():
        if hasattr(m, 'scaling') and isinstance(m.scaling, dict) and 'default' in m.scaling:
            m.scaling['default'] *= w
    return pm.merge_and_unload()


REPORT = a.dataset.endswith('-report')
be = get_backend(a.backend, suffix=not REPORT)  # reports: no short-answer suffix (as eval_report.py)
model = be.model
Ws = []
if a.soup:
    members = [m.split(':') for m in a.soup.split(',')]
    base_sd = {k: v.detach().to('cpu', copy=True) for k, v in model.state_dict().items()}  # host RAM, bf16
    acc, n = None, len(members)
    for init, delta in members:
        model.load_state_dict(base_sd)
        m = PeftModel.from_pretrained(model, init).merge_and_unload()
        if delta and delta != '-':
            m = merge_scaled(m, delta, 1.0)
        sd = m.state_dict()
        if acc is None:
            acc = {k: (v.float() / n).to('cpu', base_sd[k].dtype) for k, v in sd.items()}
        else:
            for k in acc:
                acc[k] = (acc[k].float() + sd[k].float().cpu() / n).to(base_sd[k].dtype)
        sw = os.path.join(init, 'steer_W.safetensors')
        if os.path.exists(sw):
            Ws.append(load_file(sw))
        model = m
    model.load_state_dict(acc)
    del base_sd, acc
else:
    model = PeftModel.from_pretrained(model, a.init).merge_and_unload()
    sw = os.path.join(a.init, 'steer_W.safetensors')
    if os.path.exists(sw):
        Ws.append(load_file(sw))
    ds = [x for x in a.deltas.split(',') if x]
    ws = [float(x) for x in a.weights.split(',')] if a.weights else [1.0] * len(ds)
    for ad, w in zip(ds, ws):
        model = merge_scaled(model, ad, w)
if Ws:
    from align import LlavaAligner
    al = LlavaAligner(model, layer=int(Ws[0]['layer']), steer=True, with_expert=False)
    al.W.data.copy_(sum(w['W'] for w in Ws).cuda() / len(Ws))
    al.install_callback()
    print('steering W (mean of', len(Ws), ') at layer', int(Ws[0]['layer']), flush=True)
model.eval()
be.model = model
d = f'{AFS}/data_proc/{a.dataset}'
items = load_json(f'{d}/test.json')
if a.hint_input == 'expert':  # identical prompt construction to rl_train.py --hint_input expert
    from second_reader import SecondReader
    _sr = SecondReader(a.sr_test)

    def _cad(it):
        p = _sr.probs([it['image']])[0]
        fl = [(_sr.labels[j], float(p[j])) for j in torch.argsort(p, descending=True).tolist()
              if _sr.labels[j] != 'No Finding' and p[j] > a.hint_thr][:a.hint_k]
        s_ = ', '.join(f'{n.lower()} ({q:.2f})' for n, q in fl) if fl else 'no finding'
        return dict(it, question=it['question'] + f' Second reader (expert image classifier) flags: {s_}.')
    items = [_cad(it) for it in items]
os.makedirs(os.path.dirname(a.out), exist_ok=True)
allm = {'args': vars(a)}
if REPORT:  # greedy/beam report generation; score with rep_base.py and report_metrics.py
    t0 = time.time()
    with open(f'{a.out}.preds.jsonl', 'w') as f:
        for s0 in range(0, len(items), 16):
            ch = items[s0:s0 + 16]
            _, tx = be.generate(model, [be.make(it, f'{d}/images', 'image') for it in ch], max_new_tokens=160,
                                do_sample=False, num_beams=a.beams, repetition_penalty=1.0)
            for it, t in zip(ch, tx):
                f.write(json.dumps({'question_id': it['id'], 'text': t}) + '\n')
    json.dump({'args': vars(a), 'secs': time.time() - t0}, open(a.out + '.metrics.json', 'w'), indent=1)
    print('REPORTS DONE', a.out, flush=True)
    sys.exit(0)
for mode in a.modes.split(','):
    t0 = time.time()
    preds = evaluate(be, model, items, f'{d}/images', mode=mode, num_beams=a.beams, bs=8 if C.SMALL_GPU else 32)
    met, _ = summarize(items, preds)
    met['secs'] = time.time() - t0
    allm[mode] = met
    with open(f'{a.out}.{mode}.preds.jsonl', 'w') as f:
        for p in preds:
            f.write(json.dumps(p) + '\n')
    print(mode, json.dumps(met), flush=True)
json.dump(allm, open(a.out + '.metrics.json', 'w'), indent=1)
