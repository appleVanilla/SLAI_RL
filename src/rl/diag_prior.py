"""Inference-only diagnostics shared by several RL ideas (run from src/pilot so sibling imports resolve).

Part A (test set): for each item score a small candidate answer set under the real image, no image (blind) and a
gray image; save per-candidate sequence log-probs so that decision rules (greedy proxy, surprisingly-popular /
likelihood-ratio, VCD-style) can be compared offline.
Part B (train set): sample G answers at temperature T for a subset of training items and record rewards, to measure
how saturated RL after SFT is (fraction of informative groups) and how often sampled answers equal the blind answer.

Usage: python diag_prior.py --backend llava --dataset SLAKE --adapter <arm_dir> --out <file.json> [--n_train 512]
"""
import os, sys, json, argparse, random, re, collections, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pilot'))
import torch
import common as C
from common import vqa_score, vqa_reward, load_json, seed_all, AFS
from backend import get_backend
from eval_metrics.glossary import normalize_word

ap = argparse.ArgumentParser()
ap.add_argument('--backend', default='llava')
ap.add_argument('--dataset', default='SLAKE')
ap.add_argument('--adapter', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--n_test', type=int, default=0)
ap.add_argument('--n_train', type=int, default=512)
ap.add_argument('--G', type=int, default=8)
ap.add_argument('--temp', type=float, default=1.0)
ap.add_argument('--k_cand', type=int, default=6)
ap.add_argument('--bs', type=int, default=24)
a = ap.parse_args()
seed_all(0)

be = get_backend(a.backend)
model = be.model
from peft import PeftModel
model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
sw = os.path.join(a.adapter, 'steer_W.safetensors')
if os.path.exists(sw):
    from safetensors.torch import load_file
    from align import LlavaAligner
    st = load_file(sw)
    al = LlavaAligner(model, layer=int(st['layer']), steer=True, with_expert=False)
    al.W.data.copy_(st['W'].cuda())
    al.install_callback()
    print('loaded steering W at layer', int(st['layer']), flush=True)
model.eval()

d = f'{AFS}/data_proc/{a.dataset}'
img = f'{d}/images'
train = load_json(f'{d}/train.json')
test = load_json(f'{d}/test.json')
if a.n_test:
    test = test[:a.n_test]
yn_rule = a.dataset in ('SLAKE', 'vqa-rad', 'path-vqa')


def nrm(s):
    return re.sub(r'\s+', ' ', normalize_word(s.lower())).strip(' .')


# answer vocabulary per normalized question and globally (surface form = most common spelling)
byq = collections.defaultdict(collections.Counter)
glob_c = collections.Counter()
surf = {}
for x in train:
    k = nrm(x['answer'])
    byq[nrm(x['question'])][k] += 1
    glob_c[k] += 1
    surf.setdefault(k, x['answer'])


def candidates(it):
    g = it['answer']
    gk = nrm(g)
    if gk in ('yes', 'no'):
        return [surf.get('yes', 'Yes'), surf.get('no', 'No')]
    c = [g]
    for k, _ in byq.get(nrm(it['question']), collections.Counter()).most_common(a.k_cand):
        c.append(surf[k])
    for k, _ in glob_c.most_common(4 * a.k_cand):
        if len(c) >= 2 * a.k_cand:
            break
        if k not in ('yes', 'no'):
            c.append(surf[k])
    out, seen = [], set()
    for x in c:
        if nrm(x) not in seen:
            seen.add(nrm(x)); out.append(x)
    return out


@torch.no_grad()
def score_pairs(pairs, mode):
    """pairs: list of (item_dict, answer_str) -> list of summed logprobs (incl. EOS)."""
    res = []
    for s in range(0, len(pairs), a.bs):
        ch = pairs[s:s + a.bs]
        its = [be.make(it, img, mode) for it, _ in ch]
        cs = [be.answer_ids(ans) for _, ans in ch]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lps = be.logprobs(model, its, cs)
        res += [float(x.sum()) for x in lps]
    return res


t0 = time.time()
pairs, owner = [], []
for i, it in enumerate(test):
    for c in candidates(it):
        pairs.append((it, c)); owner.append(i)
print('test items', len(test), 'candidate pairs', len(pairs), flush=True)
S = {m: score_pairs(pairs, m) for m in ('image', 'blind', 'gray')}
print('scored', time.time() - t0, flush=True)
per = collections.defaultdict(list)
for k, (it, c) in enumerate(pairs):
    per[owner[k]].append({'cand': c, 'img': S['image'][k], 'blind': S['blind'][k], 'gray': S['gray'][k]})
testrec = []
for i, it in enumerate(test):
    closed = (nrm(it['answer']) in ('yes', 'no')) if yn_rule else it['answer_type'] == 'CLOSED'
    testrec.append({'id': it['id'], 'q': it['question'], 'gt': it['answer'], 'closed': closed, 'cands': per[i]})

# Part B: train saturation, on the original images and on mild "re-acquisitions" (label-preserving augmentation)
from PIL import Image
import torchvision.transforms as T
AUG = T.Compose([T.RandomResizedCrop(336, scale=(0.75, 1.0), ratio=(0.9, 1.1)), T.RandomRotation(8),
                 T.ColorJitter(brightness=0.2, contrast=0.2)])


def make_aug(it):
    item = be.make(it, img, 'image')
    pil = Image.open(os.path.join(img, it['image'])).convert('RGB')
    item.pix = C.process_images([AUG(pil)], be.ip, model.config)[0]
    return item


random.seed(1)
sub = random.sample(train, min(a.n_train, len(train)))
trainrec = []
for s in range(0, len(sub), 8):
    ch = sub[s:s + 8]
    its = [be.make(it, img, 'image') for it in ch]
    _, texts = be.generate(model, its, max_new_tokens=24, do_sample=True, temperature=a.temp, top_p=1.0,
                           num_return_sequences=a.G)
    _, gtexts = be.generate(model, its, max_new_tokens=24, do_sample=False)
    _, btexts = be.generate(model, [be.make(it, img, 'blind') for it in ch], max_new_tokens=24, do_sample=False)
    aits = [make_aug(it) for it in ch]
    _, atexts = be.generate(model, aits, max_new_tokens=24, do_sample=True, temperature=a.temp, top_p=1.0,
                            num_return_sequences=a.G)
    _, agtexts = be.generate(model, aits, max_new_tokens=24, do_sample=False)
    for j, it in enumerate(ch):
        smp = texts[j * a.G:(j + 1) * a.G]
        asmp = atexts[j * a.G:(j + 1) * a.G]
        rw = [vqa_reward(t, it['answer'], it['answer_type']) for t in smp]
        arw = [vqa_reward(t, it['answer'], it['answer_type']) for t in asmp]
        trainrec.append({'id': it['id'], 'gt': it['answer'], 'type': it['answer_type'], 'greedy': gtexts[j],
                         'blind': btexts[j], 'aug_greedy': agtexts[j], 'samples': smp, 'rewards': rw,
                         'aug_samples': asmp, 'aug_rewards': arw})
print('train sampled', time.time() - t0, flush=True)
informative = lambda k: sum(1 for r in trainrec if max(r[k]) - min(r[k]) > 1e-6) / len(trainrec)
meanr = lambda k: sum(sum(r[k]) / len(r[k]) for r in trainrec) / len(trainrec)
pc = sum(1 for r in trainrec if nrm(r['greedy']) == nrm(r['blind'])) / len(trainrec)
gacc = lambda k: sum(vqa_reward(r[k], r['gt'], r['type']) for r in trainrec) / len(trainrec)
summ = {'train_frac_informative_groups': informative('rewards'), 'train_mean_reward': meanr('rewards'),
        'aug_frac_informative_groups': informative('aug_rewards'), 'aug_mean_reward': meanr('aug_rewards'),
        'train_greedy_reward': gacc('greedy'), 'aug_greedy_reward': gacc('aug_greedy'), 'blind_greedy_reward': gacc('blind'),
        'train_greedy_eq_blind': pc, 'n_train': len(trainrec), 'G': a.G, 'temp': a.temp}
print(json.dumps(summ), flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({'args': vars(a), 'summary': summ, 'test': testrec, 'train': trainrec}, open(a.out, 'w'))
print('DONE', time.time() - t0, flush=True)
