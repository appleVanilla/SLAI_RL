"""RL on top of MedAlign (LoRA merged + frozen steering W) for medical VQA.

Batches mix a labeled pool (GT rewards) and an optional unlabeled pool whose targets are pseudo-labels computed from the
policy's own rollout group:
  maj : majority vote over the G image-conditioned answers (TTRL)
  sp  : surprisingly popular (Prelec 2004/2017): the answer whose endorsement frequency with the image exceeds the
        popularity predicted by a frozen image-blind reference, a* = argmax_a log f_I(a) - beta log p_U(a), restricted to
        answers with f_I(a) >= tau * max f_I.
Policy update: Dr.GRPO-style single on-policy step (group-standardised advantages, all-equal groups skipped, token-sum
normalised loss, no KL), as in src/pilot/grpo.py. Run from anywhere; imports src/pilot.

python rl_train.py --backend llava --dataset SLAKE --init <medalign_dir> --out <dir> [--train_file f.json]
       [--unlab_file u.json --label_mode sp --mix 0.5] [--aug_p 0.5]
"""
import os, sys, json, math, argparse, random, time, re, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pilot'))
import torch
from peft import LoraConfig, get_peft_model, PeftModel
import common as C
from common import vqa_reward, load_json, seed_all, AFS
from backend import get_backend, LORA_RE
from eval_vqa import evaluate, summarize
from eval_metrics.glossary import normalize_word

ap = argparse.ArgumentParser()
ap.add_argument('--backend', default='llava', choices=['llava', 'huatuo'])
ap.add_argument('--task', default='vqa', choices=['vqa', 'report'])
ap.add_argument('--gamma', type=float, default=1.0, help='report: weight of the clinical operating-point reward')
ap.add_argument('--lam', type=float, default=0.5, help='report: false-alarm penalty (Neyman-Pearson multiplier); initial value if --fa_target')
ap.add_argument('--rver', type=int, default=2, help='report reward version (1 = original, exploitable; 2 = hack-proof; 3 = NP Lagrangian; 4 = v3 + per-FP on normal studies)')
ap.add_argument('--mu', type=float, default=1.0, help='report v2: reward for a clean normal report on a normal study')
ap.add_argument('--hint', default='none', choices=['none', 'expert', 'gt'], help='report: hint-guided exploration (second reader or reference findings)')
ap.add_argument('--G_hint', type=int, default=4, help='hinted samples per group (out of G)')
ap.add_argument('--is_cap', type=float, default=1.0, help='truncation of the importance weight pi(y|x)/pi(y|x,hint)')
ap.add_argument('--is_mode', default='tok', choices=['tok', 'seq'], help='per-token (PPO-style) or whole-sequence importance ratio')
ap.add_argument('--sr_name', default='full', help='second-reader probe (minus_f0of2 / minus_f1of2 for cross-fitted runs)')
ap.add_argument('--hint_k', type=int, default=2)
ap.add_argument('--algo', default='grpo', choices=['grpo', 'sft'], help='sft: supervised baseline with the same prompts/eval')
ap.add_argument('--hint_input', default='none', choices=['none', 'expert', 'arb'], help='report: second-reader flags in every prompt (train and eval); arb = the NP arbiter''s decisions (--hint_file)')
ap.add_argument('--reward_target', default='ref', choices=['ref', 'arb'], help='report: ref = reference CheXbert labels; arb = the arbiter decisions of --hint_file on training studies (reward, and SFT targets as a template report)')
ap.add_argument('--hint_file', default='',help='--hint_input arb: json {study id: [[finding, reader-2 prob], ...]} (honest: out-of-fold arbiter on train)')
ap.add_argument('--sr_test', default='full', help='second-reader probe used for test prompts with --hint_input')
ap.add_argument('--hint_thr', type=float, default=0.5)
ap.add_argument('--rouge_w', type=float, default=1.0, help='report: weight of ROUGE-L in the reward (0 = clinical only)')
ap.add_argument('--kl_beta', type=float, default=0.0, help='per-token KL(pi||pi_init) penalty (k3 estimator); pi_init = adapter disabled')
ap.add_argument('--exp_w', type=float, default=0.0, help='report: weight of the expert decision reward sum_{mentioned f} (p_expert(f) - tau)')
ap.add_argument('--exp_tau', type=float, default=0.6)
ap.add_argument('--sr_reward', default='xfit', help='probe for the expert reward (minus_fXof2 for fold runs, xfit in-sample)')
ap.add_argument('--nu', type=float, default=0.1, help='report v3: fixed penalty per false finding on abnormal studies')
ap.add_argument('--credit', default='seq', choices=['seq', 'cf'], help="report: 'seq' = one group-standardised advantage per sample; 'cf' = counterfactual per-finding credit on the tokens of finding sentences")
ap.add_argument('--fa_ema', type=float, default=0.0, help='EMA factor of the false-alarm estimate used by the dual update (0 = per-step)')
ap.add_argument('--adv_norm', default='std', choices=['std', 'const', 'cgrpo'],
                help="'std' = per-group standardisation (GRPO; a lone deviating sample gets +-sqrt(G-1) whatever its reward "
                     "change, i.e. a sign vote); 'const' = leave-one-out baseline divided by the constant --adv_scale "
                     "(keeps reward magnitudes); 'cgrpo' = Constrained GRPO: each reward component (sensitivity, "
                     "normal-study alarm, false findings, ROUGE) standardised within the group, then weighted "
                     "(1, lam, nu, rouge_w), as arb_rl.py --mode cgrpo")
ap.add_argument('--adv_scale', type=float, default=0.2, help="reward units per advantage unit for --adv_norm const")
ap.add_argument('--fa_target', type=float, default=-1, help='report: if >=0, dual ascent on lam toward this normal-study false-alarm rate')
ap.add_argument('--lam_lr', type=float, default=0.5)
ap.add_argument('--lam_max', type=float, default=3.0)
ap.add_argument('--dataset', default='SLAKE')
ap.add_argument('--init', required=True, help='MedAlign adapter dir (LoRA merged; steer_W installed, frozen)')
ap.add_argument('--train_file', default=None, help='labeled pool (default train.json); empty string = none')
ap.add_argument('--unlab_file', default=None, help="unlabeled pool json, or 'test' (transductive)")
ap.add_argument('--label_mode', default='sp', choices=['maj', 'sp'])
ap.add_argument('--mix', type=float, default=0.5, help='fraction of each batch drawn from the unlabeled pool')
ap.add_argument('--beta', type=float, default=1.0)
ap.add_argument('--tau', type=float, default=0.25)
ap.add_argument('--smooth', type=float, default=0.5)
ap.add_argument('--anchor', action='store_true', help='VQA: a labelled group with no correct sample gets the reference answer as an extra (off-policy) member')
ap.add_argument('--aug_p', type=float, default=0.0, help='prob. a labeled item is shown as a re-acquired (augmented) image')
ap.add_argument('--steps', type=int, default=200)
ap.add_argument('--bq', type=int, default=16)
ap.add_argument('--G', type=int, default=8)
ap.add_argument('--temp', type=float, default=1.0)
ap.add_argument('--lr', type=float, default=1e-5)
ap.add_argument('--r', type=int, default=32)
ap.add_argument('--alpha', type=int, default=16)
ap.add_argument('--micro', type=int, default=8)
ap.add_argument('--max_new', type=int, default=24)
ap.add_argument('--eval_every', type=int, default=50)
ap.add_argument('--eval_limit', type=int, default=0)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--out', required=True)
a = ap.parse_args()
seed_all(a.seed)
if C.SMALL_GPU:
    a.micro = min(a.micro, 2)
os.makedirs(a.out, exist_ok=True)
assert a.algo == 'sft' or a.G >= 2, 'GRPO needs G >= 2'
assert a.hint == 'none' or 0 <= a.G_hint < a.G, 'need at least one on-policy sample per group (0 <= G_hint < G)'
assert a.credit == 'seq' or (a.task == 'report' and a.hint == 'none' and not a.anchor), 'cf credit: report task, on-policy groups only'

be = get_backend(a.backend, suffix=(a.task == 'vqa'))  # reports: no short-answer suffix (as eval_report.py)
if a.task == 'report':
    a.max_new = max(a.max_new, 160)
model = PeftModel.from_pretrained(be.model, a.init).merge_and_unload()
sw = os.path.join(a.init, 'steer_W.safetensors')
if os.path.exists(sw):
    from safetensors.torch import load_file
    from align import LlavaAligner
    st = load_file(sw)
    aligner = LlavaAligner(model, layer=int(st['layer']), steer=True, with_expert=False)
    aligner.W.data.copy_(st['W'].cuda())
    aligner.W.requires_grad_(False)
    aligner.install_callback()
    print('MedAlign steering W installed (frozen) at layer', int(st['layer']), flush=True)
model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=0.0, bias='none',
                                         task_type='CAUSAL_LM', target_modules=LORA_RE))
be.model = model
for n, p in model.named_parameters():
    if 'lora_' in n:
        p.data = p.data.float(); p.requires_grad_(True)
params = [p for p in model.parameters() if p.requires_grad]
if C.SMALL_GPU:
    from backend import enable_ckpt
    enable_ckpt(model)
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))

d = f'{AFS}/data_proc/{a.dataset}'
img = f'{d}/images'
lab = [] if a.train_file == '' else load_json(a.train_file or f'{d}/train.json')
test_all = load_json(f'{d}/test.json')
unl = []
if a.unlab_file:
    unl = test_all if a.unlab_file == 'test' else load_json(a.unlab_file)
    unl = [{k: v for k, v in it.items() if k in ('id', 'image', 'question', 'answer_type')} for it in unl]  # drop labels
test = test_all
if a.eval_limit:  # intermediate monitoring only; the final evaluation always uses the full test set
    test = random.Random(0).sample(test_all, a.eval_limit)
BOS, EOS = be.tok.bos_token_id, be.tok.eos_token_id
if a.task == 'report':
    from report_reward import ReportReward, rouge_l, op_metrics
    RR = ReportReward(gamma=a.gamma, lam=a.lam, version=a.rver, mu=a.mu, nu=a.nu, rouge_w=a.rouge_w, exp_w=a.exp_w, exp_tau=a.exp_tau)
    if a.exp_w > 0:  # expert decision reward: cross-fitted probe (did not see the rollout images' labels)
        from second_reader import SecondReader
        _srr = SecondReader(a.sr_reward)
        _pexp = lambda it: dict(zip(_srr.labels, _srr.probs([it['image']])[0].tolist()))
        print('expert reward: probe', a.sr_reward, 'w', a.exp_w, 'tau', a.exp_tau, flush=True)
    FA_EMA = None  # smoothed on-policy false-alarm rate on normal studies (dual-ascent signal)
    _all = {it['id']: it for it in lab + test_all}
    _ids = list(_all)
    REF = dict(zip(_ids, RR.cx.label([_all[i]['answer'] for i in _ids])))  # same labeler for references and samples
    print('report reward: CheXbert reference labels for', len(REF), 'studies', flush=True)
    if a.hint == 'expert':
        from second_reader import SecondReader
        SR = SecondReader(a.sr_name)
        print('second reader', a.sr_name, flush=True)
    if a.hint_input == 'expert':  # CAD-assisted reading: the second reader's flags are part of every prompt
        from second_reader import SecondReader
        assert a.backend == 'llava', 'hint_input relies on uncached prompt construction (llava backend)'
        _srt, _srv = SecondReader(a.sr_name), SecondReader(a.sr_test)

        def _cad(sr, it):
            p = sr.probs([it['image']])[0]
            fl = [(sr.labels[j], float(p[j])) for j in torch.argsort(p, descending=True).tolist()
                  if sr.labels[j] != 'No Finding' and p[j] > a.hint_thr][:a.hint_k]
            s_ = ', '.join(f'{n.lower()} ({q:.2f})' for n, q in fl) if fl else 'no finding'
            return dict(it, question=it['question'] + f' Second reader (expert image classifier) flags: {s_}.')
        lab = [_cad(_srt, it) for it in lab]  # training fold: probe fitted without this fold's labels (cross-fitted)
        _tm = {it['id']: _cad(_srv, it) for it in test_all}  # test: probe fitted on the training split only
        test_all = [_tm[it['id']] for it in test_all]
        test = [_tm[it['id']] for it in test]
        print('hint_input: second reader', a.sr_name, '(train) /', a.sr_test, '(test); e.g.', test[0]['question'], flush=True)
    if a.hint_input == 'arb':  # the arbiter's NP decisions (on reader-2 evidence) as the flags; same prompt format
        assert a.backend == 'llava', 'hint_input relies on uncached prompt construction (llava backend)'
        _H = json.load(open(a.hint_file))

        def _arbh(it):
            fl = _H.get(it['id'], [])
            s_ = ', '.join(f'{n.lower()} ({q:.2f})' for n, q in fl) if fl else 'no finding'
            return dict(it, question=it['question'] + f' Second reader (expert image classifier) flags: {s_}.')
        miss = sum(it['id'] not in _H for it in lab) + sum(it['id'] not in _H for it in test_all)
        assert miss == 0, f'{miss} studies without arbiter decisions in {a.hint_file}'
        lab = [_arbh(it) for it in lab]
        test_all = [_arbh(it) for it in test_all]
        test = [_arbh(it) for it in test]
        print('hint_input: arbiter decisions', a.hint_file, '; e.g.', test[0]['question'], flush=True)


CF_SD_FLOOR = 0.1  # reward units: one finding of sensitivity on a 2-finding study is 0.5, one false finding nu = 0.1
F13 = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
       "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices"]
if a.task == 'report' and a.reward_target == 'arb':
    # G4: the training target is the arbiter's out-of-fold NP decision set (Bayes-NP decision on reader-2 evidence)
    # instead of the reference labels: same NP reward, lower-variance target. Test evaluation still uses references.
    assert a.hint_input == 'arb', '--reward_target arb needs --hint_input arb --hint_file'
    _bad = {n for v in _H.values() for n, _ in v} - set(F13)
    assert not _bad, f'arbiter decisions outside the 13 findings: {_bad}'
    for it in lab:
        _fl = {n for n, _ in _H[it['id']]}
        REF[it['id']] = _fl if _fl else {'No Finding'}
    if a.algo == 'sft':  # imitation control: SFT on the decisions written as a template report (probe -> template)
        from baselines_nl import tmpl_text
        _T0 = 'The heart is normal in size. The mediastinum is unremarkable. The lungs are clear.'
        lab = [dict(it, answer=tmpl_text(_T0, [float(f in REF[it['id']]) for f in F13])) for it in lab]
        print('reward_target arb, SFT target e.g.', repr(lab[0]['answer']), flush=True)
    _na = sum(REF[it['id']] != {'No Finding'} for it in lab)
    print(f'reward_target arb: {_na}/{len(lab)} training studies with >= 1 decided finding', flush=True)


def finding_spans(ids):
    """sentence token spans of a generated report and the findings each sentence talks about (positively or negated),
    via the anatomical keyword map of cad_rule.KEY. returns [(start, end, [finding indices])]."""
    from cad_rule import KEY
    toks = be.tok.convert_ids_to_tokens([int(x) for x in ids])
    out, st = [], 0
    for k, tk in enumerate(toks):
        if '.' in tk or k == len(toks) - 1:
            txt = be.tok.decode([int(x) for x in ids[st:k + 1]]).lower()
            fs = [j for j, f in enumerate(F13) if re.search(KEY[f], txt)]
            if fs:
                out.append((st, k + 1, fs))
            st = k + 1
    return out


def cf_advantages(sc, ref, ex, seqs_i):
    """counterfactual per-finding credit (difference rewards / Clarke pivot). For sample j and finding f,
    D_jf = R(m_j + f) - R(m_j - f) is f's marginal contribution to the label-set (clinical + expert) reward and pi_f
    the group's mention rate; tokens of sentences about f get (a_jf - pi_f) * D_jf (= the decision part of r_j - b_jf
    with the pi-weighted counterfactual baseline) plus the centred ROUGE term; all other tokens get the usual group
    advantage. Scale: group reward std floored at CF_SD_FLOOR, so tied-reward groups with informative counterfactual
    differences are kept without exploding. Must be called with the lambda used to score the rollouts."""
    r = torch.tensor([x['r'] for x in sc])
    rg = torch.tensor([a.rouge_w * x['rouge'] for x in sc])
    if a.adv_norm == 'std':
        sd, loo = max(r.std().item(), CF_SD_FLOOR), 1.0
    else:  # constant scale, leave-one-out baseline: no per-group rescaling
        sd, loo = a.adv_scale, len(r) / max(len(r) - 1, 1)
    base = (r - r.mean()) * loo / sd
    rbase = (rg - rg.mean()) * loo / sd
    A = torch.tensor([[float(f in x['labs']) for f in F13] for x in sc])  # [G,13] mention indicators
    pi = A.mean(0)
    advs, n_cf = [], 0
    for j, x in enumerate(sc):
        v = torch.full((len(seqs_i[j]),), base[j].item())
        for (s0, s1, fs) in finding_spans(seqs_i[j]):
            c = 0.0
            for fi in fs:
                f = F13[fi]
                d = RR.decision_reward(x['labs'] | {f}, ref, ex)[0] - RR.decision_reward(x['labs'] - {f}, ref, ex)[0]
                c += (A[j, fi].item() - pi[fi].item()) * d
            v[s0:s1] = c / sd + rbase[j].item()
            n_cf += s1 - s0
        advs.append(v)
    return advs, n_cf


def hint_item(it):
    """hinted prompt for hint-guided exploration, or None when there is nothing to hint."""
    if a.hint == 'expert':
        fl = SR.hint(it['image'], k=a.hint_k, thr=a.hint_thr)
    elif a.hint == 'gt':
        fl = sorted(REF[it['id']] - {'No Finding'})[:a.hint_k]
    else:
        return None
    if not fl:
        return None
    return be.make(dict(it, question=it['question'] + ' Hint: assess for ' + ', '.join(x.lower() for x in fl) + '.'), img, 'image')


def strip_bos(s):  # a generation-prefix BOS must not be trained or counted as an answer token
    return s[1:] if (BOS is not None and BOS != EOS and len(s) > 0 and int(s[0]) == BOS) else s
mix = a.mix if (unl and lab) else (1.0 if unl else 0.0)
print(f'labeled {len(lab)} unlabeled {len(unl)} mix {mix} mode {a.label_mode}', flush=True)


def nrm(s):
    return re.sub(r'\s+', ' ', normalize_word(s.lower())).strip(' .')


# ------------------------------------------------------------------ re-acquisition augmentation (label-preserving)
from PIL import Image
import torchvision.transforms as T
AUG = T.Compose([T.RandomResizedCrop(336, scale=(0.75, 1.0), ratio=(0.9, 1.1)), T.RandomRotation(8),
                 T.ColorJitter(brightness=0.2, contrast=0.2)])


def make(it, aug=False):
    item = be.make(it, img, 'image')
    if aug:
        from backend import Item
        pil = Image.open(os.path.join(img, it['image'])).convert('RGB')
        item = Item(item.ids, C.process_images([AUG(pil)], be.ip, unwrap_cfg())[0])
    return item


def unwrap_cfg():
    m = model.get_base_model() if hasattr(model, 'get_base_model') else model
    return m.config


# ------------------------------------------------------------------ pseudo-labels
@torch.no_grad()
def pseudo_label(it, texts):
    """returns (label_surface, info) from G informed answers."""
    cnt = collections.Counter(nrm(t) for t in texts if nrm(t))
    if not cnt:
        return None, {}
    raw = collections.Counter(t.strip() for t in texts if nrm(t))
    surf = {}
    for t, _ in sorted(raw.items(), key=lambda kv: (-kv[1], kv[0])):  # canonical spelling: most frequent, then lexicographic
        surf.setdefault(nrm(t), t)
    A = list(cnt)
    if a.label_mode == 'maj' or len(A) == 1:
        return surf[cnt.most_common(1)[0][0]], {'n_distinct': len(A)}
    G = sum(cnt.values())
    fI = {k: (cnt[k] + a.smooth) / (G + a.smooth * len(A)) for k in A}
    bitem = be.make(it, img, 'blind')
    with model.disable_adapter(), torch.autocast('cuda', dtype=torch.bfloat16):  # frozen blind reference = MedAlign
        lps = be.logprobs(model, [bitem] * len(A), [be.answer_ids(surf[k]) for k in A])
    lb = torch.tensor([float(x.sum()) for x in lps])
    pU = torch.log_softmax(lb, 0)
    mx = max(cnt.values())
    best, bs = None, -1e9
    for j, k in enumerate(A):
        if cnt[k] < a.tau * mx:
            continue
        s = math.log(fI[k]) - a.beta * float(pU[j])
        if s > bs:
            best, bs = k, s
    maj = cnt.most_common(1)[0][0]
    return surf[best], {'n_distinct': len(A), 'flip': int(best != maj)}


def answer_type_of(it, label):
    if 'answer' in it:
        return it['answer_type']
    return 'CLOSED' if nrm(label) in ('yes', 'no') else 'OPEN'


# ------------------------------------------------------------------ eval
def run_eval_report(tag, final=False):
    items = test_all if final else test
    texts = []
    for s0 in range(0, len(items), 8 if C.SMALL_GPU else 16):
        ch = items[s0:s0 + (8 if C.SMALL_GPU else 16)]
        _, tx = be.generate(model, [be.make(it, img, 'image') for it in ch], max_new_tokens=a.max_new, do_sample=False)
        texts += tx
    labs = RR.cx.label(texts)
    tp = fp = fn = 0
    for it, m in zip(items, labs):
        P = REF[it['id']]; tp += len(m & P); fp += len(m - P); fn += len(P - m)
    res = {'rougeL': 100 * sum(rouge_l(t, it['answer']) for t, it in zip(texts, items)) / len(items),
           'chexbert_microF1_14': 100 * 2 * tp / max(1, 2 * tp + fp + fn),
           'distinct': len(set(texts)), 'mean_words': sum(len(t.split()) for t in texts) / len(texts)}
    res.update(op_metrics(labs, [REF[it['id']] for it in items]))
    with open(f'{a.out}/{"final_greedy" if final else "eval_" + tag}.image.preds.jsonl', 'w') as f:
        for it, t in zip(items, texts):
            f.write(json.dumps({'question_id': it['id'], 'text': t}) + '\n')
    return {'image': res}


def run_eval(tag, final=False):
    if a.task == 'report':
        model.eval(); r_ = run_eval_report(tag, final); model.train(); return r_
    model.eval()
    res = {}
    items = test_all if final else test
    for mode in (['image', 'blind'] if not final else ['image', 'blind', 'gray']):
        preds = evaluate(be, model, items, img, mode=mode, bs=8 if C.SMALL_GPU else 32)
        met, per = summarize(items, preds)
        res[mode] = met
        if final or mode == 'image':
            with open(f'{a.out}/{"final_greedy" if final else "eval_" + tag}.{mode}.preds.jsonl', 'w') as f:
                for p in preds:
                    f.write(json.dumps(p) + '\n')
    model.train()
    return res


# ------------------------------------------------------------------ training loop
# Checkpoints are versioned directories ckpt_<step>/ (adapter + optimizer + RNG + data queues); a pointer file
# CKPT.json is replaced atomically only after the directory is complete, so a preemption mid-write is harmless.
import pickle, shutil
t0 = time.time()
PTR = f'{a.out}/CKPT.json'


def write_json_atomic(obj, path):
    tmp = f'{path}.tmp{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def save_ckpt(step):
    d = f'{a.out}/ckpt_{step}'
    shutil.rmtree(d, ignore_errors=True)
    model.save_pretrained(d)
    torch.save(opt.state_dict(), f'{d}/opt.pt')
    with open(f'{d}/rng.pkl', 'wb') as f:
        pickle.dump({'py': rng.getstate(), 'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all(),
                     'ol': ol, 'ou': ou, 'log': log, 'lam': RR.lam if a.task == 'report' else None,
                     'fa_ema_state': FA_EMA if a.task == 'report' else None}, f)
    write_json_atomic({'step': step, 'dir': d}, PTR)
    for x in os.listdir(a.out):
        if x.startswith('ckpt_') and f'{a.out}/{x}' != d:
            shutil.rmtree(f'{a.out}/{x}', ignore_errors=True)


start, log, ol, ou = 1, [], [], []
rng = random.Random(a.seed)
if os.path.exists(PTR):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    ck = json.load(open(PTR))
    set_peft_model_state_dict(model, load_file(f"{ck['dir']}/adapter_model.safetensors"))
    for n, p in model.named_parameters():
        if 'lora_' in n:
            p.data = p.data.float()
    opt.load_state_dict(torch.load(f"{ck['dir']}/opt.pt"))
    st_ = pickle.load(open(f"{ck['dir']}/rng.pkl", 'rb'))
    rng.setstate(st_['py']); torch.set_rng_state(st_['torch']); torch.cuda.set_rng_state_all(st_['cuda'])
    ol, ou, log = st_['ol'], st_['ou'], st_['log']
    if a.task == 'report' and st_.get('lam') is not None:
        RR.lam = st_['lam']
    if a.task == 'report':
        FA_EMA = st_.get('fa_ema_state')
    start = ck['step'] + 1
    print(f'RESUMED from step {start - 1}', flush=True)
else:
    log = [{'step': 0, 'eval': run_eval('step0')}]
    print(json.dumps(log[-1]), flush=True)
model.train()
for step in range(start, a.steps + 1):
    if os.path.exists(f'{a.out}/CANCEL'):  # operator cancel: exit cleanly so the queue does not retry
        for x in os.listdir(a.out):  # resume state is not needed for a cancelled run (shared AFS quota)
            if x.startswith('ckpt_'):
                shutil.rmtree(f'{a.out}/{x}', ignore_errors=True)
        print('CANCELLED at step', step, flush=True); sys.exit(0)
    nu = int(round(mix * a.bq))
    nl = a.bq - nu
    batch = []
    for _ in range(nl):
        if not ol:
            ol = list(range(len(lab))); rng.shuffle(ol)
        batch.append(('L', lab[ol.pop()]))
    for _ in range(nu):
        if not ou:
            ou = list(range(len(unl))); rng.shuffle(ou)
        batch.append(('U', unl[ou.pop()]))
    its = [make(it, aug=(src == 'L' and rng.random() < a.aug_p)) for src, it in batch]
    if a.algo == 'sft':  # supervised baseline on identical prompts: token-mean NLL of the reference report
        model.train()
        roll = [(i, be.answer_ids(it['answer']), 1.0, None) for i, (src, it) in enumerate(batch)]
        stats = collections.Counter(); R = torch.zeros(a.bq, a.G); seqs = [r_[1] for r_ in roll]; n_bos = 0
    else:
        model.eval()
        HG = a.G_hint if (a.task == 'report' and a.hint != 'none') else 0
        seqs, texts = be.generate(model, its, max_new_tokens=a.max_new, do_sample=True, temperature=1.0, top_p=1.0,
                                  top_k=0, num_return_sequences=a.G - HG)  # exact on-policy sampling (no top-k/temperature)
        hp = [None] * len(seqs)  # hinted prompt per sample (None = on-policy)
        if HG:
            hits = [hint_item(it) if src == 'L' else None for src, it in batch]
            s2, t2 = be.generate(model, [h if h is not None else its[i] for i, h in enumerate(hits)], max_new_tokens=a.max_new,
                                 do_sample=True, temperature=1.0, top_p=1.0, top_k=0, num_return_sequences=HG)
            G0 = a.G - HG
            seqs = [x for i in range(a.bq) for x in seqs[i * G0:(i + 1) * G0] + s2[i * HG:(i + 1) * HG]]
            texts = [x for i in range(a.bq) for x in texts[i * G0:(i + 1) * G0] + t2[i * HG:(i + 1) * HG]]
            hp = [x for i in range(a.bq) for x in [None] * G0 + [hits[i]] * HG]
        n_bos = sum(1 for s_ in seqs if len(s_) and BOS is not None and int(s_[0]) == BOS)
        seqs = [strip_bos(s_) for s_ in seqs]
        stats = collections.Counter()
        anchors = {}
        CF = {}
        SC = {}  # per-group reward components (Constrained GRPO)
        R = torch.zeros(a.bq, a.G)
        for i, (src, it) in enumerate(batch):
            tx = texts[i * a.G:(i + 1) * a.G]
            if a.task == 'report':
                sc = RR(tx, [it['answer']] * len(tx), [REF[it['id']]] * len(tx), exp_p=[_pexp(it)] * len(tx) if a.exp_w > 0 else None)
                stats['rexp'] += sum(x['rexp'] for x in sc) / len(sc)
                R[i] = torch.tensor([x['r'] for x in sc])
                SC[i] = sc
                if a.credit == 'cf':  # scored now, with the lambda that produced R[i] (the dual update comes later)
                    CF[i] = cf_advantages(sc, REF[it['id']], _pexp(it) if a.exp_w > 0 else None,
                                          [seqs[i * a.G + j] for j in range(a.G)])
                hinted = bool(HG) and hp[i * a.G + a.G - 1] is not None
                su = sc[:a.G - HG] if hinted else sc  # on-policy (unhinted) samples: hinted ones follow them in each group
                if hinted:
                    stats['n_hinted'] += 1
                    stats['sens_h'] += sum(x['sens'] for x in sc[a.G - HG:]) / HG; stats['sens_u'] += sum(x['sens'] for x in su) / len(su)
                # sens / alarm / the false-alarm rate driving the dual update are estimated from on-policy samples only:
                # a wrong hint on a normal study must not inflate the policy's own false-alarm estimate
                stats['sens'] += sum(x['sens'] for x in su) / len(su); stats['alarm'] += sum(x['alarm'] for x in su) / len(su)
                if REF[it['id']] == {'No Finding'}:
                    stats['n_norm'] += 1; stats['fa_norm'] += sum(x['alarm'] for x in su) / len(su)
                if REF[it['id']] - {'No Finding'}:
                    stats['n_abn'] += 1
                    if max(x['sens'] for x in sc) == 0:  # no sample names any reference finding
                        stats['miss_abn'] += 1
                        if a.anchor and src == 'L':  # honest miss: add the reference report as an off-policy member
                            rref = RR([it['answer']], [it['answer']], [REF[it['id']]])[0]['r']
                            anchors[i] = (be.answer_ids(it['answer']), rref)
                continue
            if src == 'L':
                label, at = it['answer'], it['answer_type']
            else:
                label, info = pseudo_label(it, tx)
                stats['u_flip'] += info.get('flip', 0)
                stats['u_multi'] += int(info.get('n_distinct', 1) > 1)
                if label is None:
                    continue
                at = answer_type_of(it, label)
            R[i] = torch.tensor([vqa_reward(t, label, at) for t in tx])
        lam_score = RR.lam if a.task == 'report' else 0.0  # the multiplier that scored this step's rollouts
        if a.task == 'report' and a.fa_target >= 0 and stats['n_norm'] > 0:  # Neyman-Pearson dual ascent
            fa_ = stats['fa_norm'] / stats['n_norm']
            FA_EMA = fa_ if FA_EMA is None else a.fa_ema * FA_EMA + (1 - a.fa_ema) * fa_
            RR.lam = min(a.lam_max, max(0.0, RR.lam + a.lam_lr * (FA_EMA - a.fa_target)))
        model.train()
        roll = []
        for i in range(a.bq):
            rs = R[i]
            sq_i = [seqs[i * a.G + j] for j in range(a.G)]
            hp_i = [hp[i * a.G + j] for j in range(a.G)]
            if i in anchors:  # report: reference appended to a group where every sample missed the finding(s)
                rs = torch.cat([rs, torch.tensor([anchors[i][1]])])
                sq_i.append(anchors[i][0]); hp_i.append(None)
                stats['anch_L'] += 1
            if a.task == 'vqa' and batch[i][0] == 'L' and rs.max() < 1.0:  # no sample fully correct
                stats['allw_L'] += 1
                if a.anchor:  # honest error: add the reference as an off-policy group member
                    it_ = batch[i][1]
                    rs = torch.cat([rs, torch.tensor([vqa_reward(it_['answer'], it_['answer'], it_['answer_type'])])])
                    sq_i.append(be.answer_ids(it_['answer'])); hp_i.append(None)
                    stats['anch_L'] += 1
            if i in CF:  # counterfactual per-finding credit: per-token advantages
                advs, n_cf = CF[i]
                if rs.std() < 1e-6 and all(float(v.abs().sum()) == 0 for v in advs):
                    continue
                stats['cf_tok'] += n_cf; stats['cf_all'] += sum(len(v) for v in advs)
                roll += [(i, s_, advs[j], hp_i[j]) for j, s_ in enumerate(sq_i)]
                stats['inf_' + batch[i][0]] += 1
                continue
            if rs.std() < 1e-6 and a.adv_norm != 'cgrpo':
                continue
            if a.adv_norm == 'std':
                adv = (rs - rs.mean()) / (rs.std() + 1e-4)
            elif a.adv_norm == 'cgrpo':  # per-component standardisation (Constrained GRPO), components as clinical4
                assert a.task == 'report' and i not in anchors and a.exp_w == 0 and not HG, 'cgrpo: report, no anchors/hints/expert term'
                ref_ = REF[batch[i][1]['id']]; PF = ref_ - {'No Finding'}; is_norm = ref_ == {'No Finding'}
                comp = torch.tensor([[x['sens'], float(is_norm) * x['alarm'], float(len((x['labs'] - {'No Finding'}) - PF)),
                                      x['rouge']] for x in SC[i]])
                zc = (comp - comp.mean(0)) / (comp.std(0) + 1e-4)
                if float(comp.std(0).max()) < 1e-6:  # every component tied: no signal
                    continue
                adv = zc[:, 0] - lam_score * zc[:, 1] - a.nu * zc[:, 2] + a.rouge_w * zc[:, 3]
            else:  # leave-one-out baseline at a constant scale (RLOO)
                adv = (rs - rs.mean()) * len(rs) / (len(rs) - 1) / a.adv_scale
            roll += [(i, s_, adv[j].item(), hp_i[j]) for j, s_ in enumerate(sq_i)]
            stats['inf_' + batch[i][0]] += 1
    n_tok = sum(len(r_[1]) for r_ in roll)
    _adv = lambda v, lp: v.to(lp.device, torch.float32) if torch.is_tensor(v) else v  # per-token (cf) or scalar advantage
    if roll:
        for s in range(0, len(roll), a.micro):
            mb = roll[s:s + a.micro]
            wts = [1.0] * len(mb)
            hidx = [k for k, r_ in enumerate(mb) if r_[3] is not None]
            if a.kl_beta > 0:  # reference log-probs (init policy = RL adapter disabled), computed before the policy forward
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16), model.disable_adapter():
                    lpr = be.logprobs(model, [its[r_[0]] for r_ in mb], [r_[1] for r_ in mb])
            if hidx:  # denominator pi(y|x, hint) first: the original-prompt forward must be the last one before
                # backward, so that gradient-checkpoint recomputation sees the steering hooks' original batch state
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    lph = be.logprobs(model, [mb[k][3] for k in hidx], [mb[k][1] for k in hidx])
            with torch.autocast('cuda', dtype=torch.bfloat16):
                lps = be.logprobs(model, [its[r_[0]] for r_ in mb], [r_[1] for r_ in mb])
            if hidx:  # truncated importance weight pi(y|x) / pi(y|x, hint) for hint-guided samples
                for k, lh in zip(hidx, lph):
                    lr_ = lps[k].detach().float() - lh.float()  # per-token log pi(y_t|x,y<t) - log pi(y_t|x,hint,y<t)
                    wts[k] = torch.exp(lr_ if a.is_mode == 'tok' else lr_.sum()).clamp(max=a.is_cap)
                    stats['w_sum'] += float(wts[k].mean()); stats['w_n'] += 1; stats['lr_seq'] += float(lr_.sum())
            loss = -sum((_adv(r_[2], lp) * w_ * lp).sum() for w_, r_, lp in zip(wts, mb, lps)) / max(1, n_tok)
            if a.kl_beta > 0:  # k3 estimator of KL(pi || pi_init) per token: exp(d) - d - 1, d = log pi_init - log pi
                kl_ = [torch.exp(lr_.float() - lp.float()) - (lr_.float() - lp.float()) - 1 for lr_, lp in zip(lpr, lps)]
                loss = loss + a.kl_beta * sum(k_.sum() for k_ in kl_) / max(1, n_tok)
                stats['kl_sum'] += float(sum(k_.sum() for k_ in kl_).detach()); stats['kl_n'] += sum(len(k_) for k_ in kl_)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
    rec = {'step': step, 'reward_L': R[:nl].mean().item() if nl else None, 'reward_U': R[nl:].mean().item() if nu else None,
           'inf_L': stats['inf_L'] / max(1, nl), 'inf_U': stats['inf_U'] / max(1, nu), 'u_flip': stats['u_flip'],
           'u_multi': stats['u_multi'], 'len': sum(len(s) for s in seqs) / len(seqs), 'n_bos_stripped': n_bos,
           'sens': stats['sens'] / a.bq, 'alarm': stats['alarm'] / a.bq,
           'fa_norm': stats['fa_norm'] / max(1, stats['n_norm']), 'miss_abn': stats['miss_abn'] / max(1, stats['n_abn']),
           'hinted': stats['n_hinted'], 'sens_h': stats['sens_h'] / max(1, stats['n_hinted']), 'sens_u': stats['sens_u'] / max(1, stats['n_hinted']), 'w_mean': stats['w_sum'] / max(1, stats['w_n']), 'lr_seq': stats['lr_seq'] / max(1, stats['w_n']), 'kl': stats['kl_sum'] / max(1, stats['kl_n']), 'rexp': stats['rexp'] / a.bq, 'cf_frac': stats['cf_tok'] / max(1, stats['cf_all']), 'lam': RR.lam if a.task == 'report' else None,
           'allw_L': stats['allw_L'] / max(1, nl), 'anch_L': stats['anch_L'] / max(1, nl), 'secs': time.time() - t0}
    if step % a.eval_every == 0 and step < a.steps:
        rec['eval'] = run_eval(f'step{step}')
    log.append(rec)
    print(json.dumps(rec), flush=True)
    write_json_atomic({'args': vars(a), 'log': log}, f'{a.out}/log.json')
    if step % 25 == 0 or step == a.steps:
        save_ckpt(step)
model.save_pretrained(a.out)  # RL LoRA only; evaluate with eval_vqa --adapter <init>,<out> (steer_W comes from <init>)
fin = run_eval('final', final=True)
log.append({'step': a.steps, 'final': fin})
json.dump({'args': vars(a), 'log': log}, open(f'{a.out}/log.json', 'w'))
json.dump(fin, open(f'{a.out}/final_greedy.metrics.json', 'w'), indent=1)
print('FINAL', json.dumps(fin), flush=True)
open(f'{a.out}/DONE', 'w').close()
