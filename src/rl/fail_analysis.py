"""Failure analysis of the strongest existing method (MedAlign) on the anchor suite, from saved raw predictions.

Inputs: a local mirror of the archived runs/ and data_proc/ json files (analysis/rl_failure/raw).
Outputs: analysis/rl_failure/fail_summary.json and fail_examples.json (+ printed tables).

Definitions (per test item, greedy decoding):
  image / blind / gray answers = predictions with the real image, with no image, with a uniform gray image.
  prior-consistent     : normalized image answer == normalized blind answer (the answer does not need the image).
  prior-driven error   : wrong AND prior-consistent (the model gives the answer it would give without looking).
  systematic error     : wrong in every available MedAlign seed.
Closed questions for SLAKE / VQA-RAD / PathVQA follow the paper rule (GT in {yes,no}); IU-Xray VQA / OmniMedVQA use
answer_type CLOSED with option containment (common.vqa_score).
"""
import json, os, re, sys, glob, collections, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_metrics.evaluate_metrics import calculate_f1score, calculate_exactmatch  # noqa: E402
from eval_metrics.glossary import normalize_word  # noqa: E402

RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', '..', 'analysis', 'rl_failure', 'raw')
OUT = os.path.join(RAW, '..')


def vqa_score(pred, gt, closed):
    g = normalize_word(gt.lower()); p = normalize_word(pred.lower())
    if not closed:
        f1, prec, rec = calculate_f1score(p, g)
        return rec, f1, calculate_exactmatch(p, g)
    if g in ('yes', 'no'):
        hit = int(('yes' in p or 'no' in p) and g in p)
    else:
        hit = int(len(g) > 0 and g in p)
    return hit, hit, hit


def norm(s):
    return re.sub(r'\s+', ' ', normalize_word(s.lower())).strip(' .')


ROOTS = {('SLAKE', 'llava'): 'runs/dec/llava_SLAKE', ('vqa-rad', 'llava'): 'runs/p/llava_vqa-rad',
         ('path-vqa', 'llava'): 'runs/dec/llava_path-vqa', ('iuxray-vqa', 'llava'): 'runs/p/llava_iuxray-vqa',
         ('omnimedvqa', 'llava'): 'runs/p/llava_omnimedvqa', ('SLAKE', 'huatuo'): 'runs/p/huatuo_SLAKE',
         ('vqa-rad', 'huatuo'): 'runs/p/huatuo_vqa-rad', ('path-vqa', 'huatuo'): 'runs/p/huatuo_path-vqa',
         ('iuxray-vqa', 'huatuo'): 'runs/p/huatuo_iuxray-vqa', ('omnimedvqa', 'huatuo'): 'runs/p/huatuo_omnimedvqa'}


def load_preds(f):
    d = {}
    if not os.path.exists(f):
        return None
    for l in open(f, encoding='utf-8'):
        try:
            p = json.loads(l)
        except Exception:
            continue
        d[p['question_id']] = p['text']
    return d


def arms(root, rx):
    if not os.path.isdir(root):
        return []
    return sorted(a for a in os.listdir(root) if re.match(rx, a))


summary, examples = {}, {}
for (D, B), rel in ROOTS.items():
    root = os.path.join(RAW, rel)
    tf = os.path.join(RAW, 'data_proc', D, 'test.json')
    trf = os.path.join(RAW, 'data_proc', D, 'train.json')
    if not os.path.exists(tf):
        continue
    test = json.load(open(tf, encoding='utf-8'))
    gt = {x['id']: x for x in test}
    yn = D in ('SLAKE', 'vqa-rad', 'path-vqa')
    # question-prior: most frequent train answer for the same normalized question text
    qprior = {}
    if os.path.exists(trf):
        cnt = collections.defaultdict(collections.Counter)
        for x in json.load(open(trf, encoding='utf-8')):
            cnt[norm(x['question'])][norm(x['answer'])] += 1
        qprior = {q: c.most_common(1)[0] for q, c in cnt.items()}
    ma = arms(root, r'^medalign(_s\d+)?$')
    lo = arms(root, r'^lora(_s\d+)?$')
    er = arms(root, r'^medalign_era(_s\d+)?$')
    if not ma:
        continue
    seeds = {}
    for a in ma:
        im = load_preds(os.path.join(root, a, 'final_greedy.image.preds.jsonl'))
        if im and len(im) >= 0.98 * len(gt):
            seeds[a] = {k: load_preds(os.path.join(root, a, f'final_greedy.{k}.preds.jsonl')) for k in ('image', 'blind', 'gray')}
    if not seeds:
        continue
    ref = 'medalign_s1' if 'medalign_s1' in seeds else sorted(seeds)[0]
    P = seeds[ref]
    other = {}
    for a in lo[:1] + er[:1]:
        other[a] = load_preds(os.path.join(root, a, 'final_greedy.image.preds.jsonl'))
    dec = {}
    for m in ['vcd', 'm3id', 'dola', 'pai', 'opera', 'avisc', 'damro']:
        x = load_preds(os.path.join(root, ref, 'decode', f'dec.{m}.preds.jsonl'))
        if x and len(x) >= 0.98 * len(gt):
            dec[m] = x
    stats = collections.Counter()
    ex_list = []
    for qid, it in gt.items():
        if qid not in P['image']:
            continue
        closed = (it['answer'].strip().lower() in ('yes', 'no')) if yn else it['answer_type'] == 'CLOSED'
        typ = 'closed' if closed else 'open'
        a_img = P['image'][qid]
        a_bl = (P['blind'] or {}).get(qid, '')
        a_gr = (P['gray'] or {}).get(qid, '')
        s_img = vqa_score(a_img, it['answer'], closed)
        correct = (s_img[0] == 1) if closed else (s_img[2] >= 0.999 or s_img[0] >= 0.999)
        prior_cons = norm(a_img) == norm(a_bl)
        gray_cons = norm(a_img) == norm(a_gr)
        bl_correct = vqa_score(a_bl, it['answer'], closed)[0] >= (1 if closed else 0.999)
        qp = qprior.get(norm(it['question']))
        qprior_match = qp is not None and norm(a_img) == qp[0]
        # systematic across seeds
        allwrong = all(not (vqa_score(seeds[a]['image'].get(qid, ''), it['answer'], closed)[0] >= (1 if closed else 0.999))
                       for a in seeds)
        stats[f'{typ}_n'] += 1
        stats[f'{typ}_correct'] += correct
        stats[f'{typ}_prior_cons'] += prior_cons
        stats[f'{typ}_blind_correct'] += bl_correct
        if not correct:
            stats[f'{typ}_err'] += 1
            stats[f'{typ}_err_prior'] += prior_cons
            stats[f'{typ}_err_prior_gray'] += prior_cons and gray_cons
            stats[f'{typ}_err_qprior'] += qprior_match
            stats[f'{typ}_err_systematic'] += allwrong and len(seeds) > 1
            # does any decoder / LoRA / ERA fix it?
            fixed_by = [m for m, x in dec.items() if vqa_score(x.get(qid, ''), it['answer'], closed)[0] >= (1 if closed else 0.999)]
            fixed_o = [a for a, x in other.items() if x and vqa_score(x.get(qid, ''), it['answer'], closed)[0] >= (1 if closed else 0.999)]
            stats[f'{typ}_err_fixed_by_any_decoder'] += bool(fixed_by)
            ex_list.append(dict(id=qid, image=it['image'], question=it['question'], gt=it['answer'], type=typ,
                                medalign=a_img, blind=a_bl, gray=a_gr, prior_consistent=prior_cons,
                                question_prior=qp, systematic=allwrong, n_seeds=len(seeds),
                                fixed_by_decoders=fixed_by, fixed_by_other=fixed_o,
                                other={a: (x or {}).get(qid) for a, x in other.items()},
                                decoders={m: x.get(qid) for m, x in dec.items()}))
        else:
            stats[f'{typ}_correct_prior'] += prior_cons
    key = f'{D}|{B}'
    def r(a, b):
        return round(100 * stats[a] / stats[b], 1) if stats[b] else None
    summary[key] = dict(ref_seed=ref, n_seeds=len(seeds), decoders=sorted(dec), others=sorted(other),
                        counts=dict(stats),
                        closed_acc=r('closed_correct', 'closed_n'), open_em_or_recall1=r('open_correct', 'open_n'),
                        closed_blind_acc=r('closed_blind_correct', 'closed_n'),
                        closed_err_prior_pct=r('closed_err_prior', 'closed_err'),
                        open_err_prior_pct=r('open_err_prior', 'open_err'),
                        closed_err_systematic_pct=r('closed_err_systematic', 'closed_err'),
                        open_err_systematic_pct=r('open_err_systematic', 'open_err'),
                        closed_err_qprior_pct=r('closed_err_qprior', 'closed_err'),
                        open_err_qprior_pct=r('open_err_qprior', 'open_err'),
                        closed_correct_prior_pct=r('closed_correct_prior', 'closed_correct'),
                        closed_err_fixed_by_any_decoder_pct=r('closed_err_fixed_by_any_decoder', 'closed_err'),
                        open_err_fixed_by_any_decoder_pct=r('open_err_fixed_by_any_decoder', 'open_err'))
    examples[key] = ex_list

# ---------------- report generation ----------------
CXB = ['Enlarged Cardiomediastinum', 'Cardiomegaly', 'Lung Opacity', 'Lung Lesion', 'Edema', 'Consolidation',
       'Pneumonia', 'Atelectasis', 'Pneumothorax', 'Pleural Effusion', 'Pleural Other', 'Fracture', 'Support Devices',
       'No Finding']
rep = {}
rep_ex = {}
for B in ('llava', 'huatuo'):
    tf = os.path.join(RAW, 'data_proc', 'iuxray-report', 'test.json')
    test = {x['id']: x for x in json.load(open(tf, encoding='utf-8'))}
    for arm in ('lora', 'medalign'):
        for kind in ('greedy', 'beam5'):
            f = os.path.join(RAW, 'runs', 'p', f'{B}_iuxray-report', arm, f'final_{kind}.per_sample.jsonl')
            pf = os.path.join(RAW, 'runs', 'p', f'{B}_iuxray-report', arm, f'final_{kind}.preds.jsonl')
            if not os.path.exists(f):
                continue
            preds = load_preds(pf) or {}
            n_ab = n_no = om = fp = tp = fpos = fneg = 0
            per_label = collections.Counter()
            exs = []
            for l in open(f, encoding='utf-8'):
                s = json.loads(l)
                it = test.get(s['question_id'])
                if it is None:
                    continue
                abnormal = it['chexbert_positive'] != ['No Finding']
                ref = s['chexbert_ref'][:13]; hyp = s['chexbert_hyp'][:13]
                if abnormal:
                    n_ab += 1
                    if sum(hyp) == 0:
                        om += 1
                        exs.append(dict(kind='omission', id=it['id'], gt=it['answer'], pred=preds.get(it['id']),
                                        gt_labels=it['chexbert_positive']))
                else:
                    n_no += 1
                    if sum(hyp) > 0:
                        fp += 1
                        exs.append(dict(kind='false_positive', id=it['id'], gt=it['answer'], pred=preds.get(it['id']),
                                        hyp_labels=[CXB[i] for i in range(13) if hyp[i]]))
                for i in range(13):
                    if hyp[i] and not ref[i]:
                        per_label[('FP', CXB[i])] += 1
                    if ref[i] and not hyp[i]:
                        per_label[('FN', CXB[i])] += 1
            # distinct reports
            dist = len(set(preds.values())) if preds else None
            top = collections.Counter(preds.values()).most_common(1)[0] if preds else None
            rep[f'{B}|{arm}|{kind}'] = dict(n_abnormal=n_ab, n_normal=n_no,
                                            abnormal_all_negative_pct=round(100 * om / n_ab, 1) if n_ab else None,
                                            normal_fp_pct=round(100 * fp / n_no, 1) if n_no else None,
                                            distinct_reports=dist, n_reports=len(preds),
                                            most_common_report_share=round(100 * top[1] / len(preds), 1) if top else None,
                                            most_common_report=top[0] if top else None,
                                            top_errors=[(k[0], k[1], v) for k, v in per_label.most_common(8)])
            rep_ex[f'{B}|{arm}|{kind}'] = exs

json.dump(dict(vqa=summary, report=rep), open(os.path.join(OUT, 'fail_summary.json'), 'w'), indent=1)
json.dump(dict(vqa=examples, report=rep_ex), open(os.path.join(OUT, 'fail_examples.json'), 'w'), indent=1)
for k, v in summary.items():
    print(k, {kk: vv for kk, vv in v.items() if kk not in ('counts',)})
for k, v in rep.items():
    print(k, {kk: vv for kk, vv in v.items() if kk not in ('top_errors', 'most_common_report')})
    print('   top errors:', v['top_errors'][:5])
