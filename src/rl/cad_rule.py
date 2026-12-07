"""Non-RL baseline: rule-based CAD insertion into an existing report.
For each test study, the second reader (UniMed-CLIP probe fitted on the training split) flags up to k findings with
probability > thr. Sentences of the base report that mention a flagged finding are dropped and replaced by one
positive templated sentence per flagged finding. Writes <out>.preds.jsonl (score with rmetrics.sh / rep_base.py).
Usage: python cad_rule.py --base <preds.jsonl> --out <prefix> [--thr 0.5] [--k 2] [--sr full]
       python cad_rule.py --base <preds.jsonl> --sweep        # op-metrics for a grid of thresholds (CheXbert, CPU)
"""
import os, sys, json, re, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from second_reader import SecondReader

SENT = {"Enlarged Cardiomediastinum": "The cardiomediastinal silhouette is enlarged.",
        "Cardiomegaly": "The heart is enlarged.", "Lung Opacity": "There is an airspace opacity.",
        "Lung Lesion": "There is a pulmonary nodule.", "Edema": "There is pulmonary edema.",
        "Consolidation": "There is focal consolidation.", "Pneumonia": "There is pneumonia.",
        "Atelectasis": "There is atelectasis.", "Pneumothorax": "There is a pneumothorax.",
        "Pleural Effusion": "There is a pleural effusion.", "Pleural Other": "There is pleural thickening.",
        "Fracture": "There is a rib fracture.", "Support Devices": "Support devices are present."}
KEY = {"Enlarged Cardiomediastinum": r"cardiomediastinal|mediastin", "Cardiomegaly": r"heart|cardiac|cardiomegaly",
       "Lung Opacity": r"opacit|airspace", "Lung Lesion": r"nodul|mass|lesion", "Edema": r"edema",
       "Consolidation": r"consolidat", "Pneumonia": r"pneumonia", "Atelectasis": r"atelecta",
       "Pneumothorax": r"pneumothora", "Pleural Effusion": r"effusion", "Pleural Other": r"pleural thicken",
       "Fracture": r"fractur", "Support Devices": r"device|catheter|tube|pacemaker"}
D = '/mnt/afs/260010240/medhallu/data_proc/' + os.environ.get('MH_DATA', 'iuxray-report')  # dataset switch


def insert(text, flags):
    sents = [s.strip() for s in re.split(r'(?<=\.)\s+', text) if s.strip()]
    for f in flags:
        sents = [s for s in sents if not re.search(KEY[f], s.lower())]
    return ' '.join(sents + [SENT[f] for f in flags])


def run(base, sr, thr, k):
    items = {x['id']: x for x in json.load(open(f'{D}/test.json'))}
    preds = [json.loads(l) for l in open(base)]
    P = sr.probs([items[p['question_id']]['image'] for p in preds])
    out = []
    for p, pr in zip(preds, P):
        fl = [sr.labels[j] for j in torch.argsort(pr, descending=True).tolist()
              if sr.labels[j] != 'No Finding' and pr[j] > thr][:k]
        out.append({'question_id': p['question_id'], 'text': insert(p['text'], fl)})
    return out, items


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--out', default='')
    ap.add_argument('--thr', type=float, default=0.5)
    ap.add_argument('--k', type=int, default=2)
    ap.add_argument('--sr', default='full')
    ap.add_argument('--sweep', action='store_true')
    a = ap.parse_args()
    sr = SecondReader(a.sr)
    if a.sweep:
        from report_reward import CheXbert, op_metrics
        cx = CheXbert(device='cuda' if torch.cuda.is_available() else 'cpu')
        items = {x['id']: x for x in json.load(open(f'{D}/test.json'))}
        ids = [json.loads(l)['question_id'] for l in open(a.base)]
        refs = cx.label([items[i]['answer'] for i in ids])
        for thr in [1.01, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]:
            out, _ = run(a.base, sr, thr, a.k)
            print('SWEEP thr', thr, json.dumps({k: round(v, 2) for k, v in op_metrics(cx.label([o['text'] for o in out]), refs).items()}), flush=True)
    else:
        out, _ = run(a.base, sr, a.thr, a.k)
        with open(a.out + '.preds.jsonl', 'w') as f:
            for o in out:
                f.write(json.dumps(o) + '\n')
        print('wrote', a.out + '.preds.jsonl', len(out))
