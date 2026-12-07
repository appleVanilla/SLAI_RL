"""Report-generation table from report_metrics.py outputs: full test set (headline metrics) and the ABNORMAL subset
(studies whose reference has any CheXbert finding other than 'No Finding'), where a normal-template generator cannot
score well. Abnormal-subset metrics: per-report means of ROUGE-L / METEOR / BERTScore / RadGraph / RaTEScore, and
CheXbert micro-F1 over the 13 finding labels (No Finding excluded).
usage: report_table.py <run_prefix> [<run_prefix> ...]   (run_prefix = .../final_greedy, reads .report_metrics.json and
       .per_sample.jsonl; label = parent dir name + decoding)"""
import json, os, sys

REF = "/mnt/afs/260010240/medhallu/data_proc/iuxray-report/test.json"
ref = {x["id"]: x for x in json.load(open(REF))}
abn = {i for i, x in ref.items() if any(c != "No Finding" for c in (x.get("chexbert_positive") or []))}


def micro_f1(pairs, idx):
    tp = fp = fn = 0
    for r, h in pairs:
        for k in idx:
            tp += r[k] and h[k]; fp += (not r[k]) and h[k]; fn += r[k] and (not h[k])
    return 100 * 2 * tp / max(1, 2 * tp + fp + fn)


HEAD = ["BLEU", "ROUGE-L", "METEOR", "BERTScore", "CheXbert", "RadGraph", "RaTEScore"]
SUB = [("rougeL", "R-L"), ("meteor", "MTR"), ("bertscore_f1", "BS"), ("radgraph_partial", "RG"), ("ratescore", "RaTE")]
print(f"abnormal studies: {len(abn)}/{len(ref)}")
print(f"{'run':30s} | " + " ".join(f"{h:>9s}" for h in HEAD) + " || abn: " + " ".join(f"{s[1]:>6s}" for s in SUB) +
      "  CXB13-all CXB13-abn")
for pre in sys.argv[1:]:
    mf, pf = pre + ".report_metrics.json", pre + ".per_sample.jsonl"
    if not (os.path.exists(mf) and os.path.exists(pf)):
        print(f"{pre}: missing"); continue
    m = json.load(open(mf))["metrics"]
    rows = [json.loads(l) for l in open(pf)]
    sub = [r for r in rows if r["question_id"] in abn]
    means = [100 * sum(r[k] for r in sub) / max(1, len(sub)) for k, _ in SUB]
    idx = list(range(13))
    c_all = micro_f1([(r["chexbert_ref"], r["chexbert_hyp"]) for r in rows], idx)
    c_abn = micro_f1([(r["chexbert_ref"], r["chexbert_hyp"]) for r in sub], idx)
    lab = "/".join(pre.rstrip("/").split("/")[-2:])
    print(f"{lab:30s} | " + " ".join(f"{m[h]:9.2f}" for h in HEAD) + " ||      " +
          " ".join(f"{v:6.2f}" for v in means) + f"  {c_all:9.2f} {c_abn:9.2f}")
