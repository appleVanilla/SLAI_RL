"""Decompose saved CheXbert-13 report predictions into precision, recall, F1 and normal-study false positives.
Normal/abnormal study membership follows report_table.py and data_proc/iuxray-report/test.json,
not the inferred reference labels used for finding-level scoring."""
import argparse
import json
import os


def prf(rows):
    tp = fp = fn = 0
    for row in rows:
        for r, h in zip(row["chexbert_ref"][:13], row["chexbert_hyp"][:13]):
            tp += int(r == 1 and h == 1)
            fp += int(r == 0 and h == 1)
            fn += int(r == 1 and h == 0)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": 100 * precision, "recall": 100 * recall, "f1": 100 * f1}


def summarize(rows, abnormal_ids):
    abnormal = [r for r in rows if r["question_id"] in abnormal_ids]
    normal = [r for r in rows if r["question_id"] not in abnormal_ids]
    false_positive_studies = sum(any(r["chexbert_hyp"][:13]) for r in normal)
    return {
        "n": len(rows),
        "all": prf(rows),
        "abnormal": prf(abnormal),
        "normal_studies": len(normal),
        "normal_with_predicted_findings": false_positive_studies,
        "normal_false_positive_rate": 100 * false_positive_studies / len(normal) if normal else None,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/afs/260010240/medhallu/runs/p/llava_iuxray-report")
    ap.add_argument("--data", default="/mnt/afs/260010240/medhallu/data_proc/iuxray-report/test.json")
    ap.add_argument("--arms", default="lora,medalign,medalign_era")
    ap.add_argument("--decodings", default="final_greedy,final_beam5")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.data) as f:
        refs = json.load(f)
    abnormal_ids = {x["id"] for x in refs if any(c != "No Finding" for c in (x.get("chexbert_positive") or []))}
    result = {}
    for arm in args.arms.split(","):
        result[arm] = {}
        for decoding in args.decodings.split(","):
            path = os.path.join(args.root, arm, decoding + ".per_sample.jsonl")
            with open(path) as f:
                rows = [json.loads(line) for line in f if line.strip()]
            if len(rows) != 590:
                raise ValueError(f"Expected 590 reports in {path}, found {len(rows)}")
            result[arm][decoding] = summarize(rows, abnormal_ids)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
