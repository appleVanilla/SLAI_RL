"""Compare two saved VQA prediction files: exact-match transitions, recall/precision, extra tokens and answer length.
Extra-token status is an automatic proxy, not a clinical unsupported-claim label."""
import argparse
import json
from collections import Counter

from common import vqa_score
from eval_metrics.evaluate_metrics import calculate_f1score
from eval_metrics.glossary import normalize_word


def load_preds(path):
    with open(path) as f:
        return {x["question_id"]: x["text"] for x in map(json.loads, f)}


def evaluate(pred, gt):
    p = normalize_word(pred.lower())
    g = normalize_word(gt.lower())
    _, precision, recall = calculate_f1score(p, g)
    score = vqa_score(pred, gt, "OPEN")
    pt, gt_tokens = set(p.split()), set(g.split())
    return {
        "recall": recall,
        "precision": precision,
        "em": score["em"],
        "words": len(p.split()),
        "extra_tokens": sorted(pt - gt_tokens),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--method", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.data) as f:
        gt = {x["id"]: x["answer"] for x in json.load(f) if x["answer"].strip().lower() not in ("yes", "no")}
    baseline = load_preds(args.baseline)
    method = load_preds(args.method)
    ids = sorted(set(gt) & set(baseline) & set(method))
    if len(ids) != len(gt):
        raise ValueError(f"Expected complete open-question coverage: gt={len(gt)}, matched={len(ids)}")
    rows = []
    for qid in ids:
        b = evaluate(baseline[qid], gt[qid])
        m = evaluate(method[qid], gt[qid])
        rows.append({"id": qid, "gt": gt[qid], "baseline_text": baseline[qid], "method_text": method[qid],
                     "baseline": b, "method": m})
    summary = {
        "n_open": len(rows),
        "baseline_mean_recall": 100 * sum(r["baseline"]["recall"] for r in rows) / len(rows),
        "method_mean_recall": 100 * sum(r["method"]["recall"] for r in rows) / len(rows),
        "baseline_mean_precision": 100 * sum(r["baseline"]["precision"] for r in rows) / len(rows),
        "method_mean_precision": 100 * sum(r["method"]["precision"] for r in rows) / len(rows),
        "baseline_mean_words": sum(r["baseline"]["words"] for r in rows) / len(rows),
        "method_mean_words": sum(r["method"]["words"] for r in rows) / len(rows),
        "baseline_extra_token_rate": 100 * sum(bool(r["baseline"]["extra_tokens"]) for r in rows) / len(rows),
        "method_extra_token_rate": 100 * sum(bool(r["method"]["extra_tokens"]) for r in rows) / len(rows),
        "exact_match_corrections": sum(r["baseline"]["em"] < 1 and r["method"]["em"] == 1 for r in rows),
        "exact_match_regressions": sum(r["baseline"]["em"] == 1 and r["method"]["em"] < 1 for r in rows),
        "extra_token_added": sum(not r["baseline"]["extra_tokens"] and bool(r["method"]["extra_tokens"]) for r in rows),
        "extra_token_removed": sum(bool(r["baseline"]["extra_tokens"]) and not r["method"]["extra_tokens"] for r in rows),
    }
    transition_counts = Counter((r["baseline"]["em"], r["method"]["em"]) for r in rows)
    summary["exact_match_transition_counts"] = {f"{b}->{m}": n for (b, m), n in sorted(transition_counts.items())}
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)
    print(json.dumps(summary, indent=2))
