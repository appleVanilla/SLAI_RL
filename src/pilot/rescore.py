"""Re-score saved predictions with the yes/no closed rule (closed := GT in {yes,no}; everything else open),
matching the LLaVA-Med/MedAlign scorer behaviour. Usage: rescore.py <runs_root> [dataset ...]"""
import json, os, sys, glob
sys.path.insert(0, os.path.dirname(__file__))
from common import vqa_score, AFS

root = sys.argv[1]
PRED = os.environ.get("PRED", "final_greedy")
dsets = sys.argv[2:] or ["SLAKE", "vqa-rad", "path-vqa"]
for D in dsets:
    test = json.load(open(f"{AFS}/data_proc/{D}/test.json"))
    gt = {it["id"]: it for it in test}
    rows = []
    for f in sorted(glob.glob(f"{root}/**/{D}/**/{PRED}.image.preds.jsonl", recursive=True) +
                    glob.glob(f"{root}/**/*_{D}/**/{PRED}.image.preds.jsonl", recursive=True)):
        preds = [json.loads(l) for l in open(f)]
        o, c = [], []
        for p in preds:
            it = gt.get(p["question_id"])
            if it is None:
                continue
            yn = it["answer"].strip().lower() in ("yes", "no")
            s = vqa_score(p["text"], it["answer"], "CLOSED" if yn else "OPEN")
            (c if yn else o).append(s["closed_hit"] if yn else s["recall"])
        if not preds:
            continue
        rows.append((os.path.relpath(os.path.dirname(f), root), 100 * sum(o) / max(1, len(o)), 100 * sum(c) / max(1, len(c)), len(o), len(c)))
    print(f"===== {D} (yes/no closed rule)")
    for r in sorted(set(rows)):
        print(f"  {r[0]:45s} open {r[1]:.2f} (n={r[3]})  closed {r[2]:.2f} (n={r[4]})")
