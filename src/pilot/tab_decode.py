"""Table of decoding baselines (decode/dec.<method>.preds.jsonl) and beam-5 evals per arm, yes/no closed rule.
usage: python tab_decode.py <dataset> [arm ...]"""
import json, os, sys, glob
sys.path.insert(0, os.path.dirname(__file__))
from common import vqa_score, AFS

D = sys.argv[1]
root = os.environ.get("RUNS", "/mnt/afs/260010240/medhallu/runs/dec") + f"/{os.environ.get('BACKEND', 'llava')}_{D}"
arms = sys.argv[2:] or sorted(os.listdir(root))
gt = {it["id"]: it for it in json.load(open(f"{AFS}/data_proc/{D}/test.json"))}


def score(f):
    o, c = [], []
    for l in open(f):
        p = json.loads(l); it = gt.get(p["question_id"])
        if it is None:
            continue
        yn = it["answer"].strip().lower() in ("yes", "no")
        s = vqa_score(p["text"], it["answer"], "CLOSED" if yn else "OPEN")
        (c if yn else o).append(s["closed_hit"] if yn else s["recall"])
    return 100 * sum(o) / max(1, len(o)), 100 * sum(c) / max(1, len(c)), len(o) + len(c)


M = ["greedy_eval", "beam5", "greedy", "vcd", "m3id", "dola", "pai"]
print(f"{'arm':18s} " + " ".join(f"{m:>13s}" for m in M))
for arm in arms:
    fs = {"greedy_eval": f"{root}/{arm}/final_greedy.image.preds.jsonl",
          "beam5": f"{root}/{arm}/final_beam5.image.preds.jsonl"}
    fs.update({m: f"{root}/{arm}/decode/dec.{m}.preds.jsonl" for m in M[2:]})
    cells = []
    for m in M:
        if os.path.exists(fs[m]):
            op, cl, n = score(fs[m])
            cells.append(f"{op:5.2f}/{cl:5.2f}" + ("*" if n < len(gt) else " "))
        else:
            cells.append(f"{'-':>13s}")
    if any(x.strip() != "-" for x in cells):
        print(f"{arm:18s} " + " ".join(f"{x:>13s}" for x in cells))
print("open/closed; * = partial")
