"""Compare two runs' predictions per question type (first words / source dataset). usage: err_by_qtype.py <dataset> <predsA> <predsB>"""
import json, sys, collections, re
from common import vqa_score, AFS

D, fa, fb = sys.argv[1], sys.argv[2], sys.argv[3]
gt = {x["id"]: x for x in json.load(open(f"{AFS}/data_proc/{D}/test.json"))}
pa = {json.loads(l)["question_id"]: json.loads(l)["text"] for l in open(fa)}
pb = {json.loads(l)["question_id"]: json.loads(l)["text"] for l in open(fb)}


def qtype(x):
    q = x["question"].split("Please choose")[0].lower()
    q = re.sub(r"[^a-z ]", " ", q)
    return " ".join(q.split()[:4])


agg = collections.defaultdict(lambda: [0, 0, 0])
src = collections.defaultdict(lambda: [0, 0, 0])
flips = []
for i, x in gt.items():
    if i not in pa or i not in pb:
        continue
    ha = vqa_score(pa[i], x["answer"], x["answer_type"]).get("closed_hit", 0)
    hb = vqa_score(pb[i], x["answer"], x["answer_type"]).get("closed_hit", 0)
    for d, k in ((agg, qtype(x)), (src, i.split("_test_")[-1].rsplit("_", 1)[0])):
        d[k][0] += 1; d[k][1] += ha; d[k][2] += hb
    if ha and not hb:
        flips.append((x["question"][:90], x["answer"], pb[i]))
print("by source: n  A%  B%")
for k, (n, a, b) in sorted(src.items(), key=lambda t: -t[1][0]):
    print(f"  {k[:30]:30s} {n:5d} {100*a/n:6.1f} {100*b/n:6.1f}")
print("by question type (n>=30): n  A%  B%")
for k, (n, a, b) in sorted(agg.items(), key=lambda t: -t[1][0]):
    if n >= 30:
        print(f"  {k:30s} {n:5d} {100*a/n:6.1f} {100*b/n:6.1f}")
print(f"A right, B wrong: {len(flips)}; examples:")
for f in flips[:12]:
    print("  ", f)
