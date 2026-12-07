"""Score all decoding methods on matched seed-1 LoRA/MedAlign/ERA checkpoints."""
import json
import os

from common import vqa_score, AFS

RUNS = "/mnt/afs/260010240/medhallu/runs"
ARMS = ["lora_s1", "medalign_s1", "medalign_era_s1"]
METHODS = {"greedy": "final_greedy.image.preds.jsonl", "beam": "final_beam5.image.preds.jsonl"}
METHODS.update({m: f"decode/dec.{m}.preds.jsonl" for m in ["nucleus", "vcd", "m3id", "dola", "pai", "opera", "avisc", "damro"]})

result = {}
for dataset in ["SLAKE", "vqa-rad"]:
    collection = "dec" if dataset == "SLAKE" else "p"
    root = f"{RUNS}/{collection}/llava_{dataset}"
    with open(f"{AFS}/data_proc/{dataset}/test.json") as f:
        gt = {x["id"]: x for x in json.load(f)}
    result[dataset] = {}
    for arm in ARMS:
        result[dataset][arm] = {}
        for method, filename in METHODS.items():
            path = os.path.join(root, arm, filename)
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            open_scores = []
            closed_scores = []
            with open(path) as f:
                for line in f:
                    pred = json.loads(line)
                    item = gt[pred["question_id"]]
                    closed = item["answer"].strip().lower() in ("yes", "no")
                    score = vqa_score(pred["text"], item["answer"], "CLOSED" if closed else "OPEN")
                    (closed_scores if closed else open_scores).append(score["closed_hit"] if closed else score["recall"])
            if len(open_scores) + len(closed_scores) != len(gt):
                raise ValueError(f"Incomplete predictions: {path}")
            result[dataset][arm][method] = {"open": 100 * sum(open_scores) / len(open_scores),
                                             "closed": 100 * sum(closed_scores) / len(closed_scores), "n": len(gt)}
print(json.dumps(result, indent=2))
