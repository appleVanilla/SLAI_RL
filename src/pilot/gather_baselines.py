"""Collect seed-averaged scores for the paper tables from prediction files (single, consistent scorer).
SLAKE / VQA-RAD / PathVQA: yes/no closed rule (closed := GT in {yes,no}, else open recall), as in rescore.py.
IU-Xray VQA / OmniMedVQA: all questions closed (answer_type), closed_hit incl. multiple choice.
Output: JSON {dataset|backend: {group: {kind: {open, closed, open_sd, closed_sd, n, seeds}}}} to stdout."""
import json, os, re, sys, glob, statistics as st
from common import vqa_score, AFS

RUNS = "/mnt/afs/260010240/medhallu/runs"
ROOTS = {("SLAKE", "llava"): f"{RUNS}/dec/llava_SLAKE", ("vqa-rad", "llava"): f"{RUNS}/p/llava_vqa-rad",
         ("path-vqa", "llava"): f"{RUNS}/dec/llava_path-vqa", ("iuxray-vqa", "llava"): f"{RUNS}/p/llava_iuxray-vqa",
         ("omnimedvqa", "llava"): f"{RUNS}/p/llava_omnimedvqa", ("SLAKE", "huatuo"): f"{RUNS}/p/huatuo_SLAKE",
         ("vqa-rad", "huatuo"): f"{RUNS}/p/huatuo_vqa-rad", ("path-vqa", "huatuo"): f"{RUNS}/p/huatuo_path-vqa",
         ("iuxray-vqa", "huatuo"): f"{RUNS}/p/huatuo_iuxray-vqa", ("omnimedvqa", "huatuo"): f"{RUNS}/p/huatuo_omnimedvqa"}
GROUPS = {"lora": r"^lora(_s\d+)?$", "medalign": r"^medalign(_s\d+)?$", "medalign_era": r"^medalign_era(_s\d+)?$",
          "medalign_region": r"^medalign_region$", "medalign_gray": r"^medalign_gray$", "lora_gray_m1": r"^dec_m1$",
          "lora_gray_m2": r"^dec_m2$", "era_only": r"^era_only$", "era_rand": r"^medalign_era_rand$",
          "era_const": r"^medalign_era_const$", "era_shuf": r"^medalign_era_shuf$",
          "era_mir": r"^medalign_era_mir(_s\d+)?$", "era_mix": r"^medalign_era_mix(_s\d+)?$", "era_rt": r"^medalign_era_rt(_s\d+)?$",
          "era_rs03": r"^medalign_era_rs03$", "att_only": r"^medalign_att_only$", "vis_only": r"^medalign_vis_only$",
          "a3tune_style": r"^a3tune_style$", "mmedpo_style": r"^mmedpo_style$",
          "lora_era": r"^lora_era(_s\d+)?$", "era_g03": r"^medalign_era_g03$", "era_k30": r"^medalign_era_k30$",
          "era_L24": r"^medalign_era_L24$"}
KINDS = {"greedy": "final_greedy.image.preds.jsonl", "beam5": "final_beam5.image.preds.jsonl",
         "gray": "final_greedy.gray.preds.jsonl", "blind": "final_greedy.blind.preds.jsonl"}
KINDS.update({m: f"decode/dec.{m}.preds.jsonl" for m in ["vcd", "m3id", "dola", "pai", "nucleus", "opera", "avisc", "damro"]})
KINDS["greedy_bs1"] = "decode/dec.greedy.preds.jsonl"


def score(f, gt, yn_rule):
    o, c = [], []
    for l in open(f):
        try:  # tolerate a truncated last line (e.g. a write cut off when the quota was full)
            p = json.loads(l)
        except json.JSONDecodeError:
            continue
        it = gt.get(p["question_id"])
        if it is None:
            continue
        closed = (it["answer"].strip().lower() in ("yes", "no")) if yn_rule else it["answer_type"] == "CLOSED"
        s = vqa_score(p["text"], it["answer"], "CLOSED" if closed else "OPEN")
        (c if closed else o).append(s["closed_hit"] if closed else s["recall"])
    if len(o) + len(c) < 0.98 * len(gt):  # partial prediction file
        return None
    m = lambda x: 100 * sum(x) / len(x) if x else None
    return m(o), m(c)


out = {}
for (D, B), root in ROOTS.items():
    if not os.path.isdir(root):
        continue
    gt = {x["id"]: x for x in json.load(open(f"{AFS}/data_proc/{D}/test.json"))}
    yn = D in ("SLAKE", "vqa-rad", "path-vqa")
    arms = sorted(os.listdir(root))
    res = {}
    for g, rx in GROUPS.items():
        members = [a for a in arms if re.match(rx, a)]
        for k, fn in KINDS.items():
            vals = []
            for a in members:
                f = os.path.join(root, a, fn)
                if os.path.exists(f):
                    s = score(f, gt, yn)
                    if s is not None:
                        vals.append((a, s))
            if not vals:
                continue
            op = [v[1][0] for v in vals if v[1][0] is not None]
            cl = [v[1][1] for v in vals if v[1][1] is not None]
            res.setdefault(g, {})[k] = {
                "open": st.mean(op) if op else None, "closed": st.mean(cl) if cl else None,
                "open_sd": st.stdev(op) if len(op) > 1 else None, "closed_sd": st.stdev(cl) if len(cl) > 1 else None,
                "n": len(vals), "seeds": [v[0] for v in vals],
                "values": {v[0]: {"open": v[1][0], "closed": v[1][1]} for v in vals}}
    out[f"{D}|{B}"] = res

# The style/margin batch used ROOT=dec for VQA-RAD, unlike the main VQA-RAD runs.
for D, B in [("vqa-rad", "llava")]:
    root = f"{RUNS}/dec/{B}_{D}"
    gt = {x["id"]: x for x in json.load(open(f"{AFS}/data_proc/{D}/test.json"))}
    for g in ["a3tune_style", "mmedpo_style", "lora_gray_m1", "lora_gray_m2"]:
        arm = "dec_m1" if g == "lora_gray_m1" else "dec_m2" if g == "lora_gray_m2" else g
        f = os.path.join(root, arm, KINDS["greedy"])
        if not os.path.exists(f):
            continue
        s = score(f, gt, True)
        if s is not None:
            out.setdefault(f"{D}|{B}", {}).setdefault(g, {})["greedy"] = {
                "open": s[0], "closed": s[1], "open_sd": None, "closed_sd": None,
                "n": 1, "seeds": [arm], "values": {arm: {"open": s[0], "closed": s[1]}}}
json.dump(out, sys.stdout, indent=1)
