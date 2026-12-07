"""Seed-aggregated table for a runs root (eval_vqa metrics: image mode). usage: tab_seeds.py <runs_dir> [groups.json]
Default groups: arm prefix before _sN (e.g. medalign_era_s3 -> medalign_era)."""
import json, os, re, sys, statistics as st

root = sys.argv[1]
groups = {}
for a in sorted(os.listdir(root)):
    if not os.path.isdir(os.path.join(root, a)):
        continue
    g = re.sub(r"_s\d+$", "", a)
    groups.setdefault(g, []).append(a)
for g, arms in sorted(groups.items()):
    for kind in ["final_greedy", "final_beam5"]:
        o, c = [], []
        for a in arms:
            f = os.path.join(root, a, f"{kind}.metrics.json")
            if os.path.exists(f):
                m = json.load(open(f))["image"]
                o.append(m["open_recall"]); c.append(m["closed_acc"])
        if c:
            so = " ".join(f"{x:.1f}" for x in o)
            sd = f" sd {st.stdev(o):.2f}" if len(o) > 1 else ""
            print(f"{g:20s} {kind[6:]:7s} n={len(c)}  open {st.mean(o):6.2f} [{so}]{sd}  closed {st.mean(c):6.2f}")
