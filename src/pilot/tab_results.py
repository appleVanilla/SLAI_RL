import json, os, sys
R = sys.argv[1] if len(sys.argv) > 1 else "/mnt/afs/260010240/medhallu/runs/vqarad"
for arm in sorted(d for d in os.listdir(R) if d.startswith("grpo")):
    f = f"{R}/{arm}/log.json"
    if not os.path.exists(f):
        print(arm, "no log"); continue
    for r in json.load(open(f))["log"]:
        if "eval" in r:
            e = r["eval"]
            g = lambda k: f"{e[k]['open_recall']:.1f}/{e[k]['closed_acc']:.1f}"
            print(f"{arm:15s} s{r['step']:3d} img {g('image')} blind {g('blind')} gray {g('gray')} "
                  f"drift {e.get('drift_seen', 0):.4f}/{e.get('drift_unseen', 0):.4f}")
