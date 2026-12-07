"""Tabulate powered-pilot runs: runs/pw/<backend>_<dataset>/<arm>."""
import json, os, glob
R = "/mnt/afs/260010240/medhallu/runs/pw"
def fmt(e):
    g = lambda k: f"{e[k]['open_recall']:.1f}/{e[k]['closed_acc']:.1f}" if k in e else "-"
    return f"img {g('image')}  blind {g('blind')}  gray {g('gray')}"
for combo in sorted(os.listdir(R)):
    print(f"===== {combo}")
    for arm in sorted(os.listdir(f"{R}/{combo}")):
        d = f"{R}/{combo}/{arm}"
        fin = f"{d}/final_greedy.metrics.json"
        if os.path.exists(fin):
            m = json.load(open(fin)); print(f"  {arm:16s} FINAL(full test) {fmt(m)}")
        lg = f"{d}/log.json"
        if os.path.exists(lg):
            for r in json.load(open(lg))["log"]:
                if "eval" in r:
                    e = r["eval"]
                    print(f"  {arm:16s} s{r['step']:3d} {fmt(e)}  drift {e.get('drift_seen',0):.3f}/{e.get('drift_unseen',0):.3f}")
        elif not os.path.exists(fin) and os.path.exists(f"{d}/DONE"):
            print(f"  {arm:16s} DONE")
