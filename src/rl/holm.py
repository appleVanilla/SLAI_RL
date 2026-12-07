"""Holm-Bonferroni correction over a family of paired bootstrap comparisons from boot.py outputs.
Usage: python holm.py --out holm.json FILE.json:SYSTEM:TAG:METRIC [...]
  TAG = vs_base | vs_cmp (the comparison stored by boot.py), METRIC e.g. MF1-14. Uses boot.py's two-sided bootstrap p
  (5th field of the difference entry). Prints the family with raw and Holm-adjusted p and the decision at 0.05.
"""
import json, argparse

ap = argparse.ArgumentParser()
ap.add_argument('--out', default='')
ap.add_argument('--alpha', type=float, default=0.05)
ap.add_argument('comps', nargs='+')
a = ap.parse_args()
rows = []
for c in a.comps:
    fn, sysname, tag, metric = c.rsplit(':', 3)
    d = json.load(open(fn))['systems'][sysname][tag][metric]
    rows.append({'comparison': f'{sysname} {tag} {metric}', 'file': fn, 'diff': d[0], 'ci': d[1:3], 'p': d[4]})
order = sorted(range(len(rows)), key=lambda i: rows[i]['p'])
m, running = len(rows), 0.0
for r_, i in enumerate(order):
    adj = min(1.0, (m - r_) * rows[i]['p'])
    running = max(running, adj)  # monotone step-down
    rows[i]['p_holm'] = round(running, 4)
    rows[i]['reject'] = running < a.alpha
for r in rows:
    print(f"{r['comparison']:45s} diff {r['diff']:7.2f} CI {r['ci']} p {r['p']:.4f} holm {r['p_holm']:.4f} {'*' if r['reject'] else ''}")
if a.out:
    json.dump(rows, open(a.out, 'w'), indent=1)
