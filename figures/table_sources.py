"""Print MF1-14 / sensitivity / FPR of every system in the bootstrap and calibration files of rl_report/data, to trace
Table I's label-space columns to their source files. Usage: python table_sources.py"""
import json
from pathlib import Path

DD = Path(__file__).resolve().parents[2] / 'rl_report' / 'data'
for fn in sorted(DD.glob('boot_*.json')) + sorted(DD.glob('geval*_chexbert.json')):
    d = json.load(open(fn))
    if 'systems' not in d:
        continue
    for k, s in d['systems'].items():
        g = lambda m: round(s[m][0], 1) if m in s else None
        print(f'{fn.name:38s} {k:22s} n_files={len(s.get("files", [])):2d} MF1-14={g("MF1-14")} sens={g("abn_sens")} FPR={g("normal_FA")}')
g = json.load(open(DD / 'gate_crossfit_a0.15.json'))
for fam, v in g['families'].items():
    print('gate_crossfit', fam, 'MF1-14', round(v['gated_MF1-14'][0], 1), 'sens', round(v['gated_abn_sens'][0], 1), 'FPR', round(v['gated_normal_FA'][0], 1))
