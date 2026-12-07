"""Mark the best (\\rkA, bold) and second-best (\\rkB, underlined) value of each metric column of Table II, separately
for each generator block (blocks are split at the %HUATUO and %MIMIC lines), over the rows evaluated with our pipeline (gray
published rows excluded). The FPR column is not ranked, since a silent report has the lowest FPR. Idempotent: existing
\\rkA/\\rkB wrappers are removed first; \\gup/\\gdn/\\gls annotations after a value are kept. Usage: python shade_table.py"""
import re
from pathlib import Path

TEX = Path(__file__).resolve().parent.parent / 'main.tex'
s = TEX.read_text(encoding='utf-8')
a = s.index('\\label{tab:main}')
b = s.index('\\end{tabularx}', a)
lines = re.sub(r'\\rk[AB]\{([^{}]*)\}', r'\1', s[a:b]).split('\n')
head = next(ln for ln in lines if 'MF1-14' in ln and 'FPR' in ln and '\\caption' not in ln)
HEAD = [c.strip() for c in head.split('\\\\')[0].split('&')]
NOSHADE = {k for k, h in enumerate(HEAD) if h.startswith('FPR')}
CELL = re.compile(r'\s*(-?\d+(?:\.\d+)?)((?:\\g(?:up|dn|ls)\{[^{}]*\})?)\s*$')
blocks, cur = [], []
for k, ln in enumerate(lines):
    if ln.strip() in ('%HUATUO', '%MIMIC'):
        blocks.append(cur); cur = []
    c = ln.split('\\\\')[0].split('&')
    if len(c) == len(HEAD) and '\\pub' not in ln and ln is not head and '\\multicolumn' not in ln:
        cur.append(k)
blocks.append(cur)
nA = nB = 0
for blk in blocks:
    for col in range(1, len(HEAD)):
        if col in NOSHADE:
            continue
        vals = [(float(m.group(1)), k) for k in blk for m in [CELL.match(lines[k].split('\\\\')[0].split('&')[col])] if m]
        top = sorted({v for v, _ in vals}, reverse=True)
        for v, k in vals:
            if v == top[0] or (len(top) > 1 and v == top[1]):
                row = lines[k].split('\\\\')
                cells = row[0].split('&')
                m = CELL.match(cells[col])
                cells[col] = ' ' + ('\\rkA{%s}' if v == top[0] else '\\rkB{%s}') % m.group(1) + m.group(2) + ' '
                row[0] = '&'.join(cells)
                lines[k] = '\\\\'.join(row)
                nA += v == top[0]; nB += v != top[0]
open(TEX, 'w', encoding='utf-8', newline='\n').write(s[:a] + '\n'.join(lines) + s[b:])
print('marked', nA, 'best and', nB, 'second-best cells in', len(blocks), 'blocks of', [len(x) for x in blocks], 'rows')
