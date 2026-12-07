"""Check that every value plotted or quoted in the figures agrees with Table I, the text and the source files.
  - Table I: sensitivity, FPR and MF1-14 of each LLaVA-Med row (IU-Xray block) against the bootstrap files read by
    fig_data.PTS.
  - Fig. 2(d): the nu-sweep numbers quoted in the text (same data as the panel, fig_data.CURVE).
  - Fig. 1 (overview.drawio) and Fig. 3 (fig_cases.tex): inserted sentences, probe scores, policy probabilities,
    calibration scores h(s), the 50/50 halvings and the median threshold against ../../rl_report/data/paper_cases*.json.
Exits non-zero on any mismatch. Usage: python check_values.py"""
import html, json, re, sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
DD = HERE.parents[1] / 'rl_report' / 'data'
sys.path.insert(0, str(HERE))
from fig_data import PTS, CURVE, DRAFT_DEC

TEX = (HERE.parent / 'main.tex').read_text(encoding='utf-8')
bad = []


def cells(line):
    line = re.sub(r'\\rk[ABC]\{([^{}]*)\}', r'\1', line)
    line = re.sub(r'\\g(up|dn)\{[^{}]*\}|\\rowcolor\{[^{}]*\}|\\quad|\\textbf\{([^{}]*)\}', lambda m: m.group(2) or '', line)
    return [c.strip() for c in line.split('\\\\')[0].split('&')]


# --- Table I, LLaVA-Med block (IU-Xray columns MF1-14, sens, FPR)
blk = TEX[TEX.index('\\label{tab:main}'):TEX.index('%HUATUO')]
rows = {}
for ln in blk.splitlines():
    c = cells(ln)
    if len(c) == 11 and c[0] in PTS:
        rows[c[0]] = c
for k, v in PTS.items():
    if k not in rows:
        bad.append(f'Table II row missing: {k}'); continue
    for col, m in [(1, 'MF1'), (2, 'sens'), (3, 'FPR')]:
        t = float(rows[k][col])
        if abs(t - v[m]) > 0.051:
            bad.append(f'{k}: {m} table {t} vs source {v[m]:.3f}')
print(f'Table II: {len(rows)} of {len(PTS)} rows checked')
raw = {}
for ln in blk.splitlines():
    for k in PTS:
        if k in ln and '(ours)' in k and ln.count('&') == 10:
            raw[k] = [float(x) for x in re.findall(r'\\g(?:up|dn)\{([0-9.]+)\}', ln)]
for k, g in raw.items():
    want = [abs(PTS[k][m] - PTS['draft, no edit'][m]) for m in ('MF1', 'sens', 'FPR')]
    if len(g) != 3 or any(abs(x - w) > 0.051 for x, w in zip(g, want)):
        bad.append(f'{k}: gains {g} vs source {[round(w, 2) for w in want]}')
print(f'Table II: gains over the draft checked for {len(raw)} rows')

# --- Fig. 2(d) against the text
nprl = [round(v['abn_sens'], 1) for _, v in CURVE['NP-RL']]
grpo = sorted(round(v['abn_sens'], 1) for _, v in CURVE['GRPO'])
q = ', '.join(f'{x:.1f}' for x in nprl[:-1]) + f' and {nprl[-1]:.1f}'
if q not in TEX:
    bad.append(f'text lacks NP-RL nu sweep "{q}"')
if f'{grpo[0]:.1f}--{grpo[-1]:.1f}' not in TEX:
    bad.append(f'text lacks GRPO nu range {grpo[0]:.1f}--{grpo[-1]:.1f}')
if 'Fig.~\\ref{fig:theory}d' not in TEX:
    bad.append('text does not point to Fig. 2(d)')
print('Fig. 2(d): NP-RL', nprl, 'GRPO', grpo, 'draft', round(DRAFT_DEC['abn_sens'], 1), round(DRAFT_DEC['FP_abn'], 2))

# --- Fig. 1 and Fig. 3 against paper_cases.json / paper_cases_tau.json
C = {r['short']: r for r in json.load(open(DD / 'paper_cases.json'))}
T = json.load(open(DD / 'paper_cases_tau.json'))
H = {k.split('_')[3]: v for k, v in T['studies'].items()}          # iuxray_report_test_CXR535_IM-2142 -> CXR535
plain = lambda s: re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', s)))
case_tex = (HERE / 'fig_cases.tex').read_text(encoding='utf-8')
case_txt = re.sub(r'\s+', ' ', re.sub(r'\\[a-zA-Z]+\*?|[{}$]', ' ', case_tex))
dio = ET.parse(HERE / 'overview.drawio').getroot()
dio_txt = plain(' '.join(c.get('value', '') for c in dio.iter('mxCell')))
tau = f"{T['tau_median']:.2f}"
for name, txt, studies in [('fig_cases.tex', case_txt, ['CXR535', 'CXR510']), ('overview.drawio', dio_txt, ['CXR3798'])]:
    if tau not in txt:
        bad.append(f'{name}: median tau {tau} not shown')
    for s in studies:
        r = C[s]
        for sent in re.split(r'(?<=\.)\s+', r['nprl']['edited']):
            if sent.strip() and sent not in r['draft'] and sent.strip() not in txt:
                bad.append(f'{name}/{s}: inserted sentence not shown verbatim: {sent}')
        vals = []
        for f in r['nprl']['decision']:
            vals += [f"{r['probe'][f]:.2f}", f"{r['nprl']['prob'][f]:.2f}", f"{r['grpo']['prob'][f]:.2f}"]
            if name == 'fig_cases.tex' and r['normal']:
                vals.append(f"{r['nu02']['prob'][f]:.2f}")
        vals.append(f"{H[s]['h']:.2f}")
        for val in vals:
            if val not in txt:
                bad.append(f'{name}/{s}: value {val} not in figure')
        if H[s]['kept'] != H[s]['of']:
            bad.append(f'{s}: positive call kept in {H[s]["kept"]}/{H[s]["of"]} halvings, figure says all')
        elif name == 'fig_cases.tex' and f"{H[s]['kept']}/{H[s]['of']}" not in txt:
            bad.append(f'{name}/{s}: halvings {H[s]["kept"]}/{H[s]["of"]} not shown')
print('cases:', {s: (C[s]['ref_labels'], C[s]['nprl']['decision'], C[s]['grpo']['decision'], round(H[s]['h'], 2)) for s in ['CXR535', 'CXR510', 'CXR3798']},
      'tau', tau)
if bad:
    print('MISMATCHES:'); [print('  ', b) for b in bad]; sys.exit(1)
print('ALL CHECKS PASSED')
