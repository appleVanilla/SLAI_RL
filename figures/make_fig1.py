"""Fig. 3 of the report: what each control of the constrained problem does to GRPO and to the estimators without
the per-group division (measured / exactly computed data only). Reads ../../rl_report/data, writes fig1.pdf.
(a) exact expected-update dynamics (Prop. 1 regime: F = 3, G = 8, independent labels): posterior at which the converged
    policy starts asserting a finding, vs a fixed multiplier lambda, for nu = 0.02 and 0.5.
(b) IU-Xray, dual ascent: test FPR vs target alpha (10 seeds); gray lines = the five other estimators without the
    division (RLOO, exact gradient, A2C, PPO, REINFORCE++).
(c) IU-Xray, frozen lambda (no dual ascent): test FPR vs lambda (nu = 0.05; mean and sd over 3 seeds).
(d) IU-Xray, penalty nu: sensitivity vs false findings per abnormal study of the test decisions (alpha 0.15; 3 seeds),
    NP-RL nu 0.05-0.5, GRPO nu 0.05 / 0.2 / 0.5, MedAlign draft (data from fig_data.py, checked in check_values.py).
Colours: red = GRPO, blue = without the division (ours), gray = other estimators and baselines.
"""
import json, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DD = HERE.parents[1] / 'rl_report' / 'data'
sys.path.insert(0, str(HERE.parents[1] / 'paper' / 'fig' / 'viz'))
sys.path.insert(0, str(HERE))
import style as S
from fig_data import CURVE, DRAFT_DEC

S.use()
plt.rcParams.update({'font.size': 7.0, 'axes.labelsize': 7.2, 'xtick.labelsize': 6.6, 'ytick.labelsize': 6.6,
                     'lines.markersize': 3.6, 'lines.linewidth': 1.5, 'mathtext.fontset': 'stix'})
RED, BLUE, BLUE_T, GRAY, GRAY_D = S.BAD, S.ERA, S.ERA_TINT, '#b4b8be', '#7d838c'
RED_T = '#fbe4e4'
NOTE = dict(fontsize=6.4, va='center')

fig, ax = plt.subplots(1, 4, figsize=(7.16, 1.60), gridspec_kw={'wspace': 0.36, 'left': 0.052, 'right': 0.995,
                                                              'top': 0.875, 'bottom': 0.215})


def title(a, letter, text):
    a.text(0.0, 1.045, f'({letter}) {text}', transform=a.transAxes, fontsize=7.6, fontweight='bold', ha='left', va='bottom')


# ---------------------------------------------------------------- (a) exact dynamics: threshold vs fixed multiplier
E1b = json.load(open(DD / 'theory_e1b.json'))


def first_up(r):
    p, x = np.array(r['curve']), np.array(r['eta1'])
    if p[0] > 0.5:
        return 0.0
    for i in range(1, len(x)):
        if p[i] > 0.5 >= p[i - 1]:
            return float(x[i - 1] + (x[i] - x[i - 1]) * (0.5 - p[i - 1]) / (p[i] - p[i - 1] + 1e-12))
    return 1.0


LAM = [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
a = ax[0]
a.axhspan(0.47, 0.53, color=RED_T, lw=0, zorder=0)
for nu, ls in [(0.5, (0, (3.2, 1.6))), (0.02, '-')]:
    for est, col, mk in [('exact', BLUE, 'o'), ('grpo', RED, 'v')]:
        y = [first_up(next(r for r in E1b if r['G'] == 8 and r['corr'] == 'indep' and r['others'] == 0.05 and r['z0'] == -2.0
                            and r['nu'] == nu and r['lam'] == lam and r['est'] == est)) for lam in LAM]
        a.plot(LAM, y, color=col, marker=mk, ls=ls, ms=3.2, zorder=4 if est == 'grpo' else 3,
               mfc='white' if nu == 0.5 else col, mew=0.9)
a.set_xscale('symlog', linthresh=0.05); a.set_xlim(-0.006, 6.8)
a.set_xticks([0, 0.1, 1, 5]); a.set_xticklabels(['0', '0.1', '1', '5']); a.minorticks_off()
a.set_ylim(-0.04, 1.04); a.set_yticks([0, 0.5, 1.0]); a.set_yticklabels(['0', '1/2', '1'])
a.set_xlabel('multiplier λ (fixed)'); a.set_ylabel('posterior threshold')
a.text(0.0, 0.655, 'GRPO: fixed at 1/2', color=RED, ha='left', fontweight='bold', **NOTE)
a.text(0.04, 0.925, 'without the division', color=BLUE, ha='left', fontweight='bold', transform=a.transAxes, **NOTE)
a.text(0.068, 0.262, '$\\nu$ = 0.5', color=BLUE, ha='center', **NOTE)
a.text(0.36, 0.105, '$\\nu$ = 0.02', color=BLUE, ha='left', **NOTE)
title(a, 'a', 'Decision threshold (theory)')

# ---------------------------------------------------------------- (b) target alpha, dual ascent, 10 seeds
EX = json.load(open(DD / 'export_est.json'))
AL = [0.1, 0.15, 0.2]
X = [100 * v for v in AL]


def fa(est, al):
    v = [r['normal_FA'] for t, r in EX.items() if re.fullmatch(re.escape(f'g_{est}pc_a{al}') + r'_s\d', t)]
    assert len(v) == 10, (est, al, len(v))
    return float(np.mean(v))


a = ax[1]
a.plot([6, 24], [6, 24], color=S.AXIS, lw=0.7, ls=(0, (1, 1.6)), zorder=1)
a.text(22.0, 19.4, 'FPR = α', color=S.MUTED, ha='right', rotation=39, rotation_mode='anchor', fontsize=6.0, va='center')
for e in ['rloo', 'exact', 'a2c', 'ppo', 'bstd']:
    a.plot(X, [fa(e, al) for al in AL], color=GRAY, lw=1.0, zorder=2)
yb = [fa('in', al) for al in AL]; yr = [fa('grpo', al) for al in AL]
a.plot(X, yb, color=BLUE, marker='o', zorder=4)
a.plot(X, yr, color=RED, marker='v', zorder=4)
for x, y in zip(X, yb):
    a.text(x - 0.45, y + 2.0, f'{y:.1f}', color=BLUE, ha='right', fontweight='bold', **NOTE)
a.text(0.04, 0.925, 'NP-RL (ours)', color=BLUE, ha='left', fontweight='bold', transform=a.transAxes, **NOTE)
a.text(0.04, 0.805, '5 others w/o division', color=GRAY_D, ha='left', transform=a.transAxes, **NOTE)
assert max(yr) - min(yr) < 0.05
a.text(15, 4.6, f'GRPO: {np.mean(yr):.1f} at every target', color=RED, ha='center', fontweight='bold', **NOTE)
a.set_xlim(7.5, 22.0); a.set_xticks([10, 15, 20]); a.set_ylim(0, 27); a.set_yticks([0, 10, 20])
a.set_xlabel('target α (%)'); a.set_ylabel('test FPR (%)')
title(a, 'b', 'Constraint level α')

# ---------------------------------------------------------------- (c) frozen multiplier, 3 seeds
LF = [0.1, 1.0, 5.0]
a = ax[2]


def fix(est):
    mu, sd = [], []
    for l in LF:
        v = [r['normal_FA'] for t, r in EX.items() if re.fullmatch(rf'g_fix_{est}pc_l{l}_s\d', t)]
        assert len(v) == 3, (est, l, len(v))
        mu.append(np.mean(v)); sd.append(np.std(v))
    return np.array(mu), np.array(sd)


for est, mk in [('a2c', 's'), ('ppo', 'D'), ('bstd', '^')]:
    mu, sd = fix(est)
    a.errorbar(LF, mu, yerr=sd, color=GRAY, marker=mk, ms=3.0, lw=1.1, capsize=1.3, elinewidth=0.6, zorder=2)
mu, sd = fix('rloo'); rl = mu
a.errorbar(LF, mu, yerr=sd, color=BLUE, marker='o', capsize=1.3, elinewidth=0.6, zorder=4)
mu, sd = fix('grpo'); gr = mu
a.errorbar(LF, mu, yerr=sd, color=RED, marker='v', capsize=1.3, elinewidth=0.6, zorder=5)
a.set_xscale('log'); a.set_xlim(0.075, 6.8); a.set_xticks(LF); a.set_xticklabels(['0.1', '1', '5']); a.minorticks_off()
a.set_ylim(-10.5, 52); a.set_yticks([0, 20, 40])
a.set_xlabel('multiplier λ (frozen)'); a.set_ylabel('test FPR (%)')
a.text(0.135, 47.5, f'RLOO  {rl[0]:.1f} → {rl[-1]:.1f}', color=BLUE, ha='left', fontweight='bold', **NOTE)
a.text(0.36, 37.0, 'A2C, PPO,', color=GRAY_D, ha='left', **NOTE)
a.text(0.36, 31.0, 'REINFORCE++', color=GRAY_D, ha='left', **NOTE)
a.text(0.088, -5.6, f'GRPO  {gr[0]:.1f} → {gr[-1]:.1f}', color=RED, ha='left', fontweight='bold', **NOTE)
title(a, 'c', 'Multiplier λ')

# ---------------------------------------------------------------- (d) penalty nu, alpha 0.15, 3 seeds
a = ax[3]
xs = [v['FP_abn'] for _, v in CURVE['NP-RL']]; ys = [v['abn_sens'] for _, v in CURVE['NP-RL']]
a.plot(xs, ys, color=BLUE, marker='o', zorder=4)
OFF = {0.05: (-0.07, 2.6, 'right'), 0.1: (0.07, -3.6, 'left'), 0.2: (0.08, -3.0, 'left'), 0.3: (0.08, -2.4, 'left'),
       0.5: (0.06, -6.0, 'center')}
for nu, v in CURVE['NP-RL']:
    dx, dy, ha = OFF[nu]
    a.text(v['FP_abn'] + dx, v['abn_sens'] + dy, f'$\\nu$={nu:g}', color=BLUE, ha=ha, fontsize=6.1, va='center')
gx = [v['FP_abn'] for _, v in CURVE['GRPO']]; gy = [v['abn_sens'] for _, v in CURVE['GRPO']]
a.plot(gx, gy, ls='', color=RED, marker='v', zorder=5)
a.plot([DRAFT_DEC['FP_abn']], [DRAFT_DEC['abn_sens']], ls='', marker='o', color=GRAY_D, ms=3.6, zorder=3)
a.annotate('GRPO, $\\nu$ = 0.05–0.5', xy=(max(gx) + 0.04, np.mean(gy) + 0.6), xytext=(0.58, 12.6), color=RED, fontweight='bold',
           fontsize=6.4, va='center', ha='left', arrowprops=dict(arrowstyle='-', color=RED, lw=0.6, shrinkA=1, shrinkB=1))
a.annotate('MedAlign draft', xy=(DRAFT_DEC['FP_abn'] + 0.03, DRAFT_DEC['abn_sens'] - 0.6), xytext=(0.58, 4.6), color=GRAY_D,
           fontsize=6.4, va='center', ha='left', arrowprops=dict(arrowstyle='-', color=GRAY_D, lw=0.6, shrinkA=1, shrinkB=1))
a.text(0.04, 0.925, 'NP-RL (ours)', color=BLUE, ha='left', fontweight='bold', transform=a.transAxes, **NOTE)
a.set_xlim(-0.06, 1.78); a.set_ylim(0, 56); a.set_xticks([0, 0.5, 1.0, 1.5]); a.set_yticks([0, 20, 40])
a.set_xlabel('false findings per study'); a.set_ylabel('sensitivity (%)')
title(a, 'd', 'Penalty $\\nu$')

for a in ax:
    a.tick_params(length=2, pad=1.5)
    a.yaxis.labelpad = 1.5
fig.savefig(HERE / 'fig1.pdf')
fig.savefig(HERE / 'fig1.png', dpi=300)
print('wrote', HERE / 'fig1.pdf')
