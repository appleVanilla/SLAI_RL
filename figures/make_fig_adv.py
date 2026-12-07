"""Didactic figure for the course report (analytic, no experimental data).
(a) Advantage given to a sample that asserts finding f, in a group of G=8 samples where K=4 assert f and the samples
    differ only in f, as a function of the reward gap Delta caused by asserting f: GRPO's is constant, RLOO's scales.
(b) Sign of the expected update of the assertion logit for a one-finding study (|Y|=1, so m_f = eta_f) on an abnormal
    context (q_f = 0): GRPO follows 2*eta-1 whatever nu; without the division it follows eta - nu(1-eta), whose zero
    (the NP threshold nu/(1+nu)) moves with nu.
Colours: red = GRPO, blue = without the division. Usage: python make_fig_adv.py"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.size': 8.5, 'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
RED, BLUE, GRAY = '#C0392B', '#1F5FAF', '#8A8A8A'
G, K = 8, 4
d = np.logspace(-2, 0, 200)
grpo = (G - K) / G * np.sqrt(G * (G - 1) / (K * (G - K))) * np.ones_like(d)   # sign(Delta) * const
rloo = G / (G - 1) * d * (G - K) / G

fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.35))
a = ax[0]
a.plot(d, grpo, color=RED, lw=2, label='GRPO (divides by group sd)')
a.plot(d, rloo, color=BLUE, lw=2, label='RLOO / NP-RL (no division)')
a.set_xscale('log'); a.set_xlabel(r'reward gap $\Delta_f$ caused by asserting $f$')
a.set_ylabel('advantage of an\nasserting sample')
a.legend(frameon=False, loc='upper left', fontsize=7.5)
a.set_title('(a) the division erases the size of the gap', fontsize=8.5, loc='left')

b = ax[1]
eta = np.linspace(0, 1, 201)
b.axhline(0, color=GRAY, lw=0.6)
b.plot(eta, 2 * eta - 1, color=RED, lw=2, label=r'GRPO: $2\eta-1$ (any $\nu$)')
for nu, ls in [(0.05, '-'), (0.2, '--'), (0.5, ':')]:
    b.plot(eta, eta - nu * (1 - eta), color=BLUE, lw=1.6, ls=ls, label=rf'no division, $\nu={nu}$')
    b.plot([nu / (1 + nu)], [0], 'o', color=BLUE, ms=3.5)
b.plot([0.5], [0], 'o', color=RED, ms=4)
b.set_xlabel(r'posterior $\eta_f$ that the finding is present')
b.set_ylabel('expected update\n(sign = direction)')
b.legend(frameon=False, fontsize=7, loc='lower right')
b.set_title('(b) where the update changes sign', fontsize=8.5, loc='left')
fig.tight_layout(w_pad=2.0)
fig.savefig(Path(__file__).resolve().parent / 'fig_adv.pdf')
print('wrote fig_adv.pdf')
