"""Measured values shared by the figure scripts and the value checks (reads ../../rl_report/data).
PTS:       sensitivity, FPR and MF1-14 of the LLaVA-Med rows of Table II (IU-Xray), seed means from the bootstrap files.
CURVE:     test decisions on abnormal studies as the penalty nu varies (alpha 0.15, 3 seeds): NP-RL nu 0.05-0.5,
           GRPO nu 0.05 / 0.2 / 0.5; plotted in Fig. 2(d) by make_fig1.py.
DRAFT_DEC: the same measures for the CheXbert labels of the MedAlign draft.
check_values.py compares these with Table I and the text of ../main.tex.
"""
import json
from pathlib import Path

DD = Path(__file__).resolve().parents[2] / 'rl_report' / 'data'


def boot(fn, name):
    s = json.load(open(DD / fn))['systems'][name]
    return {'sens': s['abn_sens'][0], 'FPR': s['normal_FA'][0], 'MF1': s['MF1-14'][0]}


def gate(fam):
    g = json.load(open(DD / 'gate_crossfit_a0.15.json'))['families'][fam]
    return {'sens': g['gated_abn_sens'][0], 'FPR': g['gated_normal_FA'][0], 'MF1': g['gated_MF1-14'][0]}


# Table II row label -> source, in table order
PTS = {
    'LoRA': boot('boot_main_rows.json', 'LoRA'),
    'MedAlign': boot('boot_main_rows.json', 'MedAlign'),
    'MedAlign, beam 5': boot('boot_main_rows.json', 'MedAlignBeam'),
    'no fine-tuning': boot('boot_g4_rows.json', 'G2zs'),
    'GRPO, references as targets': boot('geval2_g3fam_chexbert.json', 'G3_GRPO'),
    'RLOO, references as targets': boot('geval2_g3fam_chexbert.json', 'G3_RLOO'),
    'GRPO, decisions as targets': boot('boot_g4_rows.json', 'G4grpo'),
    'RLOO, decisions as targets': boot('boot_g4_rows.json', 'G4rloo'),
    'draft, no edit': boot('boot_vs_draft.json', 'Draft'),
    '+ probe score $>$0.7, no policy': boot('boot_rule07.json', 'Rule07'),
    '+ GRPO policy': boot('boot_grpopc.json', 'GRPOpc'),
    '+ plug-in classifier': boot('boot_main_rows2.json', 'Plugin'),
    '+ NP-RL (ours)': boot('boot_main_rows2.json', 'NPRL'),
    '+ NP-RL, calibrated (ours)': gate('NP-RL'),
    '+ NP-RL, held-out $\\nu$ (ours)': boot('boot_nu_sweep.json', 'NPRL20'),
}
NU = json.load(open(DD / 'nu_sweep_ops.json'))
GN = json.load(open(DD / 'grpo_nu.json'))
DRAFT_DEC = NU['draft']['mean']
NUS = [0.05, 0.1, 0.2, 0.3, 0.5]
CURVE = {'NP-RL': [(nu, NU[f'NP-RL nu{nu}']['mean']) for nu in NUS],
         'GRPO': [(float(k), v) for k, v in sorted(GN.items(), key=lambda kv: float(kv[0]))]}
