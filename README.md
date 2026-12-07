# NP-RL: constrained policy gradients for radiology report generation

Code for the course project report *"Why GRPO Ignores the Constraint: Constrained Policy Gradients for Radiology
Reports that Omit Fewer Findings"* (Reinforcement Learning, final project).

**Summary.** We select the findings a chest X-ray report should assert with a policy trained by constrained
reinforcement learning: a Neyman–Pearson (NP) Lagrangian reward (recovered findings minus a penalty per false finding
minus λ for a positive call on a normal study) and dual ascent on λ to keep the false positive rate (FPR) below α.
We show that GRPO's division of each reward by the group's standard deviation fixes the decision threshold at
posterior 1/2, whatever α, λ or the penalty ν, and that estimators without this division (ours, RLOO, the exact
gradient, A2C, PPO, REINFORCE++) follow the constraint. Editing MedAlign's reports with the learned decisions raises
CheXbert macro-F1 from 10.9 to 27.0 on IU-Xray and from 23.1 to 40.8 on MIMIC-CXR.

## Repository layout

| Path | What it contains |
|---|---|
| `src/rl/arb_rl.py` | Decision-layer RL: NP reward, dual ascent and all estimators (`--mode rl` = NP-RL, `grpo`, `rloo`, `bstd` = REINFORCE++, `cgrpo`, `exact`, `a2c`, `ppo`), plus the supervised plug-in baselines (`sup_np`, `sup_np2`) |
| `src/rl/theory_enum.py` | Exact enumeration of the expected updates (Proposition 1 of the report) |
| `src/rl/rl_train.py` | RL fine-tuning of the generator (LLaVA-Med / MedAlign) with LoRA: `--adv_norm std` = GRPO, `const` = no division, `cgrpo` |
| `src/rl/report_reward.py` | CheXbert-based NP reward for generated reports |
| `src/rl/nested_val.py`, `src/rl/gate_crossfit.py` | Nested validation and cross-fitted NP umbrella calibration |
| `src/rl/realize.py` | Editing MedAlign's draft reports with the decisions |
| `src/rl/boot.py` | Paired bootstrap confidence intervals |
| `src/rl/diag_*.py`, `src/rl/fail_analysis.py` | Diagnostics (decision thresholds, Cohen's κ against posterior rules, update shares) |
| `src/pilot/` | Shared model back-end (LLaVA-Med / HuatuoGPT-Vision loading, decoding, SFT/LoRA, MedAlign alignment layer) |
| `prereg/` | Preregistration of the estimator study (hypotheses H1–H5, amendment, analysis script) |
| `figures/` | Scripts that draw the report's figures and check every plotted/quoted number against the result files |

## Running

The code was run on a GPU cluster; absolute paths such as `/mnt/afs/...` in the scripts point to that cluster's
storage and must be changed to your own data and model locations.

```bash
# decision layer, one seed, alpha = 0.15 (NP-RL); swap --mode for grpo / rloo / exact / a2c / ppo / bstd / cgrpo
python src/rl/arb_rl.py --mode rl --alpha 0.15 --seed 0
# exact enumeration check of the proposition
python src/rl/theory_enum.py
# generator RL with LoRA on top of a MedAlign checkpoint (GRPO vs. no division)
python src/rl/rl_train.py --task report --credit seq --adv_norm std   ...
python src/rl/rl_train.py --task report --credit seq --adv_norm const ...
```

Run `python <script> --help` for all options.

## Data

No data are included. IU-Xray (Open-I) must be downloaded separately; MIMIC-CXR is credentialed data and must be
obtained from PhysioNet under its data use agreement. Model weights (LLaVA-Med-1.5, HuatuoGPT-Vision-7B,
UniMed-CLIP, CheXbert) come from their original releases.

## License

MIT, see [LICENSE](LICENSE). Third-party components keep their own licences (see Acknowledgements).

## Acknowledgements

MedAlign (Chang et al., AAAI 2026) for the base method and recipe. `src/rl/eval_metrics/glossary.py` is the answer
normalisation table of the standard VQA / LLaVA-Med evaluation code.
