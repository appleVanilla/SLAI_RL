# Preregistration: is the NP-reward + umbrella-gate framework estimator-agnostic?

Frozen on 2026-12-05 by a timestamped commit to the paper repository. This happens **before** any of the runs below has
been evaluated on the test split or in the nested design:
- the new A2C and PPO estimators;
- batch-standardised advantages (`bstd`) on the `pc` inputs;
- the `pc`-input reruns of RLOO, the exact gradient, GRPO and C-GRPO.

The A2C and PPO code was smoke-tested once on a training-split holdout (`ARB_VAL=0`, seed 0, alpha 0.15). That run
only checked that the code runs; no setting was changed after it.

## Disclosures carried over
These were chosen earlier, with test results in view, as the paper already states: the budget alpha = 0.15 for the
report-level evaluation, the realiser (v2, repair 2), the false-positive price nu = 0.05, and the training settings of
the decision layer. They are reused unchanged here.

## Framework and estimators
- **Framework (fixed):**
  - the NP Lagrangian reward R = sens - nu * FP - lambda * 1[alarm on a normal study], with dual ascent on the
    deterministic batch FA;
  - the decision layer `Arbiter(h = 32, inputs = 'pc')`;
  - the NP-umbrella gate (delta = 0.05) calibrated on deployment-distribution normals;
  - the LVLM realiser.
- **The estimator is the only thing that changes.** Shared settings: G = 16 samples per study, batch 64, 20 epochs,
  Adam lr 3e-3, initial logit -2, lambda0 = 0.5, dual step 0.05, lambda_max = 5.
- **Class U (unbiased, fixed scale):**
  - `rl`: per-finding counterfactual credit ("NP-RL"; existing runs `g_inpc_*`);
  - `rloo`: leave-one-out baseline;
  - `exact`: analytic gradient of the expected label-space reward;
  - `a2c`: learned critic V(s; lambda), advantage r - V, no normalisation.
- **Class B (one normalising scale per minibatch):**
  - `ppo`: critic baseline, minibatch advantage normalisation, clip 0.2, 4 epochs per batch;
  - `bstd`: group-mean baseline divided by one batch-level std (REINFORCE++-style).
  - Within a batch both have the class-U direction.
- **Group-standardised family:**
  - `grpo`: per-group std;
  - `cgrpo`: per-component per-group std, with nu = 0.2 as in the paper.
- **A priori A2C/PPO settings:** critic width 64, critic lr 3e-3, PPO epochs 4, clip 0.2, no entropy bonus.
  Dr. GRPO (group-mean baseline without the std) equals RLOO up to the factor (G-1)/G here, so it is not run
  separately.
- **Reference (no RL):** the coupled two-threshold plug-in on `pc` (`g_np2pc_n0.05_*`, existing).

## Hypotheses and decision rule
Seeds 0-9 on the label-space test split; alpha in {0.10, 0.15, 0.20}.

- **H1, budget tracking (no gate).**
  - For every E in U and B: mean test FA(alpha = 0.20) - FA(alpha = 0.10) >= 5 points.
  - Prediction for GRPO: |difference| <= 2 points.
- **H2, operating-point equivalence with the plug-in (no gate).**
  - For every E in U and B and each alpha, the 90% Welch t-interval of mean test macro-F1(E) - mean macro-F1(plug-in)
    lies inside [-1.5, +1.5]. This is TOST at the 5% level.
  - The claim needs all 18 tests (6 estimators x 3 alpha) to pass. It is an intersection-union test, so no multiplicity
    correction applies.
  - Prediction for C-GRPO: fails, below the plug-in by more than 1.5 points.
- **H3, gate under nested validation.** This uses the `nested_umbrella.py` design: 2 folds x 3 seeds x 5 calibration
  splits. For every E in U and B and each alpha:
  - the mean gated evaluation FA is <= 100 * alpha;
  - the share of runs with evaluation FA > alpha is <= 20%. The gate bounds the population FA at delta = 0.05; the
    evaluation-half empirical FA adds sampling noise, and earlier runs gave 9-14%.
- **H4, realised reports with the gate (alpha = 0.15).**
  - Design: 3 seeds x 50 halvings, two-level paired bootstrap, B = 2000, as in `gate_reports.py`.
  - Endpoint: for every E in {rl, rloo, exact, a2c, ppo}, the 95% lower bound of MF1-14(E + gate) - MedAlign is > 0,
    and so is that of abnormal sensitivity - MedAlign.
  - Pairwise differences between these estimators are reported descriptively, with no equivalence claim at report
    level.
- **H5, fixed multiplier (seeds 0-2).**
  - Runs: lambda in {0.1, 1, 5}, no dual ascent, nu = 0.05, `pc`.
  - For RLOO, A2C, PPO and bstd: test FA(lambda = 0.1) - FA(lambda = 5) >= 20 points.
  - Prediction for GRPO: <= 3 points.

**Decision rule.**
- The paper may call the framework *estimator-agnostic within unbiased-scale estimators* only if H1, H2 and H3 hold for
  every estimator in U and B, H4 for all five realised estimators, and H5 for the four listed.
- If any of these fails, the claim is narrowed to the estimators that pass, and the failure is reported.
- The GRPO-family predictions are reported whichever way they come out.

## Analysis code
`src/rl/prereg_eval.py` (committed with this file) computes H1-H5 from:
- `runs/rl/arb/arb_<tag>.json`;
- `runs/rl/arb/nested_umbrella_est.json`;
- `runs/rl/arb/gate_reports_est_a0.15.json`.

Run tags: `g_<est>pc_a<alpha>_s<seed>`; `g_fix_<est>pc_l<lambda>_s<seed>`.
