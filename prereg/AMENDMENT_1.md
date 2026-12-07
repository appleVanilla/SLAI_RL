# Amendment 1 to PREREG_ESTIMATORS.md: second realiser and second evidence model

Frozen on 2026-12-05 by a commit to the paper repository, before either analysis below has been run. The estimator
grid of the main preregistration was running when this was written. None of its results had been read, apart from the
progress counter.

Purpose: test whether the conclusions depend on one LVLM or one evidence model. All settings are those of the main
preregistration unless stated.

## A1: second LVLM realiser (HuatuoGPT-Vision-7B + MedAlign)
**Design.**
- Use the alpha = 0.15 decision layers, seeds 0-2, of the five realised estimators: rl, rloo, exact, a2c, ppo.
- Realise them with the realiser v2 using HuatuoGPT-Vision + MedAlign drafts and its 16 samples (`REAL_EXT=huatuo`,
  the existing `gen_huatuo_*` files). The decisions are unchanged, because `pc` does not read reader 1.
- Evaluate on the ungated full test set (590 studies, official CheXbert): `boot.py --seed_boot 1`, B = 2000, base =
  the Huatuo-MedAlign greedy draft.

**Endpoint.** For each of the five estimators, the 95% lower bound of MF1-14 - draft is > 0, and so is that of
abnormal sensitivity - draft.

**Pairwise.** Estimator differences are descriptive.

## A2: second evidence model (general-domain CLIP)
**Design.**
- Replace the UniMed-CLIP features of the evidence probe with mean-pooled last-block patch features of the LLaVA-Med
  v1.5 vision tower (CLIP ViT-L/14-336; general domain, frozen in the LVLM).
- Keep the protocol identical:
  - standardised features;
  - one linear probe per finding;
  - probes cross-fitted on the two training folds, plus a full-train probe for test;
  - the same `prep` / `prep_ctx` pipeline, with the feature file suffix `_llv`.
- Only the encoder changes. The decision layers use `pc` inputs from this probe.
- Run the same grid: rl, rloo, exact, a2c, ppo, bstd, grpo, cgrpo and the plug-in; alpha in {0.10, 0.15, 0.20};
  seeds 0-9.

**Endpoints.**
- H1 and H2 of the main preregistration on this testbed, with the same margins (5-point FA rise; equivalence with the
  plug-in within ±1.5 macro-F1, TOST).
- The GRPO prediction is the same (FA flat in alpha).
- Report the probe's held-out AUROC. No absolute-performance claim is made for this testbed.

## Decision rule
- "Generally effective across models" is claimed only if A1 holds for all five estimators and A2's H1 and H2 hold for
  every estimator in U and B.
- Otherwise the claim is narrowed to what passes, and the failure is reported.
- A third benchmark (e.g. MIMIC-CXR) is not covered by this amendment. It needs the data owner's release, and its
  protocol will be preregistered separately before any run.
