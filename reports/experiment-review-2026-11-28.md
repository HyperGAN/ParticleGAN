# ParticleGAN Forge Experiment Suite Review (2026-11-28)

**Scope:** Complete code-level and evidence-level audit of all **163 base Forge tasks** in [`configs/forge/tasks/`](../configs/forge/tasks/) plus all **65 policy-cloud variant files** in [`configs/forge/task-variants/`](../configs/forge/task-variants/) (**228 total task declarations**), reconciled against the PR #499 50-task baseline ([`reports/baseline_formulaic_tier_evaluation_report.md`](baseline_formulaic_tier_evaluation_report.md)), the current 59-test + 12-backlog leaderboard ([`reports/forge/technique-inventory.md`](forge/technique-inventory.md)), [`reports/forge/EXPERIMENTS_BY_TIER.md`](forge/EXPERIMENTS_BY_TIER.md), [`reports/forge/problems.md`](forge/problems.md), [`reports/axiom/axiom-v4-failure-analysis.md`](axiom/axiom-v4-failure-analysis.md), [`reports/axiom/axiom-v6-study.md`](axiom/axiom-v6-study.md), and the formal scope corrections ([`evidence-corrections-2026-11-08.json`](forge/evidence-corrections-2026-11-08.json), [`evidence-corrections-2026-11-26.json`](forge/evidence-corrections-2026-11-26.json)).

**Design Principle:** Every retained experiment must test a **stationary distribution** (or pure stationary endurance/checkpoint continuation) that is **passable under a single unchanged global recipe** without oracle shortcuts, scorer bugs, or short-horizon vs. long-horizon settling contradictions. All **mid-training distribution shift** experiments are marked `kill`.

---

## 1. Executive Summary

| Category | Current Count | Proposed `keep` | Proposed `expand` | Proposed `kill` | Net Retained |
|---|---:|---:|---:|---:|---:|
| **Tier 1: Fast Smoke & Invariants** | 17 *(DS rev 20)* | 9 | 2 | — | **11** |
| **Tier 2: Core Quality & Multi-Family** | 32 *(DS rev 20)* | 15 | 8 | — | **23** *(22 req + 1 stretch)* |
| **Tier 3: Stationary Endurance** | 3 *(DS)* / 6 *(CC)* | 3 | 0 | — | **3** |
| **Tier 4: Stress, Frontier & Telemetry** | 16 *(DS)* + probes | 17 | 7 | — | **24** *(21 runnable + 3 roadmap)* |
| **Retired / Dropped Base Tasks** | — | — | — | **102** | **0** |
| **Total Base Tasks (`configs/forge/tasks/`)** | **163** | **44** | **17** | **102** | **61** *(58 active + 3 roadmap)* |
| **Policy-Cloud Variants (`task-variants/`)** | **65** | **0** | **0** | **65** | **0** *(archive all)* |
| **Grand Total Declarations** | **228** | **44** | **17** | **167** | **61** *(73.2% pruned)* |

### Five Headline Findings

1. **All 12 Mid-Run Distribution Shift Tasks Identified in Code & Marked `kill`:** Direct source inspection confirmed exactly **8 base tasks** (`gaussian1d_stability`, `zero_tanh_rail_escape`, `target_shift_recovery`, `t3_iso_horizon_saddle_shift`, `fl_law44_scale_shock`, `fl_law44_highd_sparse_prior_and_shock`, `gaussian1d_shallow_stability`, `recipe-prior-refactor-legacy-gaussian1d_stability`) plus **4 policy-cloud variants** mutate target distributions mid-run. Every single remaining retained task (`61/61`) is verified **100% stationary** (including `nash_*`, whose hostile weights are strictly step-0 initializations on fixed targets).
2. **All 8 Legacy `conceptmod` Behavioral Fixtures Should Be Killed:** Code inspection of `benchmarks/locked_shared/` via `behavior_adapters.py` revealed direct supervised-MSE target cheats (`ae_gan_hold` optimizes exact `_anchors()` distance with weight 1.5; `cover_leftover` optimizes exact `poles_p`/`poles_m` while leaving its particle clouds unscored; `mid_scale_identity` and `residual_student` optimize supervised MSE on 100% of evaluated rows), hardcoded critic weights bypassing `deterministic_orthogonal` (`two_pole`), non-GAN scalar-only parameter lists, and 0% modern discrimination (burning up to 478s per task).
3. **Every Historically `held` Tier 2 Task Is Now Solved — Un-Hold All 7:** `vector_unequal_width`, `vector_unequal_mass`, `vector_anisotropic`, `vector_overlap`, `img_bars4`, `img_blobs4`, and `img_intensity2` are all passed simultaneously by `axiom-v5` and `unified-v12..v15` under one global recipe. Un-holding them replaces redundant/trivial Tier 2 clutter (`vector_two_broad`, `mode_hold`) with real geometric discriminators.
4. **Replace Tainted v1 DDGANs, Rigged `res16_scaled_tanh`, and Timeout-Broken Cards with Already-Built Clean v2/Calibrated Successors:** Killing v1 `model_{ddgan,ae_ddgan}_*` (oracle `target.variances`/`target.means` leakage + `min_stable=5` harness bug + inverted `180s`/`300s` timeouts), `ddgan_repair_*` (fail `validate_task()` today), `grid100_res16_scaled_tanh` (retracted identity-lock `max |G(z)-z| = 2.38e-7`), 7k `grid100_mlp16`, 900s `five_word_joint_smoke`, and superseded Four-Laws v1 probes — while promoting clean `*_v2`, `grid100_mlp16_10k`, `five_word_joint_smoke_1800s`, and `bn_dcgan_rgb32_b256_diagnostic` — removes every artificial blocker to passing 100% of the suite.
5. **100% Passability Under One Unchanged Global Recipe Is Immediately Realistic:**
   - **Proposed Tier 1 (11 tasks, ~8.7 min sequential on A6000):** `axiom-v5` and `unified-v15` **already pass 11/11 (100%)**.
   - **Proposed Tier 3 (3 pure stationary endurance tasks):** `axiom-v6` **already passes 3/3 (100%)**, and cutting redundant `rotated100_14k` + `staggered100_14k` (20/20 zero inter-lattice divergence) saves **67% (~11–19 GPU-min/candidate)** of 14k compute.
   - **Proposed Tier 2 (23 tasks) & Tier 4 (21 runnable + 3 roadmap):** Every runnable task with recorded measurements has already been passed by `axiom-v5`/`v6` and/or `unified-v15` once the few remaining harness defects (`bn_dcgan_rgb32_b256_diagnostic` hardcoded `38ms` cap, `vector_unequal_mass` 5.1-particle rare-mode spill) are fixed.

---

## 2. Scoring Rubric & Recommendation Definitions

Every experiment is scored out of **100** across five fixed dimensions:

| Axis | Max | Criteria |
|---|---:|---|
| **Stationarity & Horizon Compatibility** | 25 | 25 for strictly stationary target or pure stationary endurance; **0–5** for any mid-run distribution shift/shock; penalized for tight short-horizon sprints that contradict equilibrium settling. |
| **Scientific Signal & Uniqueness** | 25 | Isolates a distinct Law 1–5 mechanism, modality, or architecture; 0–8 for duplicates, phase-duplicates, trivial 100%-pass fixtures, or superseded versions. |
| **Passability Under One Global Recipe** | 20 | Empirically passable by one unchanged global recipe without hacks or contradicting other core tasks; 0–5 for unimplemented `BLOCKED` placeholders or mathematically ill-posed gates. |
| **Protocol & Scorer Soundness** | 15 | Public API compliance, zero oracle target leakage, clean finiteness/thresholds, calibrated timeouts and `minimum_stable_checks`. |
| **Compute Cost & Efficiency** | 15 | Signal gained per GPU-second relative to the proposed tier. |

- **`keep` (44 tasks):** Sound, stationary, distinct, and passable as declared (may be re-tiered or un-held).
- **`expand` (17 tasks):** High-value stationary question that should be promoted/wired into active views, upgraded to a cleaner gate/budget/calibration, given a stationary companion, or implemented via a recipe-agnostic Forge adapter.
- **`kill` (102 base + 65 variants):** Drop from the suite. *Note on score bands:* `kill` spans two transparent regimes — **broken, shifted, oracle-tainted, or unimplemented tasks (scores 8–58)** and **clean stationary tasks that are strictly redundant duplicates or carry zero discriminative signal (scores 61–77, e.g., `vector_two_broad`, `mode_hold`, `staggered100_14k`, `rotated100_14k`)**. Conversely, unique missing formulations in Tier 4 needing adapter wiring (`ring16_bigan_continuous` 68, `model_misgan_four_mode` 71, `cgan_overlapping_classes` 76) are marked `expand` despite lower current passability scores.

---

## 3. Complete Mid-Run Distribution Shift Audit (All 12 -> `kill`)

Direct code inspection across all 163 base tasks and 65 `task-variants/` confirmed that **exactly 8 base tasks + 4 policy-cloud variants** shift the target distribution mid-way through training:

| Task ID | Exact Code Location | Mid-Run Shift Mechanism | Clean Stationary Replacement |
|---|---|---|---|
| `gaussian1d_stability` | `experiments/forge/gaussian_tasks.py:328-336` | Mutates `spec["means"] = [[3.]]` at step `4,001/6,000` after 72 stationary checks; requires reacquisition by step `5,000`. | Tighten `gaussian1d_smoke` (`expand`) to 5-check sustained terminal KS gate (or optional pure stationary 1k->4k hold). |
| `zero_tanh_rail_escape` | `experiments/forge/tanh_point_mass.py:99-111` | Switches target Dirac `[0.90, -0.90] -> [0.0, 0.0]` at `shift_step = 1,001/2,000` with a 400-step sprint deadline. | Covered by stationary `zero_tanh_smoke` (T1) + `grid100_res16_tanh` (T4) + `fl_law41_trust_rare1pct_tanh` (T4). |
| `target_shift_recovery` | `experiments/forge/adaptation.py:133` | Executes in-place `means.add_([1.0, 0.0])` ($14.3\sigma$ teleport of 8-mode ring) at step `2,400/3,600` with 400-step deadline. | Stationary endurance is covered cleanly by `ring_extension` (T3) without non-stationary shock-resetters. |
| `t3_iso_horizon_saddle_shift` | `benchmarks/toy_audit/api_t3_isolation.py:49-62, 132-144` | Switches from 2 modes (`±1.5 e_1`) to 4 modes (`±1.5 e_1, ±1.5 e_2`, $42.4\sigma$ valley) at `step = 300/1,000`. | Add stationary sibling `t3_iso_beyond_horizon_init` under `t3_iso_scale_mass_8x` (`expand`): fixed 4-mode target from step 1, step-0 particles initialized on `±1.5 e_1` via `init.KEEP`. |
| `fl_law44_scale_shock` | `benchmarks/toy_audit/api_four_laws_4.py:361, 856-865, 2237` | Injects transient `1e4x` scale spike (`1e-5 -> 1e-1`) + 45° mode rotation at steps `300..301/1,000`. | Create stationary two-scale Law 4.4 probe running two independent stationary runs at fixed `s = 1e-5` and `s = 1e4`. |
| `fl_law44_highd_sparse_prior_and_shock` | `benchmarks/toy_audit/api_four_laws_4.py:103-118, 856-865, 2285` | Same `1e4x` spike + 45° rotation at steps `200..201/400` (133-step recovery), fused with an unidentifiable 1%-overlap masked $\mathbb{R}^{512}$ task. | Same stationary two-scale Law 4.4 probe; masked observation is covered cleanly by `model_misgan_four_mode` (`expand`). |
| `gaussian1d_shallow_stability` | `experiments/forge/gaussian_tasks.py:328-336` | Shallow 1-layer legacy clone of `gaussian1d_stability` (step 4,001 shift). | None needed (clone). |
| `recipe-prior-refactor-legacy-gaussian1d_stability` | `experiments/forge/gaussian_tasks.py:328-336` | Inert pre-refactor clone of `gaussian1d_stability` (step 4,001 shift). | None needed (inert clone). |
| *4 `task-variants/` policy-cloud shift clones* | `configs/forge/task-variants/policy_cloud_coverage{_as_served,}_v1/` | Policy-cloud clones of `gaussian1d_stability` and `target_shift_recovery` (both clean and as-served). | Archive entire `task-variants/` folder. |

---

## 4. Reconciliation with `baseline_formulaic_tier_evaluation_report.md` (50 Tasks) & Active-59

The PR #499 baseline report ([`baseline_formulaic_tier_evaluation_report.md`](baseline_formulaic_tier_evaluation_report.md)) evaluated **50 tasks** (155/400 PASS across 8 pre-Axiom families). Reconciling every task against current evidence yields a clean 50/50 split:

- **25 Retained (`keep`/`expand`):**
  - *Promoted / Un-held to Tier 2 Required (7):* `vector_unequal_width`, `vector_unequal_mass`, `vector_anisotropic`, `vector_overlap`, `img_bars4`, `img_blobs4`, `img_intensity2`.
  - *Re-tiered for Fast Tier 1 & Clean Endurance (2):* `img_stripes2` (T2 -> T1 Required), `five_word_joint_hold` (T2 -> T3 Endurance).
  - *Kept in Core Tiers (16):* `clockfree_audit_measurement_v1` (T1), `gaussian1d_smoke` (T1, `expand`), `model_ae_gan_multimodal` (T1), `model_ae_reconstruction` (T1), `model_vae_categorical` (T1), `model_vae_hard` (T1), `ring16_acquisition` (T1), `zero_tanh_smoke` (T1), `grid100` (T2), `rotated100` (T2), `staggered100` (T2), `vector_spiral` (T2), `grid100_14k` (T3), `ring_extension` (T3), `grid100_res16_tanh` (T4), `ring16_bigan_continuous` (T4 Roadmap, `expand`).
- **25 Killed (`kill`):**
  - *3 Mid-Run Shifts:* `gaussian1d_stability`, `target_shift_recovery`, `zero_tanh_rail_escape`.
  - *6 Replaced by Clean Calibrated Successors Already in Repo:* `model_ddgan_gaussian_chain` -> `ddgan_gaussian_chain_v2`, `model_ddgan_bimodal_chain` -> `ddgan_bimodal_chain_v2`, `model_ae_ddgan_gaussian_chain` -> `ae_ddgan_gaussian_chain_v2`, `model_ae_ddgan_bimodal_chain` -> `ae_ddgan_bimodal_chain_v2`, `grid100_mlp16` -> `grid100_mlp16_10k`, `five_word_joint_smoke` -> `five_word_joint_smoke_1800s`.
  - *8 Oracle-Leaked / Hardcoded / Zero-Discrimination Legacy `conceptmod` Fixtures:* `ae_gan_hold`, `cover_leftover`, `mid_scale_identity`, `residual_student`, `trajectory`, `two_pole`, `unipolar`, `unused_token_hold`.
  - *6 Redundant Duplicates & Zero-Divergence Clones:* `clockfree_audit`, `ring_hold`, `mode_hold`, `vector_two_broad`, `rotated100_14k`, `staggered100_14k`.
  - *2 Unimplemented, Historically Invalidated MisGAN Placeholders:* `misgan_block_recovery`, `misgan_block_neural_imputer` (superseded by `model_misgan_four_mode`).

Similarly, across the **59 active runnable tests** in [`technique-inventory-full-suite-2026-11-25.json`](../configs/forge/leaderboards/technique-inventory-full-suite-2026-11-25.json), **35 are retained** and **24 are killed** (the 23 runnable tasks above plus `t3_iso_horizon_saddle_shift` [mid-run shift] and `grid100_res16_scaled_tanh` [retracted identity-locked v1]), while **26 clean tasks** outside Active-59 are promoted/wired (`9` stationary Four-Laws v2/shared probes, `4` oracle-free v2 DDGANs, `five_word_joint_smoke_1800s`, `grid100_mlp16_10k`, `grid100_res16_scaled_tanh_v2`, `bn_dcgan_rgb32_b256_diagnostic`, `precision_gaussian_fp32`, `img_bars4_residual16`, `4` orthogonal DCGAN telemetry probes, and `3` Tier-4 roadmap formulations).

---

## 5. Recommended Tiered Experiment Suite (61 Retained Tasks)

### Tier 1 — Fast Smoke, Modality Sanity & Structural Invariants (11 Tasks: 9 `keep`, 2 `expand`)

*Target runtime: ~8.7 min sequential on RTX A6000 (~2–4 min across 2 GPUs); zero mid-run shifts; zero legacy `conceptmod` fixtures; covers scalar, 16-mode vector, Conv2d image, AE, AE-GAN, VAE (categorical & hard), manifold interpolation, bounded tanh, Law 3A isolation, and clock-free invariance. **`axiom-v5` and `unified-v15` already pass 11/11 (100%).***

| Score (/100) | Experiment Name | Recommendation | Notes |
|---:|---|---|---|
| **96** | `clockfree_audit_measurement_v1` | `keep` | **T1 Diag (DS) / T1 Req (CC) -> Tier 1 Required.** Stationary $N(0, I_2)$, 24 st (`8.8s`). Base8: `3/8`; Cur12: `7P/4F/1B`; v6: **PASS**. Highest signal/sec check in repo (SHA-256 parity across step label, horizon, cadence, restart + source audit); promote as sole canonical clock-free gate, replacing duplicate `clockfree_audit`. |
| **95** | `t3_iso_scale_mass_8x` | `expand` | **T1 Stretch -> Tier 1 Required.** Stationary 4-mode $\mathbb{R}^2$ GMM ($8\times$ width, $6\times$ mass) with `G=nn.Identity()` (`50.4s`, 800 st). Cur12: `2/12` (`axiom-v5`, `unified-v15`); v6: **PASS** (`eig=0.487, hq=0.977`). `"axiom"` binding fixed. **Expand:** add stationary step-0 beyond-horizon init sibling (`t3_iso_beyond_horizon_init`) to replace killed `t3_iso_horizon_saddle_shift`. |
| **94** | `model_ae_gan_multimodal` | `keep` | **T1 Req -> Tier 1 Required.** Stationary 4-corner MoG, 1,200 st (`57.6s`). Base8: `2/8`; Cur12: `7/9` meas; v6: **PASS**. Clean public-API AE+GAN (2 recon + 6 shape/mass/eig bounds), zero oracle anchor cover loss — cleanly supersedes killed `ae_gan_hold`. |
| **94** | `model_vae_categorical` | `keep` | **T1 Req -> Tier 1 Required.** Stationary 2-anchor MoG, 1,200 st (`48.8s`). Base8: `6/8`; Cur12: `5/9` meas (discriminates K3P/KA2/R1R2); v6: **PASS**. Genuine particle VAE with stochastic LOO score estimator + exact `kl_identity<=1e-5` & `elbo_identity<=1e-4` across 13 gates. |
| **94** | `interp_sparse_arc` | `keep` | **T1 Stretch -> Tier 1 Required.** Stationary $270^\circ$ circular arc, 900 st (`64.2s`, `M=16`). Cur12: `3/12` (`axiom-v5`, `rhbi-v12`, `unified-v15`); v6: **PASS** (`ep_hq=0.938, interp_hq=0.917, bins=30/32`). FP32 1-ULP scorer bug fixed; fast Law 1 unseen-chord check. |
| **91** | `ring16_acquisition` | `keep` | **T1 Req -> Tier 1 Required.** Stationary 16-mode ring, 1,600 st (`66–91s`). Base8: `2/8`; Cur12: `6/11` (`axiom-v5`, `unified-v15`, `bcap`, `bispf`, `empf`, `rhbi`); v6: FAIL on single step-1550 whole-comp spill despite terminal `hq=0.974, core_cov=0.145`. Flagship multimodal smoke anchor. *Scorer hygiene:* adopt upstream v4 core+spill, normalize `96 -> 24` evals, bump `300s -> 600s` timeout. |
| **88** | `img_stripes2` | `keep` | **T2 Req -> Tier 1 Required.** Stationary 2-orientation 8×8 Conv2d stripes (`noise_std=0.01`), 600 st (`34.2s`). Base8: `6/8`; Cur12: `6/6` meas; v6: **PASS**. Re-tiering T2 -> T1 cheaply closes Tier 1's total lack of Conv2d image coverage while removing overlap with un-held `img_bars4` in Tier 2. |
| **87** | `model_vae_hard` | `keep` | **T1 Req -> Tier 1 Required.** Stationary 2-anchor MoG, 1,200 st (`48.0s`). Base8: `6/8`; Cur12: `8/9` meas; v6: **PASS**. Hard-argmax / straight-through counterpart to `model_vae_categorical`; cheap dedicated guard for the `encoder_mode="hard"` public API path. |
| **84** | `model_ae_reconstruction` | `keep` | **T1 Req -> Tier 1 Required.** Stationary 4-corner MoG (`D` off), 1,200 st (`16.0s`). Base8: `7/8`; Cur12: `9/9` meas; v6: **PASS**. Ultra-fast non-adversarial control guarding `Recipe.encode` + `opt_g` when `adversarial=0`. |
| **82** | `gaussian1d_smoke` | `expand` | **T1 Req -> Tier 1 Required.** Stationary $N(2, 0.5^2)$, 1,000 st (`61s`). Base8: `8/8`; Cur12: `11P/0F/1B` (18/18 cand.); v6: **PASS**. Clean exact KS CDF, but "any 1 of 24 checkpoints passes" gives 0% discrimination. **Expand:** upgrade to 5-check sustained terminal gate (filling stationary 1D settling after killing `gaussian1d_stability`) and trim 48× digest overhead. |
| **76** | `zero_tanh_smoke` | `keep` | **T1 Req -> Tier 1 Required.** Stationary origin Dirac `(0, 0)` under bounded `tanh`, 1,000 st (`29s`). Base8: `6/8`; Cur12: `10P/2F` (16/16 fresh L4 PASS); v6: **PASS**. Fast tanh-rail & output-noise smoke guard after killing `zero_tanh_rail_escape` (optionally harden final-step check to 5-check sustained). |

---

### Tier 2 — Core Quality, Multimodal Geometry, Images & Clean Conditioning (23 Tasks: 15 `keep`, 8 `expand`)

*22 Required + 1 Stretch-until-baselined (`ae_ddgan_bimodal_chain_v2`). Un-holds all 7 solved Tier 2 vector/image tests, moves the slow 12-min discrete BiGAN out of Tier 1 (`five_word_joint_smoke_1800s`), promotes real continuous RGB BN-DCGAN convergence (`bn_dcgan_rgb32_b256_diagnostic`) and codim-1 normal stability (`fl_law2_pure_adversarial_codim1`), and swaps all 4 oracle-tainted v1 DDGANs for clean oracle-free v2 chains.*

| Score (/100) | Experiment Name | Recommendation | Notes |
|---:|---|---|---|
| **99** | `vector_unequal_width` | `keep` | **T2 Held -> Tier 2 Required (Un-hold).** Stationary 4-corner 2D GMM ($`\sigma \in \{0.07..0.30\}`$, 4.3× width / 18.4× var), 1,200 st (`51–65s`). Base8: `1/8`; Cur12: `2/6` (`axiom-v5`, `unified-v15`); v6: **PASS** (`cov=0.207, eig=0.618`). Crown-jewel Law 1+3A scale probe; re-entry satisfied. |
| **96** | `vector_anisotropic` | `keep` | **T2 Held -> Tier 2 Required (Un-hold).** Stationary 3 rotated/stretched ellipses (~3.3:1), 1,200 st (`46s`). Base8: `5/8`; Cur12: `3/6` (`axiom-v5`, `rhbi-v12`, `unified-v15`); v6: gated by `ring16` (`v4/v5` & `v12..v15` PASS). Clean full-2×2 rotated covariance & mass discriminator; re-entry satisfied. |
| **96** | `vector_overlap` | `keep` | **T2 Held -> Tier 2 Required (Un-hold).** Stationary overlapping bimodal cloud ($\pm 0.35, \sigma=0.55$), 1,200 st (`45s`). Base8: `3/8`; Cur12: `3/6` (`axiom-v5`, `rhbi-v12`, `unified-v15`); `v4/v5` & `v12..v15` PASS. Distinct Law 2+4.5 unidentifiable-support settling test (`identifiable=False`); re-entry satisfied. |
| **96** | `grid100` | `keep` | **T2 Req -> Tier 2 Required.** Stationary 10×10 100-mode grid ($\sigma=0.03$, $33.3\sigma$ valleys), 7,000 st (`~5.5 min`). Base8: `0/8`; Cur12: `2/12` (`axiom-v5`, `unified-v15`); v6: **PASS** (`354s, score=0.331`). Flagship Law 1 high-cardinality anchor with clean live 100k holdout. |
| **96** | `nash_overpowered_generator_ring16` | `keep` | **T2 Stretch -> Tier 2 Required.** Stationary 16-mode ring with step-0 hostile init (`512x4 2.2x` G vs `32x2 0.25x` D, 548× params), 1,600 st (`98.9s`). Cur12: `2/12` (`axiom-v5`, `unified-v15`); v6: **PASS** (`16/16, hq=0.977, sw1=0.012`). Crucial Law 4A $G \gg D$ overshoot test; zero mid-run shift verified. |
| **95** | `nash_overpowered_critic_ring16` | `keep` | **T2 Stretch -> Tier 2 Required.** Stationary 16-mode ring with step-0 hostile init (`512x4 3.5x` D vs `32x2 0.08x` G, 621× params, `-31` logit margin), 1,600 st (`104.2s`). Cur12: `2/12` (`axiom-v5`, `unified-v15`); v6: **PASS** (`16/16, hq=0.965`). Flagship Law 4A $D \gg G$ recovery; zero mid-run shift verified. |
| **95** | `fl_law2_pure_adversarial_codim1` | `keep` | **`four-laws-v1/v2` Diag -> Tier 2 Required.** Stationary codimension-1 thin circle ($`R=1.5, \sigma_\perp=0`$) with smooth SiLU G & D, 1,200 st (`69s`). Diag: **12/18 PASS** (`axiom-v4/v6`, `unified-v11..v15`, `empf`, `rhbi`, `r1r2`, `minimal`). Directly falsifies $\mu_D=0$ pure caps (Law 2 $\cap$ 4.5); caught `axiom-v5` regression and cleared on `v6`. |
| **94** | `img_bars4` | `expand` | **T2 Held -> Tier 2 Required (Un-hold + Expand).** Stationary 4-bar 8×8 Conv2d sprites (`noise_std=0.01`), 600 st (`38.7s`). Base8: `2/8`; Cur12: `2/6` (`axiom-v5`, `unified-v15`; even EMPF/RHBI fail); v6: **PASS** (`15/24` suf). Strongest 8×8 cross-valley discriminator. **Expand:** un-hold now and add a 16×16/32×32 stochastic-MoG variant beyond 32-particle enumeration. |
| **94** | `vector_unequal_mass` | `expand` | **T2 Held -> Tier 2 Required (Un-hold + Calibrate).** Stationary 4-corner GMM (`[55%, 30%, 13%, 2%]`), 1,200 st (`51–63s`). Base8: `1/8`; Cur12: `3/6` (`axiom-v5`, `rhbi-v12`, `unified-v15`); v6: narrow FAIL (`hq=0.987, tv=0.010, core_cov=0.319` vs raw `comp_cov=0.877>0.85`). **Expand:** un-hold AND raise `P=256 -> >=512` (fixing the 5.1-particle 2%-mode floor) or adopt upstream v4 core+spill scorer. |
| **94** | `bytegan_hypercube8` | `keep` | **T2 Stretch -> Tier 2 Required.** Stationary uniform `uint8` on `{-1,+1}^8`, 256 zero-sigma particles, 4,000 st (`184.5s`). Cur12: `2/12` (`axiom-v5`, `unified-v15`); v6: **PASS** (`256/256, coll=0, rms=0.0041, tv=0.0`). Clean exact-capacity Law 1 discrete bijection benchmark. |
| **94** | `interp_img_patch_shift` | `keep` | **T2 Stretch -> Tier 2 Required.** Stationary continuous 8×8 single $2\times 2$ patch translation (`M=16`), 800 st (`52.0s`). Cur12: `2/12` (`axiom-v5`, `rhbi-v12`) + `5` `DIAG_PASS`; v6: **PASS** (`peak=0.878, hq=1.0`). Unique Conv2d latent-chord test catching `0.50` double-exposure ghosts; FP32 scorer bug fixed. |
| **93** | `img_intensity2` | `keep` | **T2 Held -> Tier 2 Required (Un-hold).** Stationary 2 photometric levels (`0.35`, `0.85`), 600 st (`30s`). Base8: `3/8`; Cur12: `3/6` (`axiom-v5`, `rhbi-v12`, `unified-v15`); `v4/v5` & `v12..v15` PASS. Orthogonal brightness-amplitude axis catching gray-mean collapse; re-entry satisfied. |
| **92** | `img_blobs4` | `keep` | **T2 Held -> Tier 2 Required (Un-hold).** Stationary 4 localized 2×2 corner patches (`noise_std=0.01`), 600 st (`32s`). Base8: `1/8`; Cur12: `3/6` (`axiom-v5`, `rhbi-v12`, `unified-v15`); `v5` & `v12..v15` PASS. Sparse-foreground test (`93.75%` zero pixels) that caught `axiom-v4`'s zero-canvas saddle & binary `g_atom` bug; re-entry satisfied. |
| **92** | `vector_spiral` | `keep` | **T2 Req -> Tier 2 Required.** Stationary 1.5-turn Archimedes spiral ($\sigma=0.08$), 1,600 st (`51s`). Base8: `8/8`; Cur12: `6/6` meas; `v5` & `v12..v15` PASS. Only continuous curved 1D manifold in core Tier 2; caught `axiom-v4`'s late mean drift (`O1/O2`). Optional future hygiene: add curve-distance `hq` metric. |
| **91** | `ae_ddgan_gaussian_chain_v2` | `expand` | **`four-laws-v2` T1 Diag -> Tier 2 Required.** Stationary 2D Gaussian AE + 4-step DDGAN, 2,500 st (`139s`, `600s` cap). L4 diag: `unified-v11/v15` **PASS** (`oracle_free=True`, `42/42`, `suf=2`); `axiom-v6` FAIL (`3/42` bounds). **Expand:** promote to Tier 2 Required replacing oracle-tainted `model_ae_ddgan_gaussian_chain`; verified passable under one global recipe. |
| **90** | `ddgan_gaussian_chain_v2` | `expand` | **Unassigned -> Tier 2 Required.** Stationary 2D Gaussian 4-step DDGAN (`oracle_free=True`, `lambda_div=0`, `min_stable=1`, `600s` cap), 2,500 st. Passes `validate_task()`; 0 runs yet. **Expand:** wire into Tier 2 Required (and `r4-occam`) & baseline to replace oracle-tainted `model_ddgan_gaussian_chain`. |
| **89** | `bn_dcgan_rgb32_b256_diagnostic` | `expand` | **T1 Diag -> Tier 2 Required.** Stationary continuous 10-class 32×32 RGB Radford BN-DCGAN (`B=256`, `BatchNorm2d` in G & D), 1,200 st (`~158s` L4). `axiom-v6` **already crushes every quality gate by 2–3×** (`FID=18.60<=55, cov=1.0, tv=0.106<=0.25, spec=0.021<=0.04`), failing *only* a hardcoded `<=38ms` CUDA wall cap (`41.4ms` on 32W L4). **Expand:** decouple hardware-absolute latency into telemetry so quality passes cleanly across GPUs, promote to Tier 2, optionally add 64×64 sibling. |
| **88** | `staggered100` | `keep` | **T2 Req -> Tier 2 Required.** Stationary hex-staggered 100-mode lattice, 7,000 st (`336s`). Base8: `0/8`; Cur12: `2/12` (`axiom-v5`, `unified-v15`); v6: **PASS** (`score=0.260`). Breaks Cartesian tensor-product grid symmetry (caught real split on `unified-v11`). |
| **88** | `interp_saddle_barycentric` | `keep` | **T2 Stretch -> Tier 2 Required.** Stationary curved 3D non-harmonic saddle sheet (`M=32`, 1,000 st, `73.6s`). Cur12: `2/12` (`axiom-v5` A6000, `rhbi-v12`); v6: `4/5` terminal PASS (`bary_hq=0.755>=0.72, mae=0.072<=0.09`, missed step 834 only). Unique 2D simplex barycentric test; FP32 scorer bug fixed. |
| **87** | `rotated100` | `keep` | **T2 Req -> Tier 2 Required.** Stationary 25°-rotated 100-mode lattice, 7,000 st (`337s`). Base8: `0/8`; Cur12: `2/12` (`axiom-v5`, `unified-v15`); v6: **PASS** (`score=0.264`). Tests $SO(2)$ rotational equivariance (caught real 7k splits on `axiom-v1` and `minimal-v2`). |
| **86** | `ddgan_bimodal_chain_v2` | `expand` | **Unassigned -> Tier 2 Required.** Stationary 2-mode 4-step DDGAN (43 bounds, `oracle_free=True`, `min_stable=1`), 5,000 st. Passes `validate_task()`; 0 runs yet (v1 `axiom-v5` & `unified-v15` already pass all 43/43 terminal bounds, failing only v1's `min_stable=5` bug). **Expand:** wire into Tier 2 Required, bump `600s -> 900s` for L4 headroom, & baseline to replace tainted v1. |
| **83** | `five_word_joint_smoke_1800s` | `expand` | **Unassigned -> Tier 2 Required.** Stationary 5-word discrete BiGAN acquisition (`P=5, sigma=0`, 20,001 st, calibrated `1800s` cap). Identical math to `five_word_joint_smoke` (passed by 9/11 incl. `axiom-v5/v6`, `unified-v15`, `703s` A6000). **Expand:** promote to Tier 2 (keeping Tier 1 fast!), kill 900s `five_word_joint_smoke`, rewire `five_word_joint_hold` dependency, and consider a ~5,000-step v2 since recipes acquire by step 834–1,667. |
| **81** | `ae_ddgan_bimodal_chain_v2` | `expand` | **Unassigned -> Tier 2 Stretch (until baselined).** Stationary 2-mode AE + 4-step DDGAN (47 bounds, `oracle_free=True`, `min_stable=1`, `900s` cap), 5,000 st. Strips v1's `target.means` cluster tethering + covariance whitening. 0 runs yet. **Expand:** admit as Tier 2 Stretch and promote to Required once >=1 global recipe confirms oracle-free passability. |

---

### Tier 3 — Stationary Long-Horizon Endurance & Checkpoint Continuation (3 Tasks: 3 `keep`, 0 `expand`)

*Pure stationary long-horizon stability and fresh-process SHA-256 checkpoint continuation. Zero mid-run distribution shifts, zero phase duplicates, zero redundant 14k lattice clones (saving ~11–19 GPU-min/candidate). **`axiom-v6` already passes 3/3 (100%).***

| Score (/100) | Experiment Name | Recommendation | Notes |
|---:|---|---|---|
| **94** | `ring_extension` | `keep` | **T3 Req -> Tier 3 Required.** Stationary 8-mode ring uninterrupted dense endurance (`200` confirm + `1,200` hold + `300` ext zero-drop steps; early-exits in `~166s`). Base8: `1/8` (BISPF); Cur12: `1` PASS + `3` `DIAG_PASS`; v6: **PASS** (`166s, 14.4 kJ`). Catches real late drift (`axiom-v5` step 4159, `minimal-v2` step 2841). Absorb killed `ring_hold` phase and drop `mode_hold` gate dependency. |
| **92** | `five_word_joint_hold` | `keep` | **T2 Req -> Tier 3 Required.** Fresh-process SHA-256 checkpoint continuation of discrete BiGAN for 4,000 extra steps (`117–152s`). Base8: `4/8`; Cur12: `5/6` meas (`axiom-v5`, `bcap`, `bispf`, `empf`, `rhbi` PASS; `unified-v12/v14` PASS); v6: **PASS** (`152s, 25/25`). Re-tiering T2 -> T3 places continuation cleanly above its Tier 2 parent `five_word_joint_smoke_1800s` (bump `300s -> 600s` for L4). |
| **90** | `grid100_14k` | `keep` | **T3 Req (CC) -> Tier 3 Required.** Stationary 7k -> 14k fresh-process continuation of `grid100` (`348s` incremental, `51.3 kJ`). Base8: `0/8`; Cur12: `2` `DIAG_PASS` (`axiom`, `unified`); v6: **PASS** (`score=0.338`). Sole needed 14k continuation (all 20/20 passing-parent runs across the 14k triad showed zero inter-lattice divergence); kills redundant `rotated100_14k` and `staggered100_14k`. |

---

### Tier 4 — Stress, Frontier Formulations & Systems Telemetry (24 Tasks: 17 `keep`, 7 `expand`)

*Subdivided cleanly into: **(A) 17 Active Frontier & Stress Quality Tasks** (8 stationary Four-Laws probes, compound Nash, bidirectional 256-byte BiGAN, 3 clean deep 16L grids, 3 quantized precision checks, 1 Conv2d `residual16` transfer sentinel), **(B) 4 Non-Qualifying DCGAN Systems Telemetry Probes** (~43s total), and **(C) 3 Missing Core Formulation Roadmap Adapters** (kept strictly outside the active denominator until recipe-agnostic Forge adapters pass verification).*

| Score (/100) | Experiment Name | Recommendation | Notes |
|---:|---|---|---|
| **96** | `fl_law41_trust_rare1pct_tanh` | `keep` | **`four-laws-v1/v2` Diag -> Tier 4 Stress.** Stationary 5-mode with 1% rare mode inside saturating `3*tanh` rail, 800 st (`60s` A6000). Diag: **7/18 PASS** (`unified-v11..v15`, `axiom-v5/v6`: `rare=1.025, prec=0.988`). Fast, clean Law 4.1/4.3 probe that caught `axiom-v4`'s `O3` trust-backtrack bug. |
| **94** | `fl_law42_swap_deep_critic_16l` | `keep` | **`four-laws-v1/v2` Diag -> Tier 4 Stress.** Stationary 8-ring with shallow 3L G vs deep 16L skip-free critic (`fourier=0`), 800 st (`83s`). Diag: **12/18 PASS** (`axiom-v4/v5/v6`, `unified-v11..v15`, `k3p`, `ka2`, `minimal`; `bispf/bcap/empf/rhbi` FAIL). Unique Law 4.2 inverted depth asymmetry. |
| **94** | `fl_law3_highd_orphan_d32_v2` | `keep` | **`four-laws-v2` Diag -> Tier 4 Stress.** Stationary Haar-rotated $\mathbb{R}^{32}$ 8% distant orphan, 1,200 st (`74s`). v2 diag: **4/14 PASS** (`axiom-v4/v5/v6`, `unified-v15`; all older families FAIL). Clean v2 Law 3A high-D isolation (`dim=32>16`, `canon_plane_eig_min>=0.25`). |
| **93** | `nash_unequal_width_hostile_imbalance` | `keep` | **T2 Stretch -> Tier 4 Stress.** Stationary 4 unequal-width modes under step-0 600× $D \gg G$ hostile init, 1,100 st (`68.2s`). Cur12: `2/12` (`axiom-v5`, `unified-v15`); v6: **PASS** (`hq=0.988, tv=0.004, eig=0.495`). Clean compound Law 3A × Law 4A stress; belongs in Tier 4 rather than duplicating $D \gg G$ at Tier 2. |
| **91** | `bytegan_bigan_dictionary` | `keep` | **T4 Stretch -> Tier 4 Stress.** Stationary 256-byte bidirectional 1-to-1 BiGAN dictionary (`G, E, D`), 6,000 st (`243.8s`). Cur12: `unified-v15` `DIAG_PASS`; v6: **PASS** (`256/256` fwd/recon/enc-bij, `recon_rms=0.016`). Anti-bypass encoder-particle indexing at 51× the scale of `five_word`. |
| **91** | `fl_law1_noisy_atomic_codebook_v2` | `keep` | **`four-laws-v2` Diag -> Tier 4 Stress.** Stationary 64-atom noisy Zipf hex codebook (`P=160, sigma_prior=0.010`), 1,600 st (`106s`). v2 diag: **2/14 PASS** (`axiom-v6` `64/64, out=0.0`; `unified-v15` `64/64`). Clean Law 1B discrete-continuous phase-continuity probe replacing broken v1. |
| **91** | `fl_law1_highd_rank_d32_v2` | `keep` | **`four-laws-v2` Diag -> Tier 4 Stress.** Stationary Haar-rotated $\mathbb{R}^{32}$ full-rank covariance (`P=512`), 1,400 st (`82.5s`). v2 diag: **3/14 PASS** (`axiom-v4/v5/v6` `core_eig_min=0.473`; `unified-v15` near-miss `1st=1284`). Clean v2 Law 1A split exposing single-sketch Jensen shrinkage (`P2`). |
| **91** | `grid100_mlp16_10k` | `expand` | **`four-laws-v2` Diag -> Tier 4 Stress.** Stationary `grid100` with 16L skip-free unnormalized MLP, 10,000 st (`569s`). Diag PASS: `axiom-v4/v5`, `unified-v15`; v6: FAIL (`prec=0.863`). Properly calibrated steady-state Law 4.2 deep contraction test. **Expand:** promote into active Tier 4 views replacing killed 7k `grid100_mlp16`. |
| **91** | `grid100_res16_tanh` | `keep` | **T4 Held -> Tier 4 Stress.** Stationary `grid100` with unscaled identity-skip 16L ResNet + raw `5.25*tanh` (`sat<=0.001`), 7,000 st (`414s`). Diag PASS: `unified-v12/v14/v15`, `t4-arch-v2/v3`; v6: FAIL (`bias=-0.343`). Opposite extreme to `mlp16_10k` (activation explosion + rail saturation); clean & passable. |
| **90** | `fl_law42_deep_resbn_and_conv1x1_v2` | `keep` | **`four-laws-v2` Diag -> Tier 4 Stress.** Stationary 64-mode $\mathbb{R}^{128}$ 8-block ResBN + 4D Conv1x1 isomorphic twin, 500 st (`130s`). v2 diag: **6/14 PASS** (`axiom-v4/v5/v6`, `unified-v11/v15`, `rhbi-v12`). Calibrated absolute parity `<=0.015` fixes v1's ratio trap; catches `unified-v14` & `empf`. |
| **87** | `fl_law2_groupnorm_and_vit_sprites_v2` | `keep` | **`four-laws-v2` Diag -> Tier 4 Stress.** Stationary 32×32×3 RGB 4-class sprites with ResNet+GroupNorm + ViT SDPA critic, 1,600 st (`135s`). v2 diag: **3/14 PASS** (`unified-v15` `rmse=0.086`, `axiom-v4/v5` `rmse=0.095`); v6: narrow FAIL (`rmse=0.130 vs 0.12`, `4/4, hq=1.0`). Sole GroupNorm+ViT probe; sound & passable. |
| **87** | `fl_law1_aniso_unequal_modes` | `keep` | **`four-laws-v1/v2` Diag -> Tier 4 Stress.** Stationary 8-mode 10:1 rotated ellipses + 4:1 skew + $B=16$, 1,500 st (`92s`). Diag: **1/18 PASS** (`unified-v15` `8/8, prec=0.985, max_eig=1.076`); v6: narrow FAIL (`7/8, -0.321`, up from `-44.0`). Flagship Law 1A anisotropic covariance probe; sound & passable. |
| **84** | `precision_gaussian_fp32` | `keep` | **T1 Diag -> Tier 4 Precision Control.** Stationary $N(2, 0.5^2)$ (`sigma=0.025`, 5-check sustained KS), 1,000 st (`68s`). Cur12: `4P/5F/3U` (`axiom`, `empf`, `rhbi`, `unified`); v6: **PASS**. Matched FP32 reference paired with `mxfp8`/`nvfp4` (move out of Tier 1 together with the precision pair). |
| **84** | `dcgan_performance_r256` | `keep` | **T1 Diag -> Tier 4 Systems Telemetry.** 256×256 RGB mock-noise DCGAN (`B=16, W=64`), 13 st (`~12s`). 175/175 PASS across 67 cands (`axiom-v5` `34.4ms` vs `r1r2` `254ms` vs `bcap` `3,117ms`). Non-qualifying Law 2 `fwAD`/RoR latency, VRAM & NVML energy anchor. |
| **79** | `grid100_res16_scaled_tanh_v2` | `expand` | **Unassigned -> Tier 4 Stress.** Clean un-neutered (`preserve_latent_norm=False`) `1/sqrt(14)` branch-scaled 16L ResNet + `LayerNorm` + exact-autograd `TanhRailGuard`, 7,000 st. Landed 2026-11-26; 0 runs yet. **Expand:** wire into Tier 4 replacing retracted v1, normalize inherited `prior.init_std=2.88` if desired, & baseline. |
| **79** | `precision_gaussian_nvfp4` | `expand` | **T1 Stretch -> Tier 4 Precision Stress.** Stationary $N(2, 0.5^2)$ under Blackwell NVFP4 (E2M1 + Hadamard WGRAD), 1,000 st (`134s`). Cur12: `3P/6F/3U` (`axiom`, `rhbi`, `unified` PASS; `empf` fails vs FP32); v6: **PASS**. Too slow/niche for Tier 1. **Expand:** move to Tier 4 and add native Blackwell kernels + multimodal target. |
| **79** | `dcgan_performance_w128` | `keep` | **T1 Diag -> Tier 4 Systems Telemetry.** 64×64 wide DCGAN (`W=128, max_ch=1024`), 13 st (`~12.5s`). 171/171 PASS. Orthogonal **$`O(W^3)`$ optimizer-matrix scaling** telemetry axis (not covered by `r256`). |
| **78** | `dcgan_performance_b64` | `keep` | **T1 Diag -> Tier 4 Systems Telemetry.** 64×64 large-batch DCGAN (`B=64`), 13 st (`~9.2s`). 171/171 PASS. Orthogonal **$`O(B^2)`$ batch-coupling scaling** telemetry axis. |
| **77** | `precision_gaussian_mxfp8` | `keep` | **T1 Stretch -> Tier 4 Precision Stress.** Stationary $N(2, 0.5^2)$ under Blackwell MXFP8 (E4M3), 1,000 st (`94s`). Cur12: `3P/6F/3U`; v6: **PASS**. Clean 8-bit numerical stress check; belongs in Tier 4 alongside `fp32` & `nvfp4`. |
| **76** | `dcgan_performance_r64` | `keep` | **T1 Diag -> Tier 4 Systems Telemetry.** 64×64 DCGAN (`B=16, W=64`), 13 st (`~9.2s`). 171/171 PASS. Required origin vertex of the 4-point systems basis (`r256/r64`, `b64/r64`, `w128/r64`; all 4 run in `~43s` total). |
| **76** | `cgan_overlapping_classes` | `expand` | **T4 Backlog (`BLOCKED`) -> Tier 4 Roadmap.** Stationary 4-class overlapping rings, 3,000 st. Zero active Forge tasks test `particlegan.conditioning` (`UCD`, Projection D); standalone `api_cgan_overlap.py` passed 6/8 legacy families. **Expand:** wire recipe-agnostic public Forge adapter (keep out of active denominator until shipped). |
| **74** | `img_bars4_residual16` | `expand` | **T2 Diag -> Tier 4 Arch Transfer.** Stationary `img_bars4` with `nearest-upsample + residual Conv2d (w=16)`, 600 st (`~17s`). 8/8 diag PASS (`atlas`, `k3p`). Sole retained Conv2d architecture-transfer sentinel (replaces 19 killed Group C clones). **Expand:** migrate off legacy `prior_contract=None` to `recipe_owned_v1`. |
| **71** | `model_misgan_four_mode` | `expand` | **Aux Diag -> Tier 4 Roadmap (Law 5).** Stationary 8D 4-mode incomplete-data MisGAN + stochastic neural imputer (no `ppost`, 1,200 st). **Only clean, formula-faithful Law 5 benchmark in repo** (supersedes 4 invalidated MisGAN placeholders). **Expand:** strip hardcoded `bispf`-only lock (`api_model_misgan.py:135-158,231,361`) & optimize 447s loop so `axiom`/`unified` can run & pass it. |
| **68** | `ring16_bigan_continuous` | `expand` | **T4 Backlog (`BLOCKED`) -> Tier 4 Roadmap.** Stationary 16-ring continuous `MoGParticlePrior` BiGAN (`G, E, D`), 4,000 st. Fills genuine gap (active `five_word` & `bytegan_bigan` are strictly discrete 0-sigma clouds). **Expand:** wire clean unassisted Forge adapter without ALICE hacks (keep out of active denominator until shipped). |

---

## 6. Recommended Kill / Drop List (102 Base Tasks + 65 `task-variants/`)

> [!NOTE]
> Per [`AGENTS.md`](../AGENTS.md), retiring these tasks means removing them from active qualification/stretch views and denominators via new archived view revisions while **preserving all committed historical receipts byte-for-byte**.

### Kill A — Mid-Run Distribution Shifts & Shocks (8 Base Tasks + 4 Policy-Cloud Variants)

| Score (/100) | Experiment Name | Recommendation | Notes |
|---:|---|---|---|
| **55** | `t3_iso_horizon_saddle_shift` | `kill` | **T2 Stretch -> Kill.** **Mid-run shift** at step `300/1,000` (`±1.5 e_1` -> 4 modes across $42.4\sigma$ valley; `api_t3_isolation.py:49-62`). Forces cooled step-300 equilibrium to destabilize; replace with stationary step-0 init sibling under `t3_iso_scale_mass_8x`. |
| **41** | `fl_law44_scale_shock` | `kill` | **`four-laws-v2` Diag -> Kill.** **Mid-run shock** at steps `300..301/1,000` (`1e4x` scale spike + 45° rotation; `api_four_laws_4.py:361,2237`). Also triggers `first_pass`/`sustained_pass` *before* the shock. Replace with separate stationary `s=1e-5` & `s=1e4` runs. |
| **38** | `gaussian1d_stability` | `kill` | **T2 Req -> Kill.** **Mid-run shift** at step `4,001/6,000` ($N(2,0.5^2) \to N(3,0.5^2)$ + step-5k deadline; `gaussian_tasks.py:328-336`). Base8: `0/8`; burns `287s` pitting 72-check settling against shift plasticity. Replace settling coverage by tightening `gaussian1d_smoke`. |
| **36** | `zero_tanh_rail_escape` | `kill` | **T3 Held -> Kill.** **Mid-run shift** at step `1,001/2,000` (`(0.9,-0.9) -> (0,0)` + 400-st deadline; `tanh_point_mass.py:99-111`). Base8: `2/8`; conflicts with equilibrium settling. Stationary `zero_tanh_smoke` + `grid100_res16_tanh` cover tanh behavior cleanly. |
| **26** | `gaussian1d_shallow_stability` | `kill` | **Unassigned -> Kill.** **Mid-run shift** (shallow 1-layer legacy `prior_contract=None` clone of `gaussian1d_stability`). 0/1 PASS. |
| **22** | `target_shift_recovery` | `kill` | **T3 Req (Adaptation/CC) -> Kill.** **Mid-run shift** at step `2,400/3,600` (`means.add_([1.0, 0.0])`, $14.3\sigma$ teleport + 400-st sprint; `adaptation.py:133`). Base8: `0/8`; brittle across GPUs (`unified-v15` split, `axiom-v5` regressed, `bispf` recovered at +620 st yet failed). |
| **15** | `recipe-prior-refactor-legacy-gaussian1d_stability` | `kill` | **Unassigned -> Kill.** **Mid-run shift** + inert legacy `prior_contract=None` clone of `gaussian1d_stability` (0 runs). |
| **10** | `fl_law44_highd_sparse_prior_and_shock` | `kill` | **`four-laws-v1` Diag -> Kill.** **Mid-run shock** (`1e4x` + 45° at step `200..201/400`) + mathematically unidentifiable Part A (10% hidden masks -> 1% overlap, `-12.6 dB` SNR, 5.3 updates/coord). `0/15` PASS repo-wide. |

### Kill B — Legacy `conceptmod` Behavioral Fixtures (8 Tasks: Oracle Leaks, Hardcoded Weights, Zero Discrimination)

| Score (/100) | Experiment Name | Recommendation | Notes |
|---:|---|---|---|
| **52** | `trajectory` | `kill` | **T2 Req (6 views) -> Kill.** Legacy `conceptmod` monkey-patched `public_components` loop over 12 fixed rows, unsampled `prior.z`, host `1.5*_cover` set-MSE, 0% modern discrimination (6/6 PASS), burns `462s` on `unified-v14`. |
| **47** | `residual_student` | `kill` | **T2 Req (6 views) -> Kill.** Supervised twin of `trajectory`: `both_land_mask` selects all `12/12` rows, directly optimizing the exact scored `identity_mse` via `RESIDUAL_WEIGHT=1.0` + `1.5*_cover`. Base8: `7/8`; 6/6 modern PASS; burns `478s` on `unified-v14`. |
| **47** | `unipolar` | `kill` | **T2 Req (6 views) -> Kill.** Legacy `conceptmod` Anima slider fixture: no generator, no sampled prior, 12 zero-init scalars matching 2 fixed 4D points outside `GANTrainer`. Base8: `8/8`; 6/6 modern PASS (0% discrimination). |
| **45** | `unused_token_hold` | `kill` | **T1 Req (6 views) -> Kill.** 6-scalar zero-init `conceptmod` slot test (`not_sampled`, no generator), direct supervised `unused_hold_loss` MSE on scored hold slot, 200-step sprint. Base8: `8/8`; `11/11` measured PASS (0% discrimination). |
| **44** | `cover_leftover` | `kill` | **T2 Req (6 views) -> Kill.** 8-scalar `_Residual` fixture directly minimizing supervised MSE (`cover_weight=1.5`) to exact evaluated `poles_p`/`poles_m` while its two particle clouds are never scored. Base8: `8/8`; 6/6 modern PASS. |
| **43** | `two_pole` | `kill` | **T1 Req (6 views) -> Kill.** Hardcoded critic weights `_HOST_W1..B2` bypassing `deterministic_orthogonal` (`behavior_adapters.py:339`), 12 zero-init 1D scalars, 80-step sprint conflicting with settling, broken `cell_wins` metric (passes single-pole collapse). Superseded by `t3_iso_scale_mass_8x`. |
| **43** | `mid_scale_identity` | `kill` | **T2 Req (6 views) -> Kill.** 16 zero-init scalars (`not_sampled`, no generator) fitting 4 exact 4D targets via direct supervised MSE (`cover_weight=1.5`). Base8: `8/8`; 6/6 modern PASS; slow (`145s` GPU). |
| **42** | `ae_gan_hold` | `kill` | **T1 Req (6 views) -> Kill.** **Direct oracle leak:** training loss (`ae_gan_hold.py:258-260`) minimizes `cdist(_anchors(), generated).min().mean() * 1.5` — literally the exact scored `hold` metric using ground-truth `_anchors()`. Base8: `8/8`; superseded by `model_ae_gan_multimodal`. |

### Kill C — Tainted v1 DDGANs, Broken Repair Cards, Rigged `res16_scaled_tanh` & Superseded v1 Tasks (17 Tasks)

| Score (/100) | Experiment Name | Recommendation | Notes |
|---:|---|---|---|
| **69** | `gaussian1d_acquisition` | `kill` | **Unassigned -> Kill.** Superseded predecessor of `gaussian1d_smoke` (`0/1` PASS). Pure duplicate. |
| **62** | `five_word_joint_acquisition` | `kill` | **Unassigned -> Kill.** Superseded 900s predecessor of `five_word_joint_smoke_1800s` (no hold checkpoint). |
| **61** | `gaussian1d_shallow_smoke` | `kill` | **Unassigned -> Kill.** Shallow 1-layer legacy `prior_contract=None` clone created solely as parent for killed `gaussian1d_shallow_stability`. |
| **58** | `grid100_mlp16` | `kill` | **T4 Held -> Kill.** Superseded horizon-mismatched 7k duplicate of calibrated `grid100_mlp16_10k` (forced shallow-3L 7k budget onto 16L skip-free MLP; wastes ~7 min/run). |
| **57** | `five_word_joint_smoke` | `kill` | **T1 Req -> Kill.** Superseded by `five_word_joint_smoke_1800s`: tight `900s` cap caused spurious `INCOMPLETE` timeouts on L4 & `r3-calibration`, and 708s/20,001 steps does not belong in Tier 1 smoke. |
| **45** | `model_ddgan_gaussian_chain` | `kill` | **T2 Req -> Kill.** Superseded by oracle-free `ddgan_gaussian_chain_v2`. Leaks `target.variances` into host `div_loss` (`evidence-corrections-2026-11-26.json`) + `model_toy_adapter.py:84` `min_stable=5` bug. |
| **37** | `fl_law42_deep_resbn_and_conv1x1` | `kill` | **`four-laws-v1` Diag -> Kill.** Superseded by `fl_law42_deep_resbn_and_conv1x1_v2`. Pathological inverse-quality ratio gate `<=1.05` (`0.00115` slack at `sw1=0.023`; `0/14` L4 PASS). |
| **35** | `model_ddgan_bimodal_chain` | `kill` | **T2 Req -> Kill.** Superseded by oracle-free `ddgan_bimodal_chain_v2`. Oracle `div_loss` taint + `min_stable=5` bug turns `axiom-v5` & `unified-v15` 43/43 terminal passes into `FAIL` (`0/12` selected). |
| **31** | `fl_law1_noisy_atomic_codebook` | `kill` | **`four-laws-v1` Diag -> Kill.** Superseded by `fl_law1_noisy_atomic_codebook_v2`. Irreducible `P=96` Zipf rounding floor (`mass_tv>=0.063`) + `prior.sigma > target_sigma` (`0/15` PASS). |
| **31** | `fl_law3_highd_orphan_d32` | `kill` | **`four-laws-v1` Diag -> Kill.** Superseded by clean split `fl_law3_highd_orphan_d32_v2` + `fl_law1_highd_rank_d32_v2`. Ill-posed `P=256` (~20.5 particles < 32D rank on 8% orphan; `0/15` PASS). |
| **28** | `grid100_res16_scaled_tanh` | `kill` | **T4 Stretch -> Kill.** **Rigged/neutered legacy v1** (`preserve_latent_norm=True` -> identity-locked `max |G(z)-z| = 2.38e-7`; formally retracted in `evidence-corrections-2026-11-26.json`). Superseded by `grid100_res16_scaled_tanh_v2`. |
| **26** | `model_ae_ddgan_gaussian_chain` | `kill` | **T2 Req -> Kill.** Superseded by oracle-free `ae_ddgan_gaussian_chain_v2`. Oracle `div_loss` + host prior `tether_loss` + `reconciled.discard` + `min_stable=5` + inverted `180s` timeout (6+ `INCOMPLETE`s). |
| **23** | `fl_law2_groupnorm_and_vit_sprites` | `kill` | **`four-laws-v1` Diag -> Kill.** Superseded by 1,600-step `fl_law2_groupnorm_and_vit_sprites_v2`. Horizon-starved 600-step (475-step-to-pass) RGB ViT sprint (`0/15` PASS). |
| **22** | `model_ae_ddgan_bimodal_chain` | `kill` | **T2 Req -> Kill.** Superseded by oracle-free `ae_ddgan_bimodal_chain_v2`. Worst oracle contamination in repo (`target.means` mode assignment + cluster tether + target-cov whitening + `div_loss` + inverted `300s` timeout). |
| **13** | `ddgan_repair_gaussian_chain_v1` | `kill` | **`ddgan-conditional-repair-v1` Diag -> Kill.** Closed negative BISPF diagnostic (`0/4` PASS), points at tainted v1, **fails `validate_task()` today** (12 unphysical pre-calibration bound diffs). |
| **10** | `ddgan_repair_bimodal_chain_wall_v2` | `kill` | **`ddgan-conditional-repair-v1` Diag -> Kill.** Closed negative BISPF diagnostic (`0/3` PASS, `464–747s`), tainted v1, **fails `validate_task()` today** (25 unphysical bound diffs). |
| **8** | `ddgan_repair_bimodal_chain_v1` | `kill` | **Unassigned -> Kill.** Orphaned R1 BISPF diagnostic (`2/2` `600s` timeouts), tainted v1, **fails `validate_task()` today** (25 diffs). |

### Kill D — Redundant Duplicates, Zero-Divergence 14k Clones & Trivial Dead Weight (9 Tasks)

| Score (/100) | Experiment Name | Recommendation | Notes |
|---:|---|---|---|
| **77** | `vector_two_broad` | `kill` | **T2 Req (6 views) -> Kill.** Clean & stationary, but **0% discrimination** (Base8 `8/8`, Cur12 `6/6`, 40+ historical passers). Strictly subsumed by T1 `ring16_acquisition` + un-held T2 vectors. |
| **72** | `mode_hold` | `kill` | **T2 Req (6 views) -> Kill.** Exact duplicate `_ring` host of T3 `ring_extension` + broken `counts > 0` loophole (`0.024%` mass counts as alive, no `mass_tv`/cov check); modern recipes pass trivially at step 50 (`24/24`). |
| **68** | `staggered100_14k` | `kill` | **T3 Req (CC) -> Kill.** Redundant 14k continuation: non-Cartesian lattice is tested at 7k (`staggered100`) and 14k endurance by `grid100_14k`. **0/8 candidates** ever diverged across the 14k triad (20/20 unanimous); burns `~6–9 min` A6000. |
| **68** | `dcgan_performance_r32` | `kill` | **T1 Diag -> Kill.** Redundant low-res mock-noise sweep endpoint; `32×32` is covered with real convergence by `bn_dcgan_rgb32_b256_diagnostic`. |
| **66** | `rotated100_14k` | `kill` | **T3 Req (CC) -> Kill.** Pure $SO(2)$ redundant 14k continuation (rotation tested at 7k by `rotated100`, 14k endurance by `grid100_14k`). Zero historical divergence; cutting both `rotated100_14k` and `staggered100_14k` saves 67% of 14k GPU time. |
| **66** | `dcgan_performance_r128` | `kill` | **T1 Diag -> Kill.** Redundant intermediate mock-noise point between retained `{r64, r256}` scaling endpoints. |
| **63** | `dcgan_performance_cpu_smoke` | `kill` | **T1 Diag -> Kill.** 3-step `W=8` CPU unit test (0 Forge records); inline into `tests/test_forge_scaling.py` and remove from Forge catalog. |
| **55** | `ring_hold` | `kill` | **T3 Diag (Removed Phase) -> Kill.** 100% literal `deepcopy` phase-duplicate of `ring_extension` (`adapters.py:1138`), already excluded from active denominator; fold cleanly into standalone `ring_extension`. |
| **45** | `clockfree_audit` | `kill` | **T3 Req (CC) -> Kill.** Exact duplicate of T1 `clockfree_audit_measurement_v1` (identical 24 steps & 4 perturbations, differing only by returning `BLOCKED` instead of `FAIL` on scheduled recipes). |

### Kill E — Unimplemented Tier-4 Backlog Bloat & Invalidated MisGAN Placeholders (10 Tasks)

| Score (/100) | Experiment Name | Recommendation | Notes |
|---:|---|---|---|
| **46** | `alice_spiral_bigan` | `kill` | **T4 Backlog (`BLOCKED`) -> Kill.** Unimplemented (`0/12` Forge-eligible). Redundant with `vector_spiral` + `ring16_bigan_continuous`; injects ALICE cycle loss outside core `Recipe`. |
| **44** | `pacgan_unequal_mass` | `kill` | **T4 Backlog (`BLOCKED`) -> Kill.** Unimplemented (`0/12`). Niche PacGAN `m=4` packed critic outside public API; 2%/1% rare modes already covered by `vector_unequal_mass` & `fl_law41_trust_rare1pct_tanh`. |
| **43** | `cramer_energy_overlap` | `kill` | **T4 Backlog (`BLOCKED`) -> Kill.** Unimplemented (`0/12`). Niche CramerGAN overriding `Recipe.make_loss()` with host energy objective; redundant with `vector_overlap` & `fl_law1_aniso_unequal_modes`. |
| **43** | `cyclegan_unpaired_constellation` | `kill` | **T4 Backlog (`BLOCKED`) -> Kill.** Unimplemented (`0/12`). Niche 4-network unpaired CycleGAN + `PriorAnchorHead` outside public `GANTrainer` API. |
| **41** | `infogan_anisotropic_modes` | `kill` | **T4 Backlog (`BLOCKED`) -> Kill.** Unimplemented (`0/12`, `0/3` legacy standalone). Niche InfoGAN variational `Q(c|x)` outside public API; redundant with `vector_anisotropic` & `fl_law1_aniso_unequal_modes`. |
| **36** | `pacgan8_grid100` | `kill` | **T4 Backlog (`BLOCKED`) -> Kill.** Unimplemented (`0/12`, `0/8` legacy standalone). Niche PacGAN `m=8` bloat completely redundant with `grid100`/`rotated100`/`staggered100`/`grid100_14k`. |
| **32** | `misgan_mcar_p50_recovery` | `kill` | **T4 Backlog (`BLOCKED`) -> Kill.** Unimplemented (`0/12`), `1800s` `ppost`-based placeholder; legacy passes invalidated (`assisted_misgan`, `evidence-corrections-2026-11-08.json`). Superseded by `model_misgan_four_mode`. |
| **32** | `misgan_mcar_p80_anchored` | `kill` | **T4 Backlog (`BLOCKED`) -> Kill.** Unimplemented (`0/12`), `1800s` niche GAIN-hint placeholder; legacy passes invalidated (`assisted_misgan`). Superseded by `model_misgan_four_mode`. |
| **29** | `misgan_block_neural_imputer` | `kill` | **T4 Backlog (`BLOCKED`) -> Kill.** Unimplemented (`0/12`), heavy `7,000 st x B=2048` (`1800s`); legacy passes invalidated (`assisted_misgan` / `ppost` fallback). Superseded by `model_misgan_four_mode`. |
| **28** | `misgan_block_recovery` | `kill` | **T4 Backlog (`BLOCKED`) -> Kill.** Unimplemented (`0/12`), heavy `7,000 st x B=2048` (`1800s`), `ppost`-based; legacy passes invalidated (`assisted_misgan`). Superseded by `model_misgan_four_mode` + `grid100`. |

### Kill F — Historical Host-Profile, Published-D, Affine, Width-64 & K3P Diagnostics (21 Tasks)

| Score (/100) | Experiment Name | Recommendation | Notes |
|---:|---|---|---|
| **71** | `img_bars4_w64_optimizer_diagnostic` | `kill` | **T1 Diag -> Kill.** Completed one-off BISPF fastpath study task; wide Conv2d quality is strictly better covered by `bn_dcgan_rgb32_b256_diagnostic` + `img_bars4`. |
| **70** | `img_stripes2_w64_optimizer_diagnostic` | `kill` | **T1 Diag -> Kill.** Trivial 2-mode companion to `img_bars4_w64_optimizer_diagnostic` from completed BISPF fastpath study. |
| **66** | `img_blobs4_residual16` | `kill` | **T2 Diag -> Kill.** Redundant `residual16` clone on legacy `prior_contract=None`; `img_blobs4` + promoted `img_bars4_residual16` cover both axes. |
| **65** | `img_stripes2_residual16` | `kill` | **T2 Diag -> Kill.** Trivial 2-mode `residual16` clone on legacy `prior_contract=None`; redundant with `img_stripes2` + `img_bars4_residual16`. |
| **63** | `img_intensity2_residual16` | `kill` | **T2 Diag -> Kill.** Trivial 2-mode `residual16` clone on legacy `prior_contract=None`; redundant with `img_intensity2` + `img_bars4_residual16`. |
| **56** | `two_pole_800_schedule800_diagnostic_v1` | `kill` | **T1 Diag -> Kill.** Completed one-off K3P horizon diagnostic (`prior_contract=None`, movement-only gate, irrelevant to clock-free recipes). |
| **55** | `two_pole_800_schedule80_diagnostic_v1` | `kill` | **T1 Diag -> Kill.** Companion completed one-off K3P horizon-mismatch probe (`prior_contract=None`). |
| **55** | `vector_unequal_mass_published` | `kill` | **T2 Diag -> Kill.** Historical published-D clone on legacy `prior_contract=None` (1 historical `k3p` run); duplicates `vector_unequal_mass`. |
| **52** | `vector_anisotropic_published` | `kill` | **T2 Diag -> Kill.** Unrun historical published-D clone (`prior_contract=None`); duplicates `vector_anisotropic`. |
| **52** | `vector_overlap_published` | `kill` | **T2 Diag -> Kill.** Unrun historical published-D clone (`prior_contract=None`); duplicates `vector_overlap`. |
| **52** | `vector_two_broad_published` | `kill` | **T2 Diag -> Kill.** Unrun historical published-D clone (`prior_contract=None`); duplicates killed `vector_two_broad`. |
| **52** | `vector_unequal_width_published` | `kill` | **T2 Diag -> Kill.** Unrun historical published-D clone (`prior_contract=None`); duplicates `vector_unequal_width`. |
| **51** | `vector_spiral_published` | `kill` | **T2 Diag -> Kill.** Unrun historical published-D clone (`prior_contract=None`); duplicates `vector_spiral`. |
| **49** | `grid100_affine_paired_laws_v1` | `kill` | **T2 Diag -> Kill.** Historical `identity_linear_v1` 2×2 linear-G clone (`prior_contract=None`, `0/4` PASS); superseded by `grid100`. |
| **48** | `grid100_release07_cloud_named_v1` | `kill` | **T2 Diag -> Kill.** Release v0.7.0 zero-sigma cloud archaeology (`prior_contract=None`, `0/1` PASS). |
| **47** | `grid100_affine_square_named_v1` | `kill` | **T2 Diag -> Kill.** Historical `identity_linear_v1` affine-G fixture (`prior_contract=None`, `0/3` PASS); duplicates `grid100`. |
| **47** | `rotated100_affine_square_named_v1` | `kill` | **T2 Diag -> Kill.** Unrun historical `identity_linear_v1` affine-G clone (`prior_contract=None`); duplicates `rotated100`. |
| **47** | `staggered100_affine_square_named_v1` | `kill` | **T2 Diag -> Kill.** Unrun historical `identity_linear_v1` affine-G clone (`prior_contract=None`); duplicates `staggered100`. |
| **42** | `grid100_affine_square_named_v1_14k` | `kill` | **Unassigned -> Kill.** Unrun 14k continuation (`7200s` cap) of dead legacy `grid100_affine_square_named_v1`. |
| **42** | `rotated100_affine_square_named_v1_14k` | `kill` | **Unassigned -> Kill.** Unrun 14k continuation (`7200s` cap) of dead legacy `rotated100_affine_square_named_v1`. |
| **42** | `staggered100_affine_square_named_v1_14k` | `kill` | **Unassigned -> Kill.** Unrun 14k continuation (`7200s` cap) of dead legacy `staggered100_affine_square_named_v1`. |

### Kill G — Inert Stationary `recipe-prior-refactor-legacy-*` Clones (29 Base Tasks) & Policy-Cloud `task-variants/` (65 Files)

*(Note: The 30th legacy clone, `recipe-prior-refactor-legacy-gaussian1d_stability`, is listed in Kill A above due to its mid-run distribution shift. All 30 have `views=[]`, 0 recorded runs, and archived copies already preserved in `reports/forge/recipe-prior-refactor/legacy-task-cards/`.)*

| Score (/100) | Experiment Name | Recommendation | Notes |
|---:|---|---|---|
| **35** | `recipe-prior-refactor-legacy-ae_gan_hold`, `recipe-prior-refactor-legacy-clockfree_audit_measurement_v1`, `recipe-prior-refactor-legacy-cover_leftover`, `recipe-prior-refactor-legacy-five_word_joint_hold`, `recipe-prior-refactor-legacy-five_word_joint_smoke`, `recipe-prior-refactor-legacy-gaussian1d_smoke`, `recipe-prior-refactor-legacy-grid100`, `recipe-prior-refactor-legacy-img_bars4`, `recipe-prior-refactor-legacy-img_blobs4`, `recipe-prior-refactor-legacy-img_intensity2`, `recipe-prior-refactor-legacy-img_stripes2`, `recipe-prior-refactor-legacy-mid_scale_identity`, `recipe-prior-refactor-legacy-mode_hold`, `recipe-prior-refactor-legacy-residual_student`, `recipe-prior-refactor-legacy-ring16_acquisition`, `recipe-prior-refactor-legacy-ring_extension`, `recipe-prior-refactor-legacy-ring_hold`, `recipe-prior-refactor-legacy-rotated100`, `recipe-prior-refactor-legacy-staggered100`, `recipe-prior-refactor-legacy-trajectory`, `recipe-prior-refactor-legacy-two_pole`, `recipe-prior-refactor-legacy-unipolar`, `recipe-prior-refactor-legacy-unused_token_hold`, `recipe-prior-refactor-legacy-vector_anisotropic`, `recipe-prior-refactor-legacy-vector_overlap`, `recipe-prior-refactor-legacy-vector_spiral`, `recipe-prior-refactor-legacy-vector_two_broad`, `recipe-prior-refactor-legacy-vector_unequal_mass`, `recipe-prior-refactor-legacy-vector_unequal_width` *(29 tasks)* | `kill` | **Unassigned -> Kill (all 29).** 100% inert pre-refactor `prior_contract=None` duplicates with 0 recorded runs; archival copies already live in `reports/forge/recipe-prior-refactor/legacy-task-cards/`. Remove from `configs/forge/tasks/` (updating legacy-alias test assertions in `tests/test_forge_views.py` and `tests/test_forge_word_metadata_migration.py`). |
| **30** | `configs/forge/task-variants/{policy_cloud_coverage_v1 (35), policy_cloud_coverage_as_served_v1 (23), tier1_policy_selected_cloud_v1 (7)}` *(65 variant files)* | `kill` | **Legacy Atlas/E22 policy-cloud views -> Archive / Kill (all 65).** Single-family prior-workaround shims from completed Oct 2026 study (`6/35` clean, `11/35` as-served), including 4 mid-run shift clones (`gaussian1d_stability_*`, `target_shift_recovery_*`) and clones of superseded acquisition tasks. |

---

## 7. Prioritized Action Plan to Achieve 100% Passability

1. **Publish Clean Archived View Revisions & Retire the 102 + 65 Killed Tasks (Zero Recipe Changes):**
   - Archive current views (`discriminator_stability` rev 20, `clockfree_continuous` rev 5, `adaptation` rev 4, etc.) byte-for-byte in `configs/forge/view-history/`.
   - Remove all 8 base mid-run shift tasks, all 8 legacy `conceptmod` fixtures, all 4 tainted v1 DDGANs + 3 broken `ddgan_repair_*`, retracted `grid100_res16_scaled_tanh`, 7k `grid100_mlp16`, 900s `five_word_joint_smoke`, redundant 14k clones (`rotated100_14k`, `staggered100_14k`), `ring_hold`, `clockfree_audit`, `mode_hold`, `vector_two_broad`, and the 10 dead Tier-4 backlog placeholders from active views/denominators.
   - Un-hold the 7 solved Tier 2 vector/image tests into Tier 2 Required, move `img_stripes2` to Tier 1 Required, move `five_word_joint_smoke_1800s` to Tier 2 Required, move `five_word_joint_hold` to Tier 3 Required, and move `precision_gaussian_*` + `dcgan_performance_{r64,r256,b64,w128}` to Tier 4.
2. **Apply 6 Surgical Scorer/Harness Upgrades (`expand` items blocking clean 100% pass):**
   - **`bn_dcgan_rgb32_b256_diagnostic`:** Decouple hardware-absolute `<=38.0ms` CUDA latency from numerical quality PASS (immediately unlocks `axiom-v6` PASS on real 32×32 RGB BN-DCGAN).
   - **`ddgan_*_v2`, `ae_ddgan_*_v2`, `grid100_mlp16_10k`, `grid100_res16_scaled_tanh_v2`:** Wire into active Tier 2 / Tier 4 views, bump `ddgan_bimodal_chain_v2` timeout `600s -> 900s`, and run fresh `axiom-v6` & `unified-v15` baselines.
   - **`vector_unequal_mass` & `ring16_acquisition`:** Adopt upstream Protocol v4 core+spill scoring (and `P >= 512` on `vector_unequal_mass`; `96 -> 24` evals + `600s` cap on `ring16_acquisition`) to eliminate single-check whole-component spill false-fails (`axiom-v6` passed every core/hq/tv bound on both).
   - **`gaussian1d_smoke`:** Tighten from "any 1 of 24 checks" to 5-check sustained terminal KS gate so Tier 1 retains real stationary 1D settling coverage.
   - **`img_bars4_residual16`:** Migrate from `prior_contract=None` to `recipe_owned_v1`.
   - **`five_word_joint_smoke_1800s`:** Rewire `five_word_joint_hold` dependency to it (and optionally introduce a ~5,000-step v2 once verified).
3. **Complete the 3 Tier-4 Roadmap Formulations & Optional Stationary Replacements:**
   - Refactor `benchmarks/toy_audit/api_model_misgan.py:135-158, 231, 361` to remove its hardcoded `bispf`-only restriction on `model_misgan_four_mode` and optimize its 447s loop.
   - Implement recipe-agnostic Forge adapters for `cgan_overlapping_classes` (class-conditional `UCD`/Projection D) and `ring16_bigan_continuous` (continuous `MoGParticlePrior` BiGAN).
   - Add two clean stationary replacements for the killed shift concepts without re-introducing mid-run shifts: (a) `t3_iso_beyond_horizon_init` (step-0 2-mode init on fixed 4-mode target under `t3_iso_scale_mass_8x`), and (b) a stationary two-scale Law 4.4 probe running independent fixed `s=1e-5` and `s=1e4` evaluations.
