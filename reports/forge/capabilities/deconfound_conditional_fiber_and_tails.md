<!-- Generated Forge capability guide -->

# Does each condition get the right range of outputs?

[All questions](README.md) · [Conditional Fiber & Outer-Tail Deconfounding](../LAWS_HUB.md#cap-deconfound_conditional_fiber_and_tails) · [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) · [What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)

**Prediction.** Variation between nearby conditions can look like randomness within a single condition. Rare conditions provide especially little evidence about the true spread.

**What the controls tell us.** The deterministic edit test checks that one condition gives one answer. The high-dimensional test checks that genuinely variable outputs retain their spread even for extreme conditions.

**Open question.** Where the average output is accurate, does the model invent variation for fixed answers or lose variation for rare conditions?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 4 of 4 passed

[`unified-v21` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_fiber_bipolar_det)** · [B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting](../experiments/cap_cond_fiber_bipolar_det.md)
- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_highd_cond_fiber_bank)** · [High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)](../experiments/cap_highd_cond_fiber_bank.md)
- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-ddgan_bimodal_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Bimodal Chain](../experiments/ddgan_bimodal_chain_v2.md)
- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-ddgan_gaussian_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain](../experiments/ddgan_gaussian_chain_v2.md)

<a name="family-axiom"></a>

### Axiom · 0 of 4 passed

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det)** · [B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting](../experiments/cap_cond_fiber_bipolar_det.md)
- **[UNKNOWN](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank)** · [High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)](../experiments/cap_highd_cond_fiber_bank.md)
- **[UNKNOWN](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Bimodal Chain](../experiments/ddgan_bimodal_chain_v2.md)
- **[FAIL](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain](../experiments/ddgan_gaussian_chain_v2.md)

<a name="family-wfr_core"></a>

### WFR-Core · 0 of 4 passed

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det)** · [B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting](../experiments/cap_cond_fiber_bipolar_det.md)
- **[UNKNOWN](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank)** · [High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)](../experiments/cap_highd_cond_fiber_bank.md)
- **[UNKNOWN](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Bimodal Chain](../experiments/ddgan_bimodal_chain_v2.md)
- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain](../experiments/ddgan_gaussian_chain_v2.md)

<a name="family-empf"></a>

### EMPF · No measured result

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det)** · [B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting](../experiments/cap_cond_fiber_bipolar_det.md)
- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank)** · [High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)](../experiments/cap_highd_cond_fiber_bank.md)
- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Bimodal Chain](../experiments/ddgan_bimodal_chain_v2.md)
- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain](../experiments/ddgan_gaussian_chain_v2.md)

<a name="family-r1r2"></a>

### R1/R2 · No measured result

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det)** · [B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting](../experiments/cap_cond_fiber_bipolar_det.md)
- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank)** · [High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)](../experiments/cap_highd_cond_fiber_bank.md)
- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Bimodal Chain](../experiments/ddgan_bimodal_chain_v2.md)
- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain](../experiments/ddgan_gaussian_chain_v2.md)

<a name="family-bcap-pure"></a>

### BCAP · No measured result

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det)** · [B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting](../experiments/cap_cond_fiber_bipolar_det.md)
- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank)** · [High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)](../experiments/cap_highd_cond_fiber_bank.md)
- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Bimodal Chain](../experiments/ddgan_bimodal_chain_v2.md)
- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain](../experiments/ddgan_gaussian_chain_v2.md)

<a name="family-k3p"></a>

### K3P · No measured result

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det)** · [B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting](../experiments/cap_cond_fiber_bipolar_det.md)
- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank)** · [High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)](../experiments/cap_highd_cond_fiber_bank.md)
- **[BLOCKED](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Bimodal Chain](../experiments/ddgan_bimodal_chain_v2.md)
- **[BLOCKED](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain](../experiments/ddgan_gaussian_chain_v2.md)

<a name="family-ka2"></a>

### KA2 · No measured result

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det)** · [B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting](../experiments/cap_cond_fiber_bipolar_det.md)
- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank)** · [High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)](../experiments/cap_highd_cond_fiber_bank.md)
- **[BLOCKED](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Bimodal Chain](../experiments/ddgan_bimodal_chain_v2.md)
- **[BLOCKED](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain](../experiments/ddgan_gaussian_chain_v2.md)

<a name="family-bispf"></a>

### BISPF · No measured result

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det)** · [B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting](../experiments/cap_cond_fiber_bipolar_det.md)
- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank)** · [High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)](../experiments/cap_highd_cond_fiber_bank.md)
- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Bimodal Chain](../experiments/ddgan_bimodal_chain_v2.md)
- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain](../experiments/ddgan_gaussian_chain_v2.md)

<a name="family-rhbi"></a>

### RHBI · No measured result

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det)** · [B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting](../experiments/cap_cond_fiber_bipolar_det.md)
- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank)** · [High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)](../experiments/cap_highd_cond_fiber_bank.md)
- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Bimodal Chain](../experiments/ddgan_bimodal_chain_v2.md)
- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain](../experiments/ddgan_gaussian_chain_v2.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · No measured result

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det)** · [B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting](../experiments/cap_cond_fiber_bipolar_det.md)
- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank)** · [High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)](../experiments/cap_highd_cond_fiber_bank.md)
- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Bimodal Chain](../experiments/ddgan_bimodal_chain_v2.md)
- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain](../experiments/ddgan_gaussian_chain_v2.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det)** · [B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting](../experiments/cap_cond_fiber_bipolar_det.md)
- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank)** · [High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)](../experiments/cap_highd_cond_fiber_bank.md)
- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Bimodal Chain](../experiments/ddgan_bimodal_chain_v2.md)
- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain](../experiments/ddgan_gaussian_chain_v2.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det)** · [B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting](../experiments/cap_cond_fiber_bipolar_det.md)
- **[UNKNOWN](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank)** · [High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)](../experiments/cap_highd_cond_fiber_bank.md)
- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Bimodal Chain](../experiments/ddgan_bimodal_chain_v2.md)
- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2)** · [Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain](../experiments/ddgan_gaussian_chain_v2.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Clean Oracle-Free v2 AE + 4-Step DDGAN Bimodal Chain](../experiments/ae_ddgan_bimodal_chain_v2.md)
- [Clean Oracle-Free v2 AE + 4-Step DDGAN Gaussian Chain](../experiments/ae_ddgan_gaussian_chain_v2.md)
- [High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity](../experiments/cap_3d_discrete_cond_diversity.md)
- [Discrete-Conditioned 3D &#91;B,16,8&#93; (128D) Equilibrium Settling](../experiments/cap_3d_discrete_thermal_settling.md)
- [Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling](../experiments/cap_3d_mixed_cond_stratum_scaling.md)
- [Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion](../experiments/cap_3d_small_strata_dispersion.md)
- [Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival](../experiments/cap_3d_sparse_critic_revival.md)
- [High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)](../experiments/cap_cond_carrier_lockdown.md)
- [Conditional critic test](../experiments/cap_cond_finite_sample_memorization.md)
- [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)
- [Conditional Projection GAN on Overlapping Classes](../experiments/cgan_overlapping_classes.md)
- [Aligned Law 3.3a Probe: Drifting Outer-5% Conditional Fiber Tail Deconfounding](../experiments/fl_law3_cond_fiber_tail.md)
- [Aligned Law 3.3 Probe: Drifting Outer-5% Conditional Fibers & Continuous Joint BiGAN Inversion](../experiments/fl_law3_fiber_cond_and_bigan.md)
- [Public-API 3-Pair MisGAN on 4-Mode 8D Block-Masked Data](../experiments/model_misgan_four_mode.md)
- [Public-API 3-Pair MisGAN v2 on 4-Mode 8D Block-Masked Data (Recipe-Owned prior_lr_mult)](../experiments/model_misgan_four_mode_v2.md)
- [Combined LoRA slider test with two examples per update](../experiments/slider_adapter_combined_stretch.md)
