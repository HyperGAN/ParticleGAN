<!-- Generated Forge capability guide -->

# Can a small update cause a large jump in the output?

[All questions](README.md) · [Functional Trust & Non-Normal Kreiss Transient Control](../LAWS_HUB.md#cap-control_functional_trust_and_kreiss_transients) · [Law 4.1a](../LAWS_HUB.md#law4_narrow_trust) · [Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)

**Prediction.** A network that amplifies tiny weight changes can overshoot its target. Even a modest initial change can grow over the next few updates.

**What the controls tell us.** The active test checks output jumps in a conditional generator and an adapter, plus late fluctuations near equilibrium. A separate diagnostic follows a small disturbance for eight updates against a matching undisturbed run.

**Open question.** Is the first step already too large, or do later updates amplify a small disturbance?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 1 of 1 passed

[`unified-v22` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_secant_and_thermal)** · [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)

<a name="family-axiom"></a>

### Axiom · No measured result

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal)** · [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)

<a name="family-wfr_core"></a>

### WFR-Core · No measured result

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal)** · [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)

<a name="family-empf"></a>

### EMPF · No measured result

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal)** · [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)

<a name="family-r1r2"></a>

### R1/R2 · No measured result

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal)** · [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)

<a name="family-bcap-pure"></a>

### BCAP · No measured result

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal)** · [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)

<a name="family-k3p"></a>

### K3P · No measured result

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal)** · [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)

<a name="family-ka2"></a>

### KA2 · No measured result

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal)** · [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)

<a name="family-bispf"></a>

### BISPF · No measured result

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal)** · [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)

<a name="family-rhbi"></a>

### RHBI · No measured result

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal)** · [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · No measured result

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal)** · [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal)** · [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal)** · [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)

## Direct tests outside the active matrix

These tests isolate the capability but do not contribute to the family counts.

- [Bounded functional steps and eight-update impulse responses on a rare rail](../experiments/functional_trust_trajectory.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Law 4.1/4.3 Probe: 1% Minority Mode Inside Saturating 3*tanh Rail](../experiments/fl_law41_trust_rare1pct_tanh.md)
- [Aligned Law 4.1a Probe: Narrow-vs-Wide 16x Kreiss Rare-1% Saturated Tanh Rail](../experiments/fl_law4_narrow_trust_kreiss.md)
- [Aligned Law 4.1/4.3 Probe: Narrow-vs-Wide 16x Kreiss Rare-Rail Twin & 16x16 Radford BN-DCGAN](../experiments/fl_law4_realize_width_trust_kreiss.md)
- [Global Minima: Exact 4-ReLU Algebraic & Set-Ops Network](../experiments/global_minima_algebraic_net.md)
- [100-Mode Grid with Clean Un-Neutered 16-Block ResNet + Scaled Tanh (v2)](../experiments/grid100_res16_scaled_tanh_v2.md)
- [100-Mode Grid with 16-Block ResNet + Tanh](../experiments/grid100_res16_tanh.md)
- [Particle AE-GAN Multimodal Reconstruction & Generation](../experiments/model_ae_gan_multimodal.md)
- [Particle Autoencoder 4-Corner Reconstruction](../experiments/model_ae_reconstruction.md)
- [Extreme Nash Imbalance: >600x Overpowered Tilted Critic (D >> G)](../experiments/nash_overpowered_critic_ring16.md)
- [Extreme Nash Imbalance: >600x Overpowered Generator (G >> D)](../experiments/nash_overpowered_generator_ring16.md)
- [Extreme Nash Imbalance on Unequal-Width 4-Mode Mixture](../experiments/nash_unequal_width_hostile_imbalance.md)
- [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)
- [Combined LoRA slider test with two examples per update](../experiments/slider_adapter_combined_stretch.md)
- [Origin Point-Mass under Tanh Generator](../experiments/zero_tanh_smoke.md)
