<!-- Generated Forge capability guide -->

# Can one recipe learn the same pattern at vastly different scales?

[All questions](README.md) · [Multi-Decade Coordinate & Gradient Scale Homogeneity](../LAWS_HUB.md#cap-preserve_multi_decade_scale_homogeneity) · [Law 4.2](../LAWS_HUB.md#law4_cond) · [Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)

**Prediction.** An update rule that works in ordinary units can freeze learning at a tiny scale or send scores to extremes at a large one.

**What the controls tell us.** The active test uses one recipe on two four-cluster targets whose scales differ by a factor of one billion. Each run keeps its scale fixed and checks coverage, proportions and distribution error.

**Open question.** If one scale fails, are entire clusters missing or are the samples misplaced within them?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 1 of 1 passed

[`unified-v21` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law44_two_scale_stationary)** · [Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence](../experiments/fl_law44_two_scale_stationary.md)

<a name="family-axiom"></a>

### Axiom · 1 of 1 passed

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary)** · [Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence](../experiments/fl_law44_two_scale_stationary.md)

<a name="family-wfr_core"></a>

### WFR-Core · 0 of 1 passed

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary)** · [Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence](../experiments/fl_law44_two_scale_stationary.md)

<a name="family-empf"></a>

### EMPF · No measured result

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary)** · [Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence](../experiments/fl_law44_two_scale_stationary.md)

<a name="family-r1r2"></a>

### R1/R2 · No measured result

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary)** · [Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence](../experiments/fl_law44_two_scale_stationary.md)

<a name="family-bcap-pure"></a>

### BCAP · No measured result

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary)** · [Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence](../experiments/fl_law44_two_scale_stationary.md)

<a name="family-k3p"></a>

### K3P · No measured result

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary)** · [Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence](../experiments/fl_law44_two_scale_stationary.md)

<a name="family-ka2"></a>

### KA2 · No measured result

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary)** · [Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence](../experiments/fl_law44_two_scale_stationary.md)

<a name="family-bispf"></a>

### BISPF · No measured result

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary)** · [Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence](../experiments/fl_law44_two_scale_stationary.md)

<a name="family-rhbi"></a>

### RHBI · No measured result

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary)** · [Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence](../experiments/fl_law44_two_scale_stationary.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · No measured result

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary)** · [Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence](../experiments/fl_law44_two_scale_stationary.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary)** · [Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence](../experiments/fl_law44_two_scale_stationary.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary)** · [Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence](../experiments/fl_law44_two_scale_stationary.md)

## Direct tests outside the active matrix

These tests isolate the capability but do not contribute to the family counts.

- [Aligned Law 4.2 Probe: Scale-Matched 1e-4 vs 1e+3 Twins & 4-Bit NVFP4 Software Quantization](../experiments/fl_law4_cond_scale_shock_and_nvfp4.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)
- [Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup](../experiments/cap_temporal_shock_and_cold_wakeup.md)
- [Law 4.1/4.3 Probe: 1% Minority Mode Inside Saturating 3*tanh Rail](../experiments/fl_law41_trust_rare1pct_tanh.md)
- [Aligned Law 4.1a Probe: Narrow-vs-Wide 16x Kreiss Rare-1% Saturated Tanh Rail](../experiments/fl_law4_narrow_trust_kreiss.md)
- [1D Gaussian Sustained Acquisition & Settling (5-Check Terminal KS)](../experiments/gaussian1d_smoke_v2.md)
- [100-Mode Grid with Clean Un-Neutered 16-Block ResNet + Scaled Tanh (v2)](../experiments/grid100_res16_scaled_tanh_v2.md)
- [100-Mode Grid with 16-Block ResNet + Tanh](../experiments/grid100_res16_tanh.md)
- [Scalar Gaussian FP32 Precision Control](../experiments/precision_gaussian_fp32.md)
- [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)
