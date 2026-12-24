<!-- Generated Forge capability guide -->

# Can the generator learn the whole pattern from incomplete data?

[All questions](README.md) · [Partial & Masked Observation Distribution Recovery](../LAWS_HUB.md#cap-recover_partially_observed_distribution) · [Law 3.1](../LAWS_HUB.md#law3_obs) · [What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)

**Prediction.** Treating missing readings as genuine zeros can shrink the learned spread. Getting each visible reading right can still leave the relationships between sensors wrong.

**What the controls tell us.** Training shows three of four sensors at a time. The test checks complete outputs for the expected spread and whether all four readings together lie near the target plane.

**Open question.** Are the readings too tightly clustered, or do they violate the relationships between sensors?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 1 of 1 passed

[`unified-v22` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5a_masked_obs_recovery)** · [Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)](../experiments/fl_law5a_masked_obs_recovery.md)

<a name="family-axiom"></a>

### Axiom · 0 of 1 passed

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery)** · [Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)](../experiments/fl_law5a_masked_obs_recovery.md)

<a name="family-wfr_core"></a>

### WFR-Core · 0 of 1 passed

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery)** · [Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)](../experiments/fl_law5a_masked_obs_recovery.md)

<a name="family-empf"></a>

### EMPF · No measured result

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery)** · [Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)](../experiments/fl_law5a_masked_obs_recovery.md)

<a name="family-r1r2"></a>

### R1/R2 · No measured result

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery)** · [Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)](../experiments/fl_law5a_masked_obs_recovery.md)

<a name="family-bcap-pure"></a>

### BCAP · No measured result

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery)** · [Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)](../experiments/fl_law5a_masked_obs_recovery.md)

<a name="family-k3p"></a>

### K3P · No measured result

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery)** · [Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)](../experiments/fl_law5a_masked_obs_recovery.md)

<a name="family-ka2"></a>

### KA2 · No measured result

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery)** · [Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)](../experiments/fl_law5a_masked_obs_recovery.md)

<a name="family-bispf"></a>

### BISPF · No measured result

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery)** · [Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)](../experiments/fl_law5a_masked_obs_recovery.md)

<a name="family-rhbi"></a>

### RHBI · No measured result

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery)** · [Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)](../experiments/fl_law5a_masked_obs_recovery.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · No measured result

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery)** · [Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)](../experiments/fl_law5a_masked_obs_recovery.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery)** · [Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)](../experiments/fl_law5a_masked_obs_recovery.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery)** · [Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)](../experiments/fl_law5a_masked_obs_recovery.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Aligned Law 3.1 Probe (v2): 8D Full-Spark Independent-Mask (M1 perp M2) Observation Recovery](../experiments/fl_law3_obs_indep_mask_v2.md)
- [Public-API 3-Pair MisGAN on 4-Mode 8D Block-Masked Data](../experiments/model_misgan_four_mode.md)
- [Public-API 3-Pair MisGAN v2 on 4-Mode 8D Block-Masked Data (Recipe-Owned prior_lr_mult)](../experiments/model_misgan_four_mode_v2.md)
