<!-- Generated Forge capability guide -->

# Does each cluster keep its spread in all 32 dimensions?

[All questions](README.md) · [High-Dimensional Full-Rank Intra-Mode Covariance Conservation](../LAWS_HUB.md#cap-preserve_highd_full_rank_covariance) · [Law 1.1b](../LAWS_HUB.md#law1_highd_rank) · [Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)

**Prediction.** Samples can gather around the right center while flattening into a lower-dimensional sheet. Average distance from the center can hide the missing directions.

**What the controls tell us.** The test checks the direction with the least spread inside each of five rotated clusters, including the one with only 8% of the target probability.

**Open question.** Is the loss of spread confined to the smallest cluster, or does it also affect well-populated clusters?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 1 of 1 passed

[`unified-v21` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_highd_rank_d32_v2)** · [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](../experiments/fl_law1_highd_rank_d32_v2.md)

<a name="family-axiom"></a>

### Axiom · 1 of 1 passed

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2)** · [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](../experiments/fl_law1_highd_rank_d32_v2.md)

<a name="family-wfr_core"></a>

### WFR-Core · 0 of 1 passed

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2)** · [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](../experiments/fl_law1_highd_rank_d32_v2.md)

<a name="family-empf"></a>

### EMPF · No measured result

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2)** · [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](../experiments/fl_law1_highd_rank_d32_v2.md)

<a name="family-r1r2"></a>

### R1/R2 · No measured result

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2)** · [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](../experiments/fl_law1_highd_rank_d32_v2.md)

<a name="family-bcap-pure"></a>

### BCAP · No measured result

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2)** · [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](../experiments/fl_law1_highd_rank_d32_v2.md)

<a name="family-k3p"></a>

### K3P · No measured result

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2)** · [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](../experiments/fl_law1_highd_rank_d32_v2.md)

<a name="family-ka2"></a>

### KA2 · No measured result

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2)** · [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](../experiments/fl_law1_highd_rank_d32_v2.md)

<a name="family-bispf"></a>

### BISPF · No measured result

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2)** · [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](../experiments/fl_law1_highd_rank_d32_v2.md)

<a name="family-rhbi"></a>

### RHBI · No measured result

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2)** · [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](../experiments/fl_law1_highd_rank_d32_v2.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · No measured result

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2)** · [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](../experiments/fl_law1_highd_rank_d32_v2.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2)** · [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](../experiments/fl_law1_highd_rank_d32_v2.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2)** · [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](../experiments/fl_law1_highd_rank_d32_v2.md)
