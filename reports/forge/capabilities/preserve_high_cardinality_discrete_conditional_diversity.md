<!-- Generated Forge capability guide -->

# Does each unique or small-stratum discrete prompt keep genuine multimodal diversity and dispersion?

[All questions](README.md) · [High-Cardinality Discrete-Conditioned Multimodal Diversity](../LAWS_HUB.md#cap-preserve_high_cardinality_discrete_conditional_diversity) · [Law 3.3a](../LAWS_HUB.md#law3_cond_fiber) · [What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)

**Prediction.** When discrete contexts form singleton strata (n_c = 1) or small strata (n_c = 2..20) inside a batch, exact-match pairing or non-hollow diagonal mass leakage strips away fake-to-fake repulsion and contracts each conditional fiber toward the mean of valid outputs.

**What the controls tell us.** The high-cardinality multi-token test checks antipodal branch diversity at n_c = 1, while the 24D small-stratum probe checks conditional amplitude and pairwise diversity ratios at K = 16, B = 64 (n_c = 4). Returning the conditional mean or a 0.49x-contracted cloud fails amplitude and diversity.

**Open question.** When the model hits the right prompt template, does it preserve full conditional amplitude and both branches or collapse toward the midpoint?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · No measured result

[`unified-v21` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[UNKNOWN](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_3d_discrete_cond_diversity)** · [High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity](../experiments/cap_3d_discrete_cond_diversity.md)
- **[UNKNOWN](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_3d_small_strata_dispersion)** · [Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion](../experiments/cap_3d_small_strata_dispersion.md)

<a name="family-axiom"></a>

### Axiom · No measured result

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity)** · [High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity](../experiments/cap_3d_discrete_cond_diversity.md)
- **[UNKNOWN](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion)** · [Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion](../experiments/cap_3d_small_strata_dispersion.md)

<a name="family-wfr_core"></a>

### WFR-Core · No measured result

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity)** · [High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity](../experiments/cap_3d_discrete_cond_diversity.md)
- **[UNKNOWN](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion)** · [Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion](../experiments/cap_3d_small_strata_dispersion.md)

<a name="family-empf"></a>

### EMPF · No measured result

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity)** · [High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity](../experiments/cap_3d_discrete_cond_diversity.md)
- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion)** · [Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion](../experiments/cap_3d_small_strata_dispersion.md)

<a name="family-r1r2"></a>

### R1/R2 · No measured result

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity)** · [High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity](../experiments/cap_3d_discrete_cond_diversity.md)
- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion)** · [Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion](../experiments/cap_3d_small_strata_dispersion.md)

<a name="family-bcap-pure"></a>

### BCAP · No measured result

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity)** · [High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity](../experiments/cap_3d_discrete_cond_diversity.md)
- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion)** · [Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion](../experiments/cap_3d_small_strata_dispersion.md)

<a name="family-k3p"></a>

### K3P · No measured result

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity)** · [High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity](../experiments/cap_3d_discrete_cond_diversity.md)
- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion)** · [Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion](../experiments/cap_3d_small_strata_dispersion.md)

<a name="family-ka2"></a>

### KA2 · No measured result

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity)** · [High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity](../experiments/cap_3d_discrete_cond_diversity.md)
- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion)** · [Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion](../experiments/cap_3d_small_strata_dispersion.md)

<a name="family-bispf"></a>

### BISPF · No measured result

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity)** · [High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity](../experiments/cap_3d_discrete_cond_diversity.md)
- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion)** · [Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion](../experiments/cap_3d_small_strata_dispersion.md)

<a name="family-rhbi"></a>

### RHBI · No measured result

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity)** · [High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity](../experiments/cap_3d_discrete_cond_diversity.md)
- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion)** · [Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion](../experiments/cap_3d_small_strata_dispersion.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · No measured result

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity)** · [High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity](../experiments/cap_3d_discrete_cond_diversity.md)
- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion)** · [Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion](../experiments/cap_3d_small_strata_dispersion.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity)** · [High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity](../experiments/cap_3d_discrete_cond_diversity.md)
- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion)** · [Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion](../experiments/cap_3d_small_strata_dispersion.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity)** · [High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity](../experiments/cap_3d_discrete_cond_diversity.md)
- **[UNKNOWN](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion)** · [Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion](../experiments/cap_3d_small_strata_dispersion.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Stretch: Compound 3D &#91;B,32,16&#93; Zero-Norm 1D-RoPE Transformer Sequence ByteGAN](../experiments/seq3d_bytegan_transformer_stretch.md)
