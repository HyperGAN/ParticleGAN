<!-- Generated Forge capability guide -->

# Can the model recover both the width and frequency of each cluster?

[All questions](README.md) · [Intrinsic-Subspace & Multi-Scale Metric Identifiability](../LAWS_HUB.md#cap-resolve_multiscale_and_intrinsic_subspace_metric) · [Law 3.2](../LAWS_HUB.md#law3_metric) · [What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)

**Prediction.** A broad, rare cluster can end up too narrow even when samples reach its center and the right fraction of outputs lands there.

**What the controls tell us.** The active test exposes the particles directly in two dimensions. Four clusters span an eightfold range in width and a sixfold range in probability. The test scores spread and frequency separately.

**Open question.** Would the same width estimates hold if the two useful directions were hidden among many unrelated coordinates?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 1 of 1 passed

[`unified-v22` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_scale_mass_8x)** · [Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity)](../experiments/t3_iso_scale_mass_8x.md)

<a name="family-axiom"></a>

### Axiom · 1 of 1 passed

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x)** · [Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity)](../experiments/t3_iso_scale_mass_8x.md)

<a name="family-wfr_core"></a>

### WFR-Core · 0 of 1 passed

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x)** · [Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity)](../experiments/t3_iso_scale_mass_8x.md)

<a name="family-empf"></a>

### EMPF · 0 of 1 passed

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x)** · [Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity)](../experiments/t3_iso_scale_mass_8x.md)

<a name="family-r1r2"></a>

### R1/R2 · 0 of 1 passed

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x)** · [Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity)](../experiments/t3_iso_scale_mass_8x.md)

<a name="family-bcap-pure"></a>

### BCAP · 0 of 1 passed

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x)** · [Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity)](../experiments/t3_iso_scale_mass_8x.md)

<a name="family-k3p"></a>

### K3P · 0 of 1 passed

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x)** · [Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity)](../experiments/t3_iso_scale_mass_8x.md)

<a name="family-ka2"></a>

### KA2 · 0 of 1 passed

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x)** · [Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity)](../experiments/t3_iso_scale_mass_8x.md)

<a name="family-bispf"></a>

### BISPF · 0 of 1 passed

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x)** · [Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity)](../experiments/t3_iso_scale_mass_8x.md)

<a name="family-rhbi"></a>

### RHBI · 0 of 1 passed

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x)** · [Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity)](../experiments/t3_iso_scale_mass_8x.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · 0 of 1 passed

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x)** · [Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity)](../experiments/t3_iso_scale_mass_8x.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x)** · [Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity)](../experiments/t3_iso_scale_mass_8x.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x)** · [Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity)](../experiments/t3_iso_scale_mass_8x.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [DCGAN quality and speed with batch normalization and batches of 256](../experiments/bn_dcgan_rgb32_b256_diagnostic.md)
- [High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)](../experiments/cap_highd_cond_fiber_bank.md)
- [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](../experiments/fl_law1_highd_rank_d32_v2.md)
- [Aligned Law 2.1 Probe (v3): GroupNorm + Patch-4 ViT 32x32 RGB Sprites with Whitened Slope & Gauge](../experiments/fl_law2_deriv_gn_vit_sprites_v3.md)
- [Law 2 Probe v2: 32x32 RGB Sprites with ResNet+GroupNorm + ViT Critic (1600 Steps)](../experiments/fl_law2_groupnorm_and_vit_sprites_v2.md)
- [Law 3A Probe v2: Pure High-D Non-Local Orphan Transport in Haar-Rotated R^32](../experiments/fl_law3_highd_orphan_d32_v2.md)
- [Aligned Law 3.2 Probe (v2): Haar-Rotated Multi-Scale 6:1 Skewed 5-Mode Subspace in R^64 + 62D Nuisance](../experiments/fl_law3_metric_intrinsic_d64_v2.md)
- [Aligned Law 3.2 Probe (v3): Haar-Rotated R^32 Multi-Scale Core + Distant 8% Orphan](../experiments/fl_law3_metric_orphan_d32_v3.md)
- [Law 5B Probe: Haar-Rotated 2D Intrinsic Mixture in R^64 with Ambient Nuisance](../experiments/fl_law5b_intrinsic_subspace_d64.md)
- [Global Minima: Exact 4-ReLU Algebraic & Set-Ops Network](../experiments/global_minima_algebraic_net.md)
- [8x8 Procedural Images: Two Photometric Intensity Levels](../experiments/img_intensity2.md)
- [Extreme Nash Imbalance on Unequal-Width 4-Mode Mixture](../experiments/nash_unequal_width_hostile_imbalance.md)
- [Three Rotated Anisotropic Ellipses](../experiments/vector_anisotropic.md)
- [Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)](../experiments/vector_unequal_mass_v2.md)
- [Unequal-Width 4-Corner Mixture (4.3x Scale Spread)](../experiments/vector_unequal_width.md)
