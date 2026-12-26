<!-- Generated Forge capability guide -->

# Can the critic give useful feedback without extreme scores?

[All questions](README.md) · [Bounded Critic Slope and Logit Gauge at a Fixed Scale](../LAWS_HUB.md#cap-bound_critic_slope_and_logit_gauge) · [Law 2.1](../LAWS_HUB.md#law2_slope) · [Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)

**Prediction.** A nearly flat critic gives the generator little direction. A critic with a reasonable typical slope can still have sharp spikes or a large offset in its scores.

**What the controls tell us.** On a circle and on images of simple shapes, the tests check the median slope, the 99th percentile of slopes and the average score offset. An offset can change every score while leaving all slopes intact.

**Open question.** Does the critic give weak feedback throughout, or do a few extreme slopes dominate an otherwise useful signal?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 2 of 2 passed

[`unified-v22` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)
- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_deriv_smooth_vit)** · [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)

<a name="family-axiom"></a>

### Axiom · 2 of 2 passed

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)
- **[PASS](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit)** · [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)

<a name="family-wfr_core"></a>

### WFR-Core · 1 of 2 passed

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[INCOMPLETE](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)
- **[PASS](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit)** · [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)

<a name="family-empf"></a>

### EMPF · 1 of 2 passed

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)
- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit)** · [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)

<a name="family-r1r2"></a>

### R1/R2 · 1 of 2 passed

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)
- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit)** · [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)

<a name="family-bcap-pure"></a>

### BCAP · 0 of 2 passed

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)
- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit)** · [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)

<a name="family-k3p"></a>

### K3P · 0 of 2 passed

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)
- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit)** · [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)

<a name="family-ka2"></a>

### KA2 · 0 of 2 passed

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)
- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit)** · [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)

<a name="family-bispf"></a>

### BISPF · 0 of 2 passed

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)
- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit)** · [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)

<a name="family-rhbi"></a>

### RHBI · 0 of 2 passed

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)
- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit)** · [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · 0 of 2 passed

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)
- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit)** · [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)
- **[BLOCKED](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit)** · [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)
- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit)** · [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)

## Direct tests outside the active matrix

These tests isolate the capability but do not contribute to the family counts.

- [Aligned Law 2.1 Probe (v3): GroupNorm + Patch-4 ViT 32x32 RGB Sprites with Whitened Slope & Gauge](../experiments/fl_law2_deriv_gn_vit_sprites_v3.md)
- [Aligned Law 2.2 Probe (v2): Codim-1 Pure-Adversarial Circle with Non-Canceling Normal Dissipation](../experiments/fl_law2_dissip_codim1_v2.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Paired-scale critic slope and logit gauge](../experiments/cap_paired_scale_critic.md)
