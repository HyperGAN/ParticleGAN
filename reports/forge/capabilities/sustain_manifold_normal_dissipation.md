<!-- Generated Forge capability guide -->

# Can the critic stop pushing samples off the target curve?

[All questions](README.md) · [Dimension-Independent Equilibrium Normal-Bundle Dissipation](../LAWS_HUB.md#cap-sustain_manifold_normal_dissipation) · [Law 2.2](../LAWS_HUB.md#law2_dissip) · [Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)

**Prediction.** A critic can score every point on a circle equally while still pushing samples inward or outward. Opposite errors can cancel in an average.

**What the controls tell us.** The circle test measures radial errors during training. A separate critic starts with a known radial slope and equal scores on the circle, so the test can measure how much that slope fades.

**Open question.** If the samples settle onto the circle, does the separate critic’s radial push also fade?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 1 of 1 passed

[`unified-v21` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)

<a name="family-axiom"></a>

### Axiom · 1 of 1 passed

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)

<a name="family-wfr_core"></a>

### WFR-Core · No measured result

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[INCOMPLETE](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)

<a name="family-empf"></a>

### EMPF · 1 of 1 passed

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)

<a name="family-r1r2"></a>

### R1/R2 · 1 of 1 passed

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)

<a name="family-bcap-pure"></a>

### BCAP · 0 of 1 passed

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)

<a name="family-k3p"></a>

### K3P · 0 of 1 passed

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)

<a name="family-ka2"></a>

### KA2 · 0 of 1 passed

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)

<a name="family-bispf"></a>

### BISPF · 0 of 1 passed

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)

<a name="family-rhbi"></a>

### RHBI · 0 of 1 passed

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · 0 of 1 passed

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation)** · [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](../experiments/cap_pure_adversarial_rotation.md)
- [Aligned Law 2.2 Probe (v2): Codim-1 Pure-Adversarial Circle with Non-Canceling Normal Dissipation](../experiments/fl_law2_dissip_codim1_v2.md)
- [Law 2 intersect 4.5 Probe: Codimension-1 Thin Circle Normal Orbits](../experiments/fl_law2_pure_adversarial_codim1.md)
- [Global Minima: Exact 4-ReLU Algebraic & Set-Ops Network](../experiments/global_minima_algebraic_net.md)
- [Global Minima: Computable 6-Vertex Linear Program Polytope Manifold](../experiments/global_minima_lp_polytope.md)
