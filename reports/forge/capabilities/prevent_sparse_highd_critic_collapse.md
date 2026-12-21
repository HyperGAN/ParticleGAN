<!-- Generated Forge capability guide -->

# Can the critic stay active and escape a background-mean trap on sparse sequences?

[All questions](README.md) · [Sparse High-Dimensional Critic Non-Degeneracy & Revival](../LAWS_HUB.md#cap-prevent_sparse_highd_critic_collapse) · [Law 2.1](../LAWS_HUB.md#law2_slope) · [Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry)

**Prediction.** On sparse one-hot sequences where per-coordinate variance is tiny, matching the constant background mean leaves a small Euclidean gap that lets the critic flatten to zero slope and stay stuck.

**What the controls tell us.** The sparse sequence test scores sharp active token peaks alongside conditional pattern accuracy and critic slope. Outputting the exact background mean fails peak height and token accuracy.

**Open question.** Does the critic flatten early before active tokens emerge, or do peaks appear only on a subset of classes?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · No measured result

[`unified-v21` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[UNKNOWN](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_3d_sparse_critic_revival)** · [Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival](../experiments/cap_3d_sparse_critic_revival.md)

<a name="family-axiom"></a>

### Axiom · No measured result

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival)** · [Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival](../experiments/cap_3d_sparse_critic_revival.md)

<a name="family-wfr_core"></a>

### WFR-Core · No measured result

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival)** · [Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival](../experiments/cap_3d_sparse_critic_revival.md)

<a name="family-empf"></a>

### EMPF · No measured result

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival)** · [Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival](../experiments/cap_3d_sparse_critic_revival.md)

<a name="family-r1r2"></a>

### R1/R2 · No measured result

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival)** · [Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival](../experiments/cap_3d_sparse_critic_revival.md)

<a name="family-bcap-pure"></a>

### BCAP · No measured result

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival)** · [Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival](../experiments/cap_3d_sparse_critic_revival.md)

<a name="family-k3p"></a>

### K3P · No measured result

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival)** · [Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival](../experiments/cap_3d_sparse_critic_revival.md)

<a name="family-ka2"></a>

### KA2 · No measured result

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival)** · [Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival](../experiments/cap_3d_sparse_critic_revival.md)

<a name="family-bispf"></a>

### BISPF · No measured result

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival)** · [Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival](../experiments/cap_3d_sparse_critic_revival.md)

<a name="family-rhbi"></a>

### RHBI · No measured result

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival)** · [Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival](../experiments/cap_3d_sparse_critic_revival.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · No measured result

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival)** · [Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival](../experiments/cap_3d_sparse_critic_revival.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival)** · [Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival](../experiments/cap_3d_sparse_critic_revival.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival)** · [Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival](../experiments/cap_3d_sparse_critic_revival.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Stretch: Compound 3D &#91;B,32,16&#93; Zero-Norm 1D-RoPE Transformer Sequence ByteGAN](../experiments/seq3d_bytegan_transformer_stretch.md)
