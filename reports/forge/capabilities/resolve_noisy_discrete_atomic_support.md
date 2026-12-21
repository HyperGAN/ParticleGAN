<!-- Generated Forge capability guide -->

# Can the model recover rare symbols from noisy examples?

[All questions](README.md) · [Noisy Discrete Atomic Codebook Resolution](../LAWS_HUB.md#cap-resolve_noisy_discrete_atomic_support) · [Law 1.2](../LAWS_HUB.md#law1_chart) · [Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)

**Prediction.** Small variations around a symbol can look like separate symbols. A model can also absorb a rare symbol into a more common neighbor.

**What the controls tell us.** The 64-symbol test adds noise at 2% of the spacing between symbols. It checks which symbols appear, how often they appear and how far outputs land from the nearest symbol.

**Open question.** Does a rare symbol disappear entirely, or do its samples spread too far from its center?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 1 of 1 passed

[`unified-v21` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_noisy_atomic_codebook_v2)** · [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](../experiments/fl_law1_noisy_atomic_codebook_v2.md)

<a name="family-axiom"></a>

### Axiom · 1 of 1 passed

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2)** · [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](../experiments/fl_law1_noisy_atomic_codebook_v2.md)

<a name="family-wfr_core"></a>

### WFR-Core · 0 of 1 passed

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2)** · [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](../experiments/fl_law1_noisy_atomic_codebook_v2.md)

<a name="family-empf"></a>

### EMPF · No measured result

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2)** · [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](../experiments/fl_law1_noisy_atomic_codebook_v2.md)

<a name="family-r1r2"></a>

### R1/R2 · No measured result

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2)** · [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](../experiments/fl_law1_noisy_atomic_codebook_v2.md)

<a name="family-bcap-pure"></a>

### BCAP · No measured result

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2)** · [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](../experiments/fl_law1_noisy_atomic_codebook_v2.md)

<a name="family-k3p"></a>

### K3P · No measured result

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2)** · [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](../experiments/fl_law1_noisy_atomic_codebook_v2.md)

<a name="family-ka2"></a>

### KA2 · No measured result

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2)** · [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](../experiments/fl_law1_noisy_atomic_codebook_v2.md)

<a name="family-bispf"></a>

### BISPF · No measured result

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2)** · [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](../experiments/fl_law1_noisy_atomic_codebook_v2.md)

<a name="family-rhbi"></a>

### RHBI · No measured result

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2)** · [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](../experiments/fl_law1_noisy_atomic_codebook_v2.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · No measured result

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2)** · [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](../experiments/fl_law1_noisy_atomic_codebook_v2.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2)** · [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](../experiments/fl_law1_noisy_atomic_codebook_v2.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2)** · [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](../experiments/fl_law1_noisy_atomic_codebook_v2.md)

## Direct tests outside the active matrix

These tests isolate the capability but do not contribute to the family counts.

- [Aligned Law 1.2 Probe: Smooth Curved Arc, 3D Saddle Barycentric & Noisy Hexagonal Codebook](../experiments/fl_law1_chart_smooth_and_atomic.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Five-Word Joint BiGAN 4k Retention Hold (v2, 600s Cap)](../experiments/five_word_joint_hold_v2.md)
- [Five-Word Discrete Vocabulary Joint BiGAN Smoke (1800s Wall Cap)](../experiments/five_word_joint_smoke_1800s.md)
- [Global Minima: Computable 6-Vertex Linear Program Polytope Manifold](../experiments/global_minima_lp_polytope.md)
- [8x8 Procedural Images: Four Bar Positions](../experiments/img_bars4.md)
- [8x8 Procedural Images: Four Bar Positions (Residual-Upsample Width-16, recipe_owned_v1)](../experiments/img_bars4_residual16_v2.md)
- [8x8 Procedural Images: Four Corner Blobs](../experiments/img_blobs4.md)
- [8x8 Procedural Images: Two Photometric Intensity Levels](../experiments/img_intensity2.md)
- [8x8 Procedural Images: Horizontal vs Vertical Stripes](../experiments/img_stripes2.md)
- [Matched hexagonal codebook recovery at zero and positive jitter](../experiments/matched_hex_codebook_noise.md)
