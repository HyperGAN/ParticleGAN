<!-- Generated Forge capability guide -->

# Can the generator cover every cluster in the right proportions?

[All questions](README.md) · [Disconnected Multimodal Support Representation](../LAWS_HUB.md#cap-represent_disconnected_multimodal_support) · [Law 1.1a](../LAWS_HUB.md#law1_aniso) · [Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)

**Prediction.** When a cluster is rare, many batches miss it. A generator can place every sample near a real cluster and still leave the rare one empty.

**What the controls tell us.** The grid tests check all 100 clusters, their relative frequencies and samples in the gaps. A separate test checks a rare cluster with a target frequency of just 2%.

**Open question.** If every cluster appears, do their proportions stay accurate through the final checks?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 5 of 6 passed

[`unified-v21` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[FAIL](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_aniso_unequal_modes)** · [Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K)](../experiments/fl_law1_aniso_unequal_modes.md)
- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100)** · [100-Mode 10x10 Gaussian Grid](../experiments/grid100.md)
- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-ring16_acquisition_v2)** · [16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)](../experiments/ring16_acquisition_v2.md)
- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-rotated100)** · [100-Mode Rotated Gaussian Grid](../experiments/rotated100.md)
- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-staggered100)** · [100-Mode Staggered Hex-Like Gaussian Grid](../experiments/staggered100.md)
- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_mass_v2)** · [Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)](../experiments/vector_unequal_mass_v2.md)

<a name="family-axiom"></a>

### Axiom · 3 of 6 passed

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes)** · [Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K)](../experiments/fl_law1_aniso_unequal_modes.md)
- **[PASS](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100)** · [100-Mode 10x10 Gaussian Grid](../experiments/grid100.md)
- **[FAIL](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2)** · [16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)](../experiments/ring16_acquisition_v2.md)
- **[PASS](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-rotated100)** · [100-Mode Rotated Gaussian Grid](../experiments/rotated100.md)
- **[PASS](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-staggered100)** · [100-Mode Staggered Hex-Like Gaussian Grid](../experiments/staggered100.md)
- **[FAIL](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2)** · [Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)](../experiments/vector_unequal_mass_v2.md)

<a name="family-wfr_core"></a>

### WFR-Core · 0 of 6 passed

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes)** · [Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K)](../experiments/fl_law1_aniso_unequal_modes.md)
- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-grid100)** · [100-Mode 10x10 Gaussian Grid](../experiments/grid100.md)
- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2)** · [16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)](../experiments/ring16_acquisition_v2.md)
- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-rotated100)** · [100-Mode Rotated Gaussian Grid](../experiments/rotated100.md)
- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-staggered100)** · [100-Mode Staggered Hex-Like Gaussian Grid](../experiments/staggered100.md)
- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2)** · [Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)](../experiments/vector_unequal_mass_v2.md)

<a name="family-empf"></a>

### EMPF · 0 of 6 passed

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes)** · [Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K)](../experiments/fl_law1_aniso_unequal_modes.md)
- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-grid100)** · [100-Mode 10x10 Gaussian Grid](../experiments/grid100.md)
- **[FAIL](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2)** · [16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)](../experiments/ring16_acquisition_v2.md)
- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-rotated100)** · [100-Mode Rotated Gaussian Grid](../experiments/rotated100.md)
- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-staggered100)** · [100-Mode Staggered Hex-Like Gaussian Grid](../experiments/staggered100.md)
- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2)** · [Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)](../experiments/vector_unequal_mass_v2.md)

<a name="family-r1r2"></a>

### R1/R2 · 0 of 6 passed

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes)** · [Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K)](../experiments/fl_law1_aniso_unequal_modes.md)
- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-grid100)** · [100-Mode 10x10 Gaussian Grid](../experiments/grid100.md)
- **[FAIL](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2)** · [16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)](../experiments/ring16_acquisition_v2.md)
- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-rotated100)** · [100-Mode Rotated Gaussian Grid](../experiments/rotated100.md)
- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-staggered100)** · [100-Mode Staggered Hex-Like Gaussian Grid](../experiments/staggered100.md)
- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2)** · [Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)](../experiments/vector_unequal_mass_v2.md)

<a name="family-bcap-pure"></a>

### BCAP · 0 of 6 passed

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes)** · [Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K)](../experiments/fl_law1_aniso_unequal_modes.md)
- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-grid100)** · [100-Mode 10x10 Gaussian Grid](../experiments/grid100.md)
- **[FAIL](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2)** · [16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)](../experiments/ring16_acquisition_v2.md)
- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-rotated100)** · [100-Mode Rotated Gaussian Grid](../experiments/rotated100.md)
- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-staggered100)** · [100-Mode Staggered Hex-Like Gaussian Grid](../experiments/staggered100.md)
- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2)** · [Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)](../experiments/vector_unequal_mass_v2.md)

<a name="family-k3p"></a>

### K3P · 0 of 6 passed

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes)** · [Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K)](../experiments/fl_law1_aniso_unequal_modes.md)
- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-grid100)** · [100-Mode 10x10 Gaussian Grid](../experiments/grid100.md)
- **[FAIL](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2)** · [16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)](../experiments/ring16_acquisition_v2.md)
- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-rotated100)** · [100-Mode Rotated Gaussian Grid](../experiments/rotated100.md)
- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-staggered100)** · [100-Mode Staggered Hex-Like Gaussian Grid](../experiments/staggered100.md)
- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2)** · [Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)](../experiments/vector_unequal_mass_v2.md)

<a name="family-ka2"></a>

### KA2 · 0 of 6 passed

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes)** · [Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K)](../experiments/fl_law1_aniso_unequal_modes.md)
- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-grid100)** · [100-Mode 10x10 Gaussian Grid](../experiments/grid100.md)
- **[FAIL](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2)** · [16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)](../experiments/ring16_acquisition_v2.md)
- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-rotated100)** · [100-Mode Rotated Gaussian Grid](../experiments/rotated100.md)
- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-staggered100)** · [100-Mode Staggered Hex-Like Gaussian Grid](../experiments/staggered100.md)
- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2)** · [Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)](../experiments/vector_unequal_mass_v2.md)

<a name="family-bispf"></a>

### BISPF · 0 of 6 passed

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes)** · [Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K)](../experiments/fl_law1_aniso_unequal_modes.md)
- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100)** · [100-Mode 10x10 Gaussian Grid](../experiments/grid100.md)
- **[FAIL](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2)** · [16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)](../experiments/ring16_acquisition_v2.md)
- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-rotated100)** · [100-Mode Rotated Gaussian Grid](../experiments/rotated100.md)
- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-staggered100)** · [100-Mode Staggered Hex-Like Gaussian Grid](../experiments/staggered100.md)
- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2)** · [Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)](../experiments/vector_unequal_mass_v2.md)

<a name="family-rhbi"></a>

### RHBI · 0 of 6 passed

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes)** · [Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K)](../experiments/fl_law1_aniso_unequal_modes.md)
- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-grid100)** · [100-Mode 10x10 Gaussian Grid](../experiments/grid100.md)
- **[FAIL](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2)** · [16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)](../experiments/ring16_acquisition_v2.md)
- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-rotated100)** · [100-Mode Rotated Gaussian Grid](../experiments/rotated100.md)
- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-staggered100)** · [100-Mode Staggered Hex-Like Gaussian Grid](../experiments/staggered100.md)
- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2)** · [Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)](../experiments/vector_unequal_mass_v2.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · 0 of 6 passed

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes)** · [Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K)](../experiments/fl_law1_aniso_unequal_modes.md)
- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-grid100)** · [100-Mode 10x10 Gaussian Grid](../experiments/grid100.md)
- **[FAIL](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2)** · [16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)](../experiments/ring16_acquisition_v2.md)
- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-rotated100)** · [100-Mode Rotated Gaussian Grid](../experiments/rotated100.md)
- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-staggered100)** · [100-Mode Staggered Hex-Like Gaussian Grid](../experiments/staggered100.md)
- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2)** · [Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)](../experiments/vector_unequal_mass_v2.md)

<a name="family-atlas"></a>

### Atlas · 0 of 6 passed

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes)** · [Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K)](../experiments/fl_law1_aniso_unequal_modes.md)
- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100)** · [100-Mode 10x10 Gaussian Grid](../experiments/grid100.md)
- **[FAIL](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2)** · [16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)](../experiments/ring16_acquisition_v2.md)
- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-rotated100)** · [100-Mode Rotated Gaussian Grid](../experiments/rotated100.md)
- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-staggered100)** · [100-Mode Staggered Hex-Like Gaussian Grid](../experiments/staggered100.md)
- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2)** · [Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)](../experiments/vector_unequal_mass_v2.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes)** · [Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K)](../experiments/fl_law1_aniso_unequal_modes.md)
- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-grid100)** · [100-Mode 10x10 Gaussian Grid](../experiments/grid100.md)
- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2)** · [16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)](../experiments/ring16_acquisition_v2.md)
- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-rotated100)** · [100-Mode Rotated Gaussian Grid](../experiments/rotated100.md)
- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-staggered100)** · [100-Mode Staggered Hex-Like Gaussian Grid](../experiments/staggered100.md)
- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2)** · [Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)](../experiments/vector_unequal_mass_v2.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Clean Oracle-Free v2 AE + 4-Step DDGAN Bimodal Chain](../experiments/ae_ddgan_bimodal_chain_v2.md)
- [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- [ByteGAN: 256-Mode 8D Binary Hypercube Codebook](../experiments/bytegan_hypercube8.md)
- [3D &#91;B,16,16&#93; Conv1d(k=1) vs Flat &#91;B,256&#93; Linear Isomorphic Parity](../experiments/cap_3d_tensor_reshape_and_op_parity.md)
- [3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation](../experiments/cap_3d_transformer_margin_saturation.md)
- [Clean Oracle-Free v2 4-Step DDGAN Bimodal Chain](../experiments/ddgan_bimodal_chain_v2.md)
- [Five-Word Discrete Vocabulary Joint BiGAN Smoke (1800s Wall Cap)](../experiments/five_word_joint_smoke_1800s.md)
- [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](../experiments/fl_law1_highd_rank_d32_v2.md)
- [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](../experiments/fl_law1_noisy_atomic_codebook_v2.md)
- [Law 3A Probe v2: Pure High-D Non-Local Orphan Transport in Haar-Rotated R^32](../experiments/fl_law3_highd_orphan_d32_v2.md)
- [Aligned Law 3.2 Probe (v2): Haar-Rotated Multi-Scale 6:1 Skewed 5-Mode Subspace in R^64 + 62D Nuisance](../experiments/fl_law3_metric_intrinsic_d64_v2.md)
- [Aligned Law 3.2 Probe (v3): Haar-Rotated R^32 Multi-Scale Core + Distant 8% Orphan](../experiments/fl_law3_metric_orphan_d32_v3.md)
- [Law 4.1/4.3 Probe: 1% Minority Mode Inside Saturating 3*tanh Rail](../experiments/fl_law41_trust_rare1pct_tanh.md)
- [Law 4.2/4.5 Probe v2: 8-Block ResBN & Isomorphic 4D Conv2d 1x1 Twin (Absolute Parity)](../experiments/fl_law42_deep_resbn_and_conv1x1_v2.md)
- [Law 4.2 Probe: Swapped Depth Asymmetry (Shallow G vs Deep 16L Critic)](../experiments/fl_law42_swap_deep_critic_16l.md)
- [Aligned Law 4.2 Probe (v3): Precision-Isomorphic 8-Block ResBN Linear vs Conv2d 1x1 Twins (width=32)](../experiments/fl_law4_cond_resbn_conv1x1_v3.md)
- [Aligned Law 4.2 Probe (v2): 16-Layer Skip-Free Deep Critic with Trajectory Peak Valley ROC-AUC](../experiments/fl_law4_cond_swap_deep_critic_v2.md)
- [Aligned Law 4.2 Probe (v3): 16-Layer Skip-Free Deep Critic with Paired Standalone Valley Arm](../experiments/fl_law4_cond_swap_deep_critic_v3.md)
- [Aligned Law 4.1a Probe: Narrow-vs-Wide 16x Kreiss Rare-1% Saturated Tanh Rail](../experiments/fl_law4_narrow_trust_kreiss.md)
- [Law 5 tests of convergence, optimizer memory and energy to reach quality](../experiments/fl_law5_energy_action_frontier.md)
- [Global Minima: Computable 6-Vertex Linear Program Polytope Manifold](../experiments/global_minima_lp_polytope.md)
- [100-Mode Grid 14k Endurance Continuation](../experiments/grid100_14k.md)
- [100-Mode Grid with Deep 16-Layer Skip-Free MLP (10,000-Step Steady-State Budget)](../experiments/grid100_mlp16_10k.md)
- [100-Mode Grid with Clean Un-Neutered 16-Block ResNet + Scaled Tanh (v2)](../experiments/grid100_res16_scaled_tanh_v2.md)
- [100-Mode Grid with 16-Block ResNet + Tanh](../experiments/grid100_res16_tanh.md)
- [Updates to sustained 25-mode grid quality on RTX A6000](../experiments/grid25_convergence_efficiency.md)
- [Physical GPU energy through confirmed 25-mode quality](../experiments/grid25_energy_to_quality.md)
- [8x8 Procedural Images: Four Bar Positions](../experiments/img_bars4.md)
- [8x8 Procedural Images: Four Bar Positions (Residual-Upsample Width-16, recipe_owned_v1)](../experiments/img_bars4_residual16_v2.md)
- [8x8 Procedural Images: Four Corner Blobs](../experiments/img_blobs4.md)
- [8x8 Procedural Images: Two Photometric Intensity Levels](../experiments/img_intensity2.md)
- [8x8 Procedural Images: Horizontal vs Vertical Stripes](../experiments/img_stripes2.md)
- [Matched hexagonal codebook recovery at zero and positive jitter](../experiments/matched_hex_codebook_noise.md)
- [Particle AE-GAN Multimodal Reconstruction & Generation](../experiments/model_ae_gan_multimodal.md)
- [Particle Autoencoder 4-Corner Reconstruction](../experiments/model_ae_reconstruction.md)
- [Public-API 3-Pair MisGAN on 4-Mode 8D Block-Masked Data](../experiments/model_misgan_four_mode.md)
- [Public-API 3-Pair MisGAN v2 on 4-Mode 8D Block-Masked Data (Recipe-Owned prior_lr_mult)](../experiments/model_misgan_four_mode_v2.md)
- [Particle VAE (Categorical Posterior) Fidelity & KL Identity](../experiments/model_vae_categorical.md)
- [Particle VAE (Hard-Assigned Posterior) Fidelity & KL Identity](../experiments/model_vae_hard.md)
- [Extreme Nash Imbalance: >600x Overpowered Tilted Critic (D >> G)](../experiments/nash_overpowered_critic_ring16.md)
- [Extreme Nash Imbalance: >600x Overpowered Generator (G >> D)](../experiments/nash_overpowered_generator_ring16.md)
- [Extreme Nash Imbalance on Unequal-Width 4-Mode Mixture](../experiments/nash_unequal_width_hostile_imbalance.md)
- [16-Mode Ring Continuous Joint BiGAN](../experiments/ring16_bigan_continuous.md)
- [8-Mode Ring Standalone Long-Horizon Endurance (200+1200+300)](../experiments/ring_extension_v2.md)
- [Three Rotated Anisotropic Ellipses](../experiments/vector_anisotropic.md)
- [Unequal-Width 4-Corner Mixture (4.3x Scale Spread)](../experiments/vector_unequal_width.md)
