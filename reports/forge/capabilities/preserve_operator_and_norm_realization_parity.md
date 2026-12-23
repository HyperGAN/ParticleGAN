<!-- Generated Forge capability guide -->

# Do equivalent layers learn the same way?

[All questions](README.md) · [Operator-Class, Normalization & 1D-Affine Realization Parity](../LAWS_HUB.md#cap-preserve_operator_and_norm_realization_parity) · [Law 4.1b](../LAWS_HUB.md#law4_bn_conv) · [Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)

**Prediction.** A dense layer and a 1×1 convolution can compute the same function initially. An update that depends on how the weights are stored can make their features drift apart.

**What the controls tell us.** For eight updates the diagnostic compares how hidden features and outputs change on the same inputs. It requires movement from both generator and critic, since two frozen copies would agree perfectly.

**Open question.** If the output distributions agree, do corresponding inputs still produce the same changes inside each network?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · No measured result

[`unified-v21` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[UNKNOWN](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_3d_tensor_reshape_and_op_parity)** · [3D &#91;B,16,16&#93; Conv1d(k=1) vs Flat &#91;B,256&#93; Linear Isomorphic Parity](../experiments/cap_3d_tensor_reshape_and_op_parity.md)

<a name="family-axiom"></a>

### Axiom · No measured result

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity)** · [3D &#91;B,16,16&#93; Conv1d(k=1) vs Flat &#91;B,256&#93; Linear Isomorphic Parity](../experiments/cap_3d_tensor_reshape_and_op_parity.md)

<a name="family-wfr_core"></a>

### WFR-Core · No measured result

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity)** · [3D &#91;B,16,16&#93; Conv1d(k=1) vs Flat &#91;B,256&#93; Linear Isomorphic Parity](../experiments/cap_3d_tensor_reshape_and_op_parity.md)

<a name="family-empf"></a>

### EMPF · No measured result

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity)** · [3D &#91;B,16,16&#93; Conv1d(k=1) vs Flat &#91;B,256&#93; Linear Isomorphic Parity](../experiments/cap_3d_tensor_reshape_and_op_parity.md)

<a name="family-r1r2"></a>

### R1/R2 · No measured result

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity)** · [3D &#91;B,16,16&#93; Conv1d(k=1) vs Flat &#91;B,256&#93; Linear Isomorphic Parity](../experiments/cap_3d_tensor_reshape_and_op_parity.md)

<a name="family-bcap-pure"></a>

### BCAP · No measured result

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity)** · [3D &#91;B,16,16&#93; Conv1d(k=1) vs Flat &#91;B,256&#93; Linear Isomorphic Parity](../experiments/cap_3d_tensor_reshape_and_op_parity.md)

<a name="family-k3p"></a>

### K3P · No measured result

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity)** · [3D &#91;B,16,16&#93; Conv1d(k=1) vs Flat &#91;B,256&#93; Linear Isomorphic Parity](../experiments/cap_3d_tensor_reshape_and_op_parity.md)

<a name="family-ka2"></a>

### KA2 · No measured result

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity)** · [3D &#91;B,16,16&#93; Conv1d(k=1) vs Flat &#91;B,256&#93; Linear Isomorphic Parity](../experiments/cap_3d_tensor_reshape_and_op_parity.md)

<a name="family-bispf"></a>

### BISPF · No measured result

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity)** · [3D &#91;B,16,16&#93; Conv1d(k=1) vs Flat &#91;B,256&#93; Linear Isomorphic Parity](../experiments/cap_3d_tensor_reshape_and_op_parity.md)

<a name="family-rhbi"></a>

### RHBI · No measured result

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity)** · [3D &#91;B,16,16&#93; Conv1d(k=1) vs Flat &#91;B,256&#93; Linear Isomorphic Parity](../experiments/cap_3d_tensor_reshape_and_op_parity.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · No measured result

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity)** · [3D &#91;B,16,16&#93; Conv1d(k=1) vs Flat &#91;B,256&#93; Linear Isomorphic Parity](../experiments/cap_3d_tensor_reshape_and_op_parity.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity)** · [3D &#91;B,16,16&#93; Conv1d(k=1) vs Flat &#91;B,256&#93; Linear Isomorphic Parity](../experiments/cap_3d_tensor_reshape_and_op_parity.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity)** · [3D &#91;B,16,16&#93; Conv1d(k=1) vs Flat &#91;B,256&#93; Linear Isomorphic Parity](../experiments/cap_3d_tensor_reshape_and_op_parity.md)

## Direct tests outside the active matrix

These tests isolate the capability but do not contribute to the family counts.

- [Matched function updates in residual Linear and Conv2d twins](../experiments/operator_parity_residual_rmsnorm_v1.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [DCGAN quality and speed with batch normalization and batches of 256](../experiments/bn_dcgan_rgb32_b256_diagnostic.md)
- [Attention-Bound 3D Sequence Transformer Probe-Count Efficiency](../experiments/cap_3d_seq_probe_efficiency.md)
- [3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation](../experiments/cap_3d_transformer_margin_saturation.md)
- [Aligned Law 2.1 Probe (v3): GroupNorm + Patch-4 ViT 32x32 RGB Sprites with Whitened Slope & Gauge](../experiments/fl_law2_deriv_gn_vit_sprites_v3.md)
- [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)
- [Law 2 Probe v2: 32x32 RGB Sprites with ResNet+GroupNorm + ViT Critic (1600 Steps)](../experiments/fl_law2_groupnorm_and_vit_sprites_v2.md)
- [Law 4.2/4.5 Probe v2: 8-Block ResBN & Isomorphic 4D Conv2d 1x1 Twin (Absolute Parity)](../experiments/fl_law42_deep_resbn_and_conv1x1_v2.md)
- [Aligned Law 4.1b Probe: Compact 16x16x3 Radford BN-DCGAN Operator Stability](../experiments/fl_law4_bn_conv_stability.md)
- [Aligned Law 4.2 Probe (v3): Precision-Isomorphic 8-Block ResBN Linear vs Conv2d 1x1 Twins (width=32)](../experiments/fl_law4_cond_resbn_conv1x1_v3.md)
- [Aligned Law 4.1/4.3 Probe: Narrow-vs-Wide 16x Kreiss Rare-Rail Twin & 16x16 Radford BN-DCGAN](../experiments/fl_law4_realize_width_trust_kreiss.md)
- [Law 5 tests of convergence, optimizer memory and energy to reach quality](../experiments/fl_law5_energy_action_frontier.md)
- [8x8 Procedural Images: Four Bar Positions](../experiments/img_bars4.md)
- [8x8 Procedural Images: Four Bar Positions (Residual-Upsample Width-16, recipe_owned_v1)](../experiments/img_bars4_residual16_v2.md)
- [8x8 Procedural Images: Four Corner Blobs](../experiments/img_blobs4.md)
- [8x8 Procedural Images: Two Photometric Intensity Levels](../experiments/img_intensity2.md)
- [8x8 Procedural Images: Horizontal vs Vertical Stripes](../experiments/img_stripes2.md)
- [8x8 Continuous Patch-Shift Latent Interpolation](../experiments/interp_img_patch_shift.md)
- [Stretch: Compound 3D &#91;B,32,16&#93; Zero-Norm 1D-RoPE Transformer Sequence ByteGAN](../experiments/seq3d_bytegan_transformer_stretch.md)
