<!-- Generated Forge capability guide -->

# Do equivalent layers learn the same way?

[All questions](README.md) · [Operator-Class, Normalization & 1D-Affine Realization Parity](../LAWS_HUB.md#cap-preserve_operator_and_norm_realization_parity) · [Law 4.1b](../LAWS_HUB.md#law4_bn_conv) · [Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)

**Prediction.** A dense layer and a 1×1 convolution can compute the same function initially. An update that depends on how the weights are stored can make their features drift apart.

**What the controls tell us.** For eight updates the diagnostic compares how hidden features and outputs change on the same inputs. It requires movement from both generator and critic, since two frozen copies would agree perfectly.

**Open question.** If the output distributions agree, do corresponding inputs still produce the same changes inside each network?

<a name="family-unified"></a>
<a name="family-axiom"></a>
<a name="family-wfr_core"></a>
<a name="family-empf"></a>
<a name="family-r1r2"></a>
<a name="family-bcap-pure"></a>
<a name="family-k3p"></a>
<a name="family-ka2"></a>
<a name="family-bispf"></a>
<a name="family-rhbi"></a>
<a name="family-release07-gan-v3"></a>
<a name="family-atlas"></a>
<a name="family-e22"></a>

## Direct tests by family

**No active test isolates this capability.** Diagnostic work can inform the question. There is no family score in the [matrix](../technique-inventory.md#capability-matrix).

## Direct tests outside the active matrix

These tests isolate the capability but do not contribute to the family counts.

- [Matched function updates in residual Linear and Conv2d twins](../experiments/operator_parity_residual_rmsnorm_v1.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [DCGAN quality and speed with batch normalization and batches of 256](../experiments/bn_dcgan_rgb32_b256_diagnostic.md)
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
