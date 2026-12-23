<!-- Generated Forge capability guide -->

# Does the critic’s slope penalty give a gradient of the right size and direction?

[All questions](README.md) · [Unbiased Mixed Second-Order Derivative Faithfulness](../LAWS_HUB.md#cap-preserve_mixed_derivative_faithfulness) · [Law 2.3](../LAWS_HUB.md#law2_deriv) · [Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Estimation bias](../../../docs/theory-laws.md#principle-b-plug-in-bias--finite-sample-nonlinear-estimation-plug-in-bias)

**Prediction.** A missing factor can multiply the effect of a penalty on every weight while preserving the direction of the update.

**What the controls tell us.** The R1/R2 diagnostic compares the full gradient with a double-precision reference at the same inputs and weights. It checks direction, magnitude and relative error across the vector. Multiplying every component by 100 preserves direction but fails the magnitude check.

**Open question.** If the directions agree, is the entire gradient off by one factor or do individual weights disagree?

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

- [Direction and magnitude of the live R1/R2 penalty gradient](../experiments/mixed_derivative_r1r2.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Attention-Bound 3D Sequence Transformer Probe-Count Efficiency](../experiments/cap_3d_seq_probe_efficiency.md)
- [Aligned Law 2.1 Probe (v3): GroupNorm + Patch-4 ViT 32x32 RGB Sprites with Whitened Slope & Gauge](../experiments/fl_law2_deriv_gn_vit_sprites_v3.md)
- [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)
- [Law 2 Probe v2: 32x32 RGB Sprites with ResNet+GroupNorm + ViT Critic (1600 Steps)](../experiments/fl_law2_groupnorm_and_vit_sprites_v2.md)
- [Aligned Law 4.2 Probe: Scale-Matched 1e-4 vs 1e+3 Twins & 4-Bit NVFP4 Software Quantization](../experiments/fl_law4_cond_scale_shock_and_nvfp4.md)
- [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)
