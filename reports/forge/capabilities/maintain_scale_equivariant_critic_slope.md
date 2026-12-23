<!-- Generated Forge capability guide -->

# Does changing units alter the critic’s feedback?

[All questions](README.md) · [Scale-Equivariant Critic Slope & Logit Gauge Stability](../LAWS_HUB.md#cap-maintain_scale_equivariant_critic_slope) · [Law 2.1](../LAWS_HUB.md#law2_slope) · [Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)

**Prediction.** Stretching coordinates eightfold should divide the slope by eight at matching locations if the critic represents the same scoring function in the new units.

**What the controls tell us.** The diagnostic compares two independently trained critics at 289 matching points after adjusting slopes for units. A lower bound on each median slope rules out flat critics. Separate checks catch large shifts in average scores.

**Open question.** Do the two critics agree point by point, or only once their slopes are averaged?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · No measured result

[`unified-v21` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[UNKNOWN](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_3d_transformer_margin_saturation)** · [3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation](../experiments/cap_3d_transformer_margin_saturation.md)

<a name="family-axiom"></a>

### Axiom · No measured result

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation)** · [3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation](../experiments/cap_3d_transformer_margin_saturation.md)

<a name="family-wfr_core"></a>

### WFR-Core · No measured result

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation)** · [3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation](../experiments/cap_3d_transformer_margin_saturation.md)

<a name="family-empf"></a>

### EMPF · No measured result

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation)** · [3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation](../experiments/cap_3d_transformer_margin_saturation.md)

<a name="family-r1r2"></a>

### R1/R2 · No measured result

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation)** · [3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation](../experiments/cap_3d_transformer_margin_saturation.md)

<a name="family-bcap-pure"></a>

### BCAP · No measured result

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation)** · [3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation](../experiments/cap_3d_transformer_margin_saturation.md)

<a name="family-k3p"></a>

### K3P · No measured result

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation)** · [3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation](../experiments/cap_3d_transformer_margin_saturation.md)

<a name="family-ka2"></a>

### KA2 · No measured result

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation)** · [3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation](../experiments/cap_3d_transformer_margin_saturation.md)

<a name="family-bispf"></a>

### BISPF · No measured result

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation)** · [3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation](../experiments/cap_3d_transformer_margin_saturation.md)

<a name="family-rhbi"></a>

### RHBI · No measured result

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation)** · [3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation](../experiments/cap_3d_transformer_margin_saturation.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · No measured result

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation)** · [3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation](../experiments/cap_3d_transformer_margin_saturation.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation)** · [3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation](../experiments/cap_3d_transformer_margin_saturation.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation)** · [3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation](../experiments/cap_3d_transformer_margin_saturation.md)

## Direct tests outside the active matrix

These tests isolate the capability but do not contribute to the family counts.

- [Paired-scale critic slope and logit gauge](../experiments/cap_paired_scale_critic.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [DCGAN quality and speed with batch normalization and batches of 256](../experiments/bn_dcgan_rgb32_b256_diagnostic.md)
- [High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity](../experiments/cap_3d_discrete_cond_diversity.md)
- [Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival](../experiments/cap_3d_sparse_critic_revival.md)
- [3D &#91;B,16,16&#93; Conv1d(k=1) vs Flat &#91;B,256&#93; Linear Isomorphic Parity](../experiments/cap_3d_tensor_reshape_and_op_parity.md)
- [High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)](../experiments/cap_cond_carrier_lockdown.md)
- [B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting](../experiments/cap_cond_fiber_bipolar_det.md)
- [Conditional critic test](../experiments/cap_cond_finite_sample_memorization.md)
- [Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling](../experiments/cap_cond_secant_and_thermal.md)
- [Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](../experiments/cap_curved_normal_dissipation.md)
- [Original critic test](../experiments/cap_finite_sample_critic_memorization.md)
- [High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512)](../experiments/cap_highd_cond_fiber_bank.md)
- [Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](../experiments/cap_pure_adversarial_rotation.md)
- [Small-batch critic test](../experiments/cap_small_batch_critic_generalization.md)
- [Conditional Projection GAN on Overlapping Classes](../experiments/cgan_overlapping_classes.md)
- [Aligned Law 2.1 Probe (v3): GroupNorm + Patch-4 ViT 32x32 RGB Sprites with Whitened Slope & Gauge](../experiments/fl_law2_deriv_gn_vit_sprites_v3.md)
- [Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness](../experiments/fl_law2_deriv_smooth_vit.md)
- [Aligned Law 2.2 Probe (v2): Codim-1 Pure-Adversarial Circle with Non-Canceling Normal Dissipation](../experiments/fl_law2_dissip_codim1_v2.md)
- [Law 2 Probe v2: 32x32 RGB Sprites with ResNet+GroupNorm + ViT Critic (1600 Steps)](../experiments/fl_law2_groupnorm_and_vit_sprites_v2.md)
- [Law 4.2 Probe: Swapped Depth Asymmetry (Shallow G vs Deep 16L Critic)](../experiments/fl_law42_swap_deep_critic_16l.md)
- [Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence](../experiments/fl_law44_two_scale_stationary.md)
- [Aligned Law 4.1b Probe: Compact 16x16x3 Radford BN-DCGAN Operator Stability](../experiments/fl_law4_bn_conv_stability.md)
- [Aligned Law 4.2 Probe: Scale-Matched 1e-4 vs 1e+3 Twins & 4-Bit NVFP4 Software Quantization](../experiments/fl_law4_cond_scale_shock_and_nvfp4.md)
- [Aligned Law 4.2 Probe (v2): 16-Layer Skip-Free Deep Critic with Trajectory Peak Valley ROC-AUC](../experiments/fl_law4_cond_swap_deep_critic_v2.md)
- [Aligned Law 4.2 Probe (v3): 16-Layer Skip-Free Deep Critic with Paired Standalone Valley Arm](../experiments/fl_law4_cond_swap_deep_critic_v3.md)
- [Aligned Law 4.1/4.3 Probe: Narrow-vs-Wide 16x Kreiss Rare-Rail Twin & 16x16 Radford BN-DCGAN](../experiments/fl_law4_realize_width_trust_kreiss.md)
- [1D Gaussian Sustained Acquisition & Settling (5-Check Terminal KS)](../experiments/gaussian1d_smoke_v2.md)
- [100-Mode 10x10 Gaussian Grid](../experiments/grid100.md)
- [8x8 Procedural Images: Four Bar Positions](../experiments/img_bars4.md)
- [8x8 Procedural Images: Four Bar Positions (Residual-Upsample Width-16, recipe_owned_v1)](../experiments/img_bars4_residual16_v2.md)
- [8x8 Procedural Images: Four Corner Blobs](../experiments/img_blobs4.md)
- [8x8 Procedural Images: Two Photometric Intensity Levels](../experiments/img_intensity2.md)
- [8x8 Procedural Images: Horizontal vs Vertical Stripes](../experiments/img_stripes2.md)
- [8x8 Continuous Patch-Shift Latent Interpolation](../experiments/interp_img_patch_shift.md)
- [Extreme Nash Imbalance: >600x Overpowered Tilted Critic (D >> G)](../experiments/nash_overpowered_critic_ring16.md)
- [Extreme Nash Imbalance on Unequal-Width 4-Mode Mixture](../experiments/nash_unequal_width_hostile_imbalance.md)
- [Scalar Gaussian FP32 Precision Control](../experiments/precision_gaussian_fp32.md)
- [16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)](../experiments/ring16_acquisition_v2.md)
- [100-Mode Rotated Gaussian Grid](../experiments/rotated100.md)
- [Stretch: Compound 3D &#91;B,32,16&#93; Zero-Norm 1D-RoPE Transformer Sequence ByteGAN](../experiments/seq3d_bytegan_transformer_stretch.md)
- [Combined LoRA slider test with two examples per update](../experiments/slider_adapter_combined_stretch.md)
- [100-Mode Staggered Hex-Like Gaussian Grid](../experiments/staggered100.md)
- [Law 3A Isolation: Stationary Beyond-Horizon Init Across 42.4-Sigma Valley (G = Identity)](../experiments/t3_iso_beyond_horizon_init.md)
- [Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity)](../experiments/t3_iso_scale_mass_8x.md)
- [Overlapping Bimodal Cloud (Unidentifiable Components)](../experiments/vector_overlap.md)
- [Continuous Curved 2D Spiral Manifold](../experiments/vector_spiral.md)
- [Origin Point-Mass under Tanh Generator](../experiments/zero_tanh_smoke.md)
