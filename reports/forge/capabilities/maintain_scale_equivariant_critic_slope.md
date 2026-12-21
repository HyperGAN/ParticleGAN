<!-- Generated Forge capability guide -->

# Does changing units alter the critic’s feedback?

[All questions](README.md) · [Scale-Equivariant Critic Slope & Logit Gauge Stability](../LAWS_HUB.md#cap-maintain_scale_equivariant_critic_slope) · [Law 2.1](../LAWS_HUB.md#law2_slope) · [Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)

**Prediction.** Stretching coordinates eightfold should divide the slope by eight at matching locations if the critic represents the same scoring function in the new units.

**What the controls tell us.** The diagnostic compares two independently trained critics at 289 matching points after adjusting slopes for units. A lower bound on each median slope rules out flat critics. Separate checks catch large shifts in average scores.

**Open question.** Do the two critics agree point by point, or only once their slopes are averaged?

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

- [Paired-scale critic slope and logit gauge](../experiments/cap_paired_scale_critic.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [DCGAN quality and speed with batch normalization and batches of 256](../experiments/bn_dcgan_rgb32_b256_diagnostic.md)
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
- [Combined LoRA slider test with two examples per update](../experiments/slider_adapter_combined_stretch.md)
- [100-Mode Staggered Hex-Like Gaussian Grid](../experiments/staggered100.md)
- [Law 3A Isolation: Stationary Beyond-Horizon Init Across 42.4-Sigma Valley (G = Identity)](../experiments/t3_iso_beyond_horizon_init.md)
- [Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity)](../experiments/t3_iso_scale_mass_8x.md)
- [Overlapping Bimodal Cloud (Unidentifiable Components)](../experiments/vector_overlap.md)
- [Continuous Curved 2D Spiral Manifold](../experiments/vector_spiral.md)
- [Origin Point-Mass under Tanh Generator](../experiments/zero_tanh_smoke.md)
