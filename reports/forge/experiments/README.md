<!-- Generated Forge experiment catalog — regenerate via `python -m experiments.forge.experiment_docs` -->

[← Leaderboard](../technique-inventory.md) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Unresolved Problems](../problems.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/)

# ParticleGAN Forge Experiment Catalog

Complete index of all **119** base Forge benchmark tasks (`86` in the fixed full-suite denominator, `27` in `aligned-laws-v5`, `27` in `aligned-laws-v4`, `24` in `aligned-laws-v3`, `0` in `four-laws-adherence-v1`, `4` DCGAN scaling workloads). Every experiment has a dedicated page with plain-English intuition, common failure modes, a deterministic target-geometry SVG schematic, a Mermaid pipeline diagram, numerical gates, and recorded family outcomes.

> [!NOTE]
> **Provisional & Evolving Laws:** This law taxonomy is a living scientific framework derived from current mathematical and empirical audits. Individual laws may be refined, split, merged, or replaced as new counterexamples and evidence emerge.

## Browse by Law

| Law | Fundamental Question | Experiments | Explore |
| --- | --- | ---: | --- |
| **[Law 1: Representational & Chart Economy](../LAWS_HUB.md#law1)** | Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation? | 65 | [Laws Hub](../LAWS_HUB.md#law1) |
| **[Law 2: Potential Force & Dissipation Geometry](../LAWS_HUB.md#law2)** | Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation? | 55 | [Laws Hub](../LAWS_HUB.md#law2) |
| **[Law 3: Observation, Metric & Fiber Identifiability](../LAWS_HUB.md#law3)** | Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers? | 50 | [Laws Hub](../LAWS_HUB.md#law3) |
| **[Law 4: Realizable, Conditioned, Contractive Dynamics](../LAWS_HUB.md#law4)** | Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion? | 66 | [Laws Hub](../LAWS_HUB.md#law4) |
| **[Law 5: Finite-Action Physical Work Efficiency](../LAWS_HUB.md#law5)** | Does the learning system minimize finite-horizon physical energy-to-quality (J-to-Q) and amortized suite work per pass without sacrificing mathematical validity? | 14 | [Laws Hub](../LAWS_HUB.md#law5) |

## Browse by Tier (`discriminator_stability` & Specialized Suites)

### Tier 1 (`discriminator_stability`) (21)

| Experiment | Laws | Role / Suite | Steps | Intuition |
| --- | --- | --- | ---: | --- |
| [`cap_3d_discrete_cond_diversity`](cap_3d_discrete_cond_diversity.md) — Capability Probe: High-Cardinality Multi-Token Discrete-Conditioned 3D Diversity | Law 2.1, Law 3.3a | `T1 required` | `1200` | Paired 3D [B, 16, 16] Sequence Transformer conditional-diversity probe contrasting high-cardinality int64[B... |
| [`cap_3d_tensor_reshape_and_op_parity`](cap_3d_tensor_reshape_and_op_parity.md) — Capability Probe: 3D [B,16,16] Conv1d(k=1) vs Flat [B,256] Linear Isomorphic Parity | Law 1.1a, Law 2.1, Law 4.1b | `T1 required` | `800` | Exact isomorphic twin probe pairing a native 3D [B, 16, 16] Conv1d(k=1) + RMSNorm + SiLU generator and crit... |
| [`cap_3d_transformer_margin_saturation`](cap_3d_transformer_margin_saturation.md) — Capability Probe: 3D Zero-Norm 1D-RoPE Transformer Critic Scale & Margin Saturation | Law 1.1a, Law 2.1, Law 4.1b | `T1 required` | `1200` | Paired scale-equivariance probe on a pure zero-norm 1D-RoPE Sequence Transformer critic (0 Conv2d, 0 LayerN... |
| [`cap_cond_carrier_lockdown`](cap_cond_carrier_lockdown.md) — Capability Probe: High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D) | Law 2.1, Law 3.3a, Law 4.2 | `T1 required` | `1200` | Paired 64D conditional high-SNR carrier probe isolating premature optimizer step-scale lockdown: Arm A trai... |
| [`cap_cond_fiber_bipolar_det`](cap_cond_fiber_bipolar_det.md) — Capability Probe: B=2 Deterministic High-D Conditional Fiber Bipolar z-Splitting | Law 2.1, Law 3.3a | `T1 required` | `1200` | Paired 512D high-SNR (13.7x) B=2 deterministic conditional edit probe (Arm A shared constant edit, Arm B st... |
| [`cap_cond_secant_and_thermal`](cap_cond_secant_and_thermal.md) — Capability Probe: Conditional 2-Arg, Hook-Injected Secant Trust & Thermal Settling | Law 2.1, Law 3.3a, Law 4.1a, Law 4.2 | `T1 required` | `1600` | Three-arm synchronous functional-trust and equilibrium-settling probe combining: (A) a 2-arg conditional st... |
| [`cap_curved_normal_dissipation`](cap_curved_normal_dissipation.md) — Capability Probe: Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R) | Law 1.2, Law 2.1, Law 2.2 | `T1 stretch` | `1000` | Simple two-arm public-API toy probe isolating curved-manifold equilibrium normal-bundle dissipation on S^1_... |
| [`cap_pure_adversarial_rotation`](cap_pure_adversarial_rotation.md) — Capability Probe: Pure Adversarial Symplectic Rotational Contraction (Zero-OT) | Law 2.1, Law 2.2, Law 4.3 | `T1 stretch` | `800` | Simple two-arm public-API toy probe isolating pure adversarial symplectic rotational contraction without di... |
| [`cap_temporal_shock_and_cold_wakeup`](cap_temporal_shock_and_cold_wakeup.md) — Capability Probe: Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup | Law 4.2 | `T1 stretch` | `1000` | Explicitly scoped non-stationary two-arm public-API toy probe (strictly outside stationary views, 100% outp... |
| [`clockfree_audit_measurement_v1`](clockfree_audit_measurement_v1.md) — Clock-Free & Restart Invariance Measurement | Law 4.2 | `T1 required` | `24` | Diagnostic measurement version of `clockfree_audit` that executes all four clock/restart parity perturbatio... |
| [`gaussian1d_smoke_v2`](gaussian1d_smoke_v2.md) — 1D Gaussian Sustained Acquisition & Settling (5-Check Terminal KS) | Law 2.1, Law 4.2, Law 4.3 | `T1 required · AL5:prerequisite · AL4:prerequisite · AL3:prerequisite` | `1000` | Tier-1 1D Gaussian sanity and stationary settling gate on N(2, 0.5^2) over 1,000 updates: requires the fina... |
| [`img_stripes2`](img_stripes2.md) — 8x8 Procedural Images: Horizontal vs Vertical Stripes | Law 1.1a, Law 1.2, Law 2.1, Law 4.1b | `T1 required` | `600` | Smallest convolutional image transfer test: learn both 8x8 stripe orientations (horizontal and vertical) us... |
| [`interp_sparse_arc`](interp_sparse_arc.md) — Sparse 16-Particle 270-Degree Arc Interpolation | Law 1.2 | `T1 required` | `900` | Scores how many unseen chord points lie on a 270-degree circular arc, how many arc bins the endpoints and i... |
| [`model_ae_gan_multimodal`](model_ae_gan_multimodal.md) — Particle AE-GAN Multimodal Reconstruction & Generation | Law 1.1a, Law 3.3b, Law 4.1a, Law 4.3 | `T1 required` | `1200` | Combines particle-AE reconstruction with adversarial generation on 4 corner Gaussians, requiring both accur... |
| [`model_ae_reconstruction`](model_ae_reconstruction.md) — Particle Autoencoder 4-Corner Reconstruction | Law 1.1a, Law 3.3b, Law 4.1a | `T1 required` | `1200` | Tier-1 public-API model check: reconstruct four noisy corner Gaussians through deterministic particle-AE ro... |
| [`model_vae_categorical`](model_vae_categorical.md) — Particle VAE (Categorical Posterior) Fidelity & KL Identity | Law 1.1a, Law 3.3b, Law 4.3 | `T1 required` | `1200` | Tests a genuine particle VAE with categorical posterior routing on two separated modes: requires low recons... |
| [`model_vae_hard`](model_vae_hard.md) — Particle VAE (Hard-Assigned Posterior) Fidelity & KL Identity | Law 1.1a, Law 3.3b, Law 4.3 | `T1 required` | `1200` | Hard-assignment counterpart to `model_vae_categorical`, testing whether discrete hard posterior routing sti... |
| [`ring16_acquisition_v2`](ring16_acquisition_v2.md) — 16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals) | Law 1.1a, Law 2.1 | `T1 required` | `1600` | Core Tier-1 multimodal acquisition test upgraded to Protocol v4 4-sigma core covariance + 3-sigma spill gat... |
| [`t3_iso_beyond_horizon_init`](t3_iso_beyond_horizon_init.md) — Law 3A Isolation: Stationary Beyond-Horizon Init Across 42.4-Sigma Valley (G = Identity) | Law 2.1, Law 3.2 | `T1 stretch` | `800` | Stationary companion to t3_iso_scale_mass_8x (replacing mid-run shift t3_iso_horizon_saddle_shift): with G... |
| [`t3_iso_scale_mass_8x`](t3_iso_scale_mass_8x.md) — Law 3A Isolation: 8x Width & 6x Mass Disparity (G = Identity) | Law 2.1, Law 3.2 | `T1 required` | `800` | The identity generator exposes the particle cloud directly. The task probes four component widths spanning... |
| [`zero_tanh_smoke`](zero_tanh_smoke.md) — Origin Point-Mass under Tanh Generator | Law 2.1, Law 4.1a | `T1 required · AL5:prerequisite · AL4:prerequisite · AL3:prerequisite` | `1000` | Tests whether a 2D generator ending in a bounded `tanh` activation can contract cleanly onto the origin Dir... |

### Tier 2 (`discriminator_stability`) (49)

| Experiment | Laws | Role / Suite | Steps | Intuition |
| --- | --- | --- | ---: | --- |
| [`ae_ddgan_bimodal_chain_v2`](ae_ddgan_bimodal_chain_v2.md) — Clean Oracle-Free v2 AE + 4-Step DDGAN Bimodal Chain | Law 1.1a, Law 3.3a, Law 3.3b, Law 4.3 | `T2 stretch` | `5000` | Clean oracle-free v2 AE-DDGAN bimodal chain coupling a learned particle autoencoder with four public DDGAN... |
| [`ae_ddgan_gaussian_chain_v2`](ae_ddgan_gaussian_chain_v2.md) — Clean Oracle-Free v2 AE + 4-Step DDGAN Gaussian Chain | Law 1.1a, Law 3.3a, Law 3.3b, Law 4.3 | `T2 required` | `2500` | Clean oracle-free v2 AE-DDGAN Gaussian chain coupling a learned particle autoencoder with four public DDGAN... |
| [`bn_dcgan_rgb32_b256_diagnostic`](bn_dcgan_rgb32_b256_diagnostic.md) — DCGAN quality and speed with batch normalization and batches of 256 | Law 2.1, Law 3.2, Law 4.1b, Law 4.3, Law 5.1 | `T2 required · AL5:anchor · AL4:anchor · AL3:anchor` | `1200` | Can a BatchNorm DCGAN learn all ten classes of 32×32 RGB scenes in 1,200 updates? Compare its generated ima... |
| [`bytegan_hypercube8`](bytegan_hypercube8.md) — ByteGAN: 256-Mode 8D Binary Hypercube Codebook | Law 1.1a, Law 1.2 | `T2 required · AL5:anchor · AL4:anchor · AL3:anchor` | `4000` | Tests exact discrete atomic bijection on all 256 uniform uint8 bytes encoded at the corners of {-1, +1}^8 u... |
| [`cap_3d_discrete_thermal_settling`](cap_3d_discrete_thermal_settling.md) — Capability Probe: Discrete-Conditioned 3D [B,16,8] (128D) Equilibrium Settling | Law 3.3a, Law 4.2 | `T2 stretch` | `1200` | Three-arm equilibrium-settling invariance probe on low-rank correlated 4D-in-128D 3D [B, 16, 8] (128D > 64)... |
| [`cap_3d_mixed_cond_stratum_scaling`](cap_3d_mixed_cond_stratum_scaling.md) — Capability Probe: Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling | Law 3.3a, Law 5.1 | `T2 stretch` | `280` | Paired native 3D [B, 3, 4] (12D) mixed continuous (c_cont in R^2) plus 2-token discrete (c_disc in int64[B,... |
| [`cap_3d_seq_probe_efficiency`](cap_3d_seq_probe_efficiency.md) — Capability Probe: Attention-Bound 3D Sequence Transformer Probe-Count Efficiency | Law 2.3, Law 4.1b, Law 5.1 | `T2 stretch` | `800` | Paired below-vs-above-1024D compute-efficiency and exact-AD fidelity probe on a 4-class discrete-conditione... |
| [`cap_3d_small_strata_dispersion`](cap_3d_small_strata_dispersion.md) — Capability Probe: Small-Stratum (dim <= 64, n_c = 4) Discrete 3D Conditional Dispersion | Law 3.3a | `T2 stretch` | `800` | Native 3D [B, 4, 6] (24D <= 64) discrete-conditioned probe with K = 16 classes sampled at B = 64 (mean n_c... |
| [`cap_3d_sparse_critic_revival`](cap_3d_sparse_critic_revival.md) — Capability Probe: Sparse High-D 3D & Flat One-Hot Critic Non-Degeneracy Revival | Law 2.1, Law 3.3a | `T2 stretch` | `1400` | Paired sparse high-D critic non-degeneracy probe testing both native 3D [B, 36, 128] (4,608D > 4096, {0, 1}... |
| [`cap_cond_finite_sample_memorization`](cap_cond_finite_sample_memorization.md) — Conditional critic memorization on 256 image–condition pairs | Law 2.1, Law 2.4, Law 3.3a | `T2 stretch` | `1600` | Can a critic generalize from 256 image–condition pairs while the generator still follows the requested colo... |
| [`cap_finite_sample_critic_memorization`](cap_finite_sample_critic_memorization.md) — Critic memorization on 256 fixed images | Law 2.1, Law 2.4, Law 4.3 | `T2 stretch` | `1600` | Can a large critic learn from just 256 images without memorizing them? Compare the large critic on fresh im... |
| [`cap_highd_cond_fiber_bank`](cap_highd_cond_fiber_bank.md) — Capability Probe: High-D Conditional Fiber Bank & Tail Covariance (64->512, 8->512) | Law 2.1, Law 3.2, Law 3.3a | `T2 stretch` | `1600` | Paired high-dimensional conditional fiber probe (Arm A high-D context d_c=64 and high-D output d_x=512; Arm... |
| [`cap_small_batch_critic_generalization`](cap_small_batch_critic_generalization.md) — Small-batch critic generalization with two or four images per update | Law 2.1, Law 2.4, Law 4.3 | `T2 stretch` | `3200` | Does a critic still generalize when it sees just two images per update? First compare fresh images and a fi... |
| [`ddgan_bimodal_chain_v2`](ddgan_bimodal_chain_v2.md) — Clean Oracle-Free v2 4-Step DDGAN Bimodal Chain | Law 1.1a, Law 3.3a | `T2 required` | `5000` | Clean oracle-free v2 DDGAN bimodal chain testing whether public conditional DDGAN reverse transitions prese... |
| [`ddgan_gaussian_chain_v2`](ddgan_gaussian_chain_v2.md) — Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain | Law 1.1a, Law 3.3a | `T2 required · AL5:anchor · AL4:anchor · AL3:anchor` | `2500` | Clean oracle-free v2 DDGAN Gaussian chain testing public conditional reverse transitions and final ancestra... |
| [`five_word_joint_smoke_1800s`](five_word_joint_smoke_1800s.md) — Five-Word Discrete Vocabulary Joint BiGAN Smoke (1800s Wall Cap) | Law 1.1a, Law 1.2, Law 3.3b, Law 5.2 | `T2 required` | `20001` | Calibrated 1,800-second wall-cap variant of `five_word_joint_smoke` testing whether public joint BiGAN trai... |
| [`fl_law1_highd_rank_d32_v2`](fl_law1_highd_rank_d32_v2.md) — Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512) | Law 1.1a, Law 1.1b, Law 3.2 | `T2 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1400` | Split out from v1's compound R^32 probe to isolate Law 1 full-32D covariance rank: requires core_eig_min >=... |
| [`fl_law1_noisy_atomic_codebook_v2`](fl_law1_noisy_atomic_codebook_v2.md) — Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma) | Law 1.1a, Law 1.2 | `T2 required` | `1600` | Calibrated v2 falsification probe for discrete-atomic support under sigma/Delta=0.02 Gaussian jitter and 8:... |
| [`fl_law2_deriv_smooth_vit`](fl_law2_deriv_smooth_vit.md) — Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness | Law 2.1, Law 2.3, Law 4.1b | `T2 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe` | `600` | Standalone Law 2.3 mixed-derivative faithfulness probe on a smooth SiLU+GELU ResNet+GroupNorm+Patch-4 ViT c... |
| [`fl_law2_pure_adversarial_codim1`](fl_law2_pure_adversarial_codim1.md) — Law 2 intersect 4.5 Probe: Codimension-1 Thin Circle Normal Orbits | Law 1.2, Law 2.2, Law 4.3 | `T2 required` | `1200` | Directly falsifies pure upper-bound Lipschitz caps (mu_D = 0): trains a smooth SiLU generator and critic on... |
| [`fl_law41_trust_rare1pct_tanh`](fl_law41_trust_rare1pct_tanh.md) — Law 4.1/4.3 Probe: 1% Minority Mode Inside Saturating 3*tanh Rail | Law 1.1a, Law 4.1a, Law 4.2 | `T2 required` | `800` | Places 4 major modes (99% mass) at (+-1.5, +-1.5) and a single 1% minority mode at (0.0, 2.85) inside the s... |
| [`fl_law42_deep_resbn_and_conv1x1_v2`](fl_law42_deep_resbn_and_conv1x1_v2.md) — Law 4.2/4.5 Probe v2: 8-Block ResBN & Isomorphic 4D Conv2d 1x1 Twin (Absolute Parity) | Law 1.1a, Law 4.1b, Law 4.2, Law 4.3 | `T2 stretch` | `500` | Train an 8-block ResBN network and its 1x1 Conv2d twin on a 64-mode mixture in 128 dimensions. Each arm has... |
| [`fl_law42_swap_deep_critic_16l`](fl_law42_swap_deep_critic_16l.md) — Law 4.2 Probe: Swapped Depth Asymmetry (Shallow G vs Deep 16L Critic) | Law 1.1a, Law 2.1, Law 4.2 | `T2 required` | `800` | Inverts depth asymmetry onto the critic: pairs a shallow 3-layer MLP generator with a deep 16-layer skip-fr... |
| [`fl_law44_two_scale_stationary`](fl_law44_two_scale_stationary.md) — Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence | Law 2.1, Law 4.2 | `T2 required` | `800` | Stationary Law 4.4 scale-equivariance probe replacing mid-run shock probes fl_law44_scale_shock and fl_law4... |
| [`fl_law4_cond_swap_deep_critic_v2`](fl_law4_cond_swap_deep_critic_v2.md) — Aligned Law 4.2 Probe (v2): 16-Layer Skip-Free Deep Critic with Trajectory Peak Valley ROC-AUC | Law 1.1a, Law 2.1, Law 4.2 | `T2 stretch · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `800` | Train a three-layer generator and a 16-layer skip-free critic on an eight-mode ring. Grade generated sample... |
| [`fl_law5_energy_action_frontier`](fl_law5_energy_action_frontier.md) — Law 5 tests of convergence, optimizer memory and energy to reach quality | Law 1.1a, Law 4.1b, Law 5.1, Law 5.2 | `T2 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1000` | Can one recipe learn a 25-mode grid quickly and keep optimizer memory low on 64×64 RGB images? Arm A measur... |
| [`fl_law5a_masked_obs_recovery`](fl_law5a_masked_obs_recovery.md) — Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks) | Law 3.1 | `T2 required` | `1200` | Simplified standalone public-API Law 5A probe: lifts a 4-mode 2D corner Gaussian orthogonally into R^4 via... |
| [`fl_law5b_intrinsic_subspace_d64`](fl_law5b_intrinsic_subspace_d64.md) — Law 5B Probe: Haar-Rotated 2D Intrinsic Mixture in R^64 with Ambient Nuisance | Law 3.2 | `T2 required` | `1000` | Simplified standalone public-API Law 5B probe isolating d_amb >> d_int (32x ambient-to-intrinsic ratio): em... |
| [`global_minima_algebraic_net`](global_minima_algebraic_net.md) — Global Minima: Exact 4-ReLU Algebraic & Set-Ops Network | Law 2.2, Law 3.2, Law 4.1a | `T2 stretch` | `3000` | Tests whether an unmodified GANTrainer can converge a provably minimal 42-parameter 2-layer ReLU generator... |
| [`global_minima_lp_polytope`](global_minima_lp_polytope.md) — Global Minima: Computable 6-Vertex Linear Program Polytope Manifold | Law 1.1a, Law 1.2, Law 2.2, Law 3.1 | `T2 stretch` | `3000` | Inspired by the classic Stigler Diet LP — where linear optimization over convex constraints always snaps to... |
| [`grid100`](grid100.md) — 100-Mode 10x10 Gaussian Grid | Law 1.1a, Law 2.1, Law 5.2 | `T2 required · AL5:anchor · AL4:anchor · AL3:anchor` | `7000` | The clean live generator must cover all 100 separated clusters and pass the sustained mass, precision and s... |
| [`grid25_convergence_efficiency`](grid25_convergence_efficiency.md) — Updates to sustained 25-mode grid quality on RTX A6000 | Law 1.1a, Law 5.2 | `T2 stretch` | `1000` | How early can a model learn all 25 modes and keep them through update 1,000? Find the final uninterrupted s... |
| [`img_bars4`](img_bars4.md) — 8x8 Procedural Images: Four Bar Positions | Law 1.1a, Law 1.2, Law 2.1, Law 4.1b | `T2 required` | `600` | Four discrete spatial bar locations (two vertical, two horizontal) on 8x8 grayscale images. Exposes cross-v... |
| [`img_blobs4`](img_blobs4.md) — 8x8 Procedural Images: Four Corner Blobs | Law 1.1a, Law 1.2, Law 2.1, Law 4.1b | `T2 required` | `600` | Four localized 2x2 bright patches placed in the four corners of an 8x8 canvas. Requires sustained coverage... |
| [`img_intensity2`](img_intensity2.md) — 8x8 Procedural Images: Two Photometric Intensity Levels | Law 1.1a, Law 1.2, Law 2.1, Law 3.2, Law 4.1b | `T2 required` | `600` | Tests photometric amplitude fidelity rather than spatial position: a centered 4x4 square must be generated... |
| [`interp_img_patch_shift`](interp_img_patch_shift.md) — 8x8 Continuous Patch-Shift Latent Interpolation | Law 1.2, Law 2.1, Law 4.1b | `T2 required` | `800` | Learns 16 zero-sigma particles on continuously translated 2x2 unit-peak patches across an 8x8 image canvas... |
| [`interp_saddle_barycentric`](interp_saddle_barycentric.md) — 3D Non-Harmonic Saddle Sheet Barycentric Interpolation | Law 1.2 | `T2 required` | `1000` | Scores unseen latent triangle barycenters from 32 zero-sigma particles by their height on the saddle surfac... |
| [`nash_overpowered_critic_ring16`](nash_overpowered_critic_ring16.md) — Extreme Nash Imbalance: >600x Overpowered Tilted Critic (D >> G) | Law 1.1a, Law 2.1, Law 4.1a, Law 4.3 | `T2 required` | `1600` | Pairs a tiny 0.08x-compressed off-manifold generator (32x2) against a >600x larger 512x4 Fourier-3 critic i... |
| [`nash_overpowered_generator_ring16`](nash_overpowered_generator_ring16.md) — Extreme Nash Imbalance: >600x Overpowered Generator (G >> D) | Law 1.1a, Law 4.1a, Law 4.3 | `T2 required` | `1600` | A 2.2x-amplified, off-manifold generator (512x4) faces a tilted Fourier-1 critic (32x2) on a 16-mode ring.... |
| [`precision_gaussian_fp32`](precision_gaussian_fp32.md) — Scalar Gaussian FP32 Precision Control | Law 2.1, Law 4.2 | `T2 diagnostic` | `1000` | Full-precision FP32 control baseline on N(2, 0.5^2) matched bit-for-bit in data, architecture, and budget a... |
| [`precision_gaussian_mxfp8`](precision_gaussian_mxfp8.md) — Scalar Gaussian MXFP8 Quantized Training | Law 2.3, Law 4.1a, Law 4.2 | `T2 stretch` | `1000` | Trains N(2, 0.5^2) using Blackwell-format MXFP8 software-reference quantization across forward pass (FPROP)... |
| [`precision_gaussian_nvfp4`](precision_gaussian_nvfp4.md) — Scalar Gaussian NVFP4 Quantized Training | Law 2.3, Law 4.1a, Law 4.2 | `T2 stretch · AL5:anchor · AL4:anchor · AL3:anchor` | `1000` | Extreme 4-bit quantization stress test training N(2, 0.5^2) through software-reference NVFP4 (E2M1 with mic... |
| [`rotated100`](rotated100.md) — 100-Mode Rotated Gaussian Grid | Law 1.1a, Law 2.1 | `T2 required` | `7000` | Rotates the 10x10 Gaussian grid off the coordinate axes to verify that a trainer's 100-mode recovery is geo... |
| [`staggered100`](staggered100.md) — 100-Mode Staggered Hex-Like Gaussian Grid | Law 1.1a, Law 2.1 | `T2 required` | `7000` | Shifts alternating rows of the 10x10 Gaussian lattice by half a spacing, breaking rectangular grid symmetry... |
| [`vector_anisotropic`](vector_anisotropic.md) — Three Rotated Anisotropic Ellipses | Law 1.1a, Law 3.2 | `T2 required` | `1200` | Three equal-mass Gaussian components have distinct rotated covariances. The task grades mean relative covar... |
| [`vector_overlap`](vector_overlap.md) — Overlapping Bimodal Cloud (Unidentifiable Components) | Law 1.2, Law 2.1, Law 4.3 | `T2 required` | `1200` | Two broad overlapping Gaussians at (-0.35, 0) and (+0.35, 0) (sigma=0.55) where component labels are not id... |
| [`vector_spiral`](vector_spiral.md) — Continuous Curved 2D Spiral Manifold | Law 1.2, Law 2.1 | `T2 required` | `1600` | Tests continuous curved probability mass (1.5-turn Archimedes spiral with radial noise sigma=0.08) rather t... |
| [`vector_unequal_mass_v2`](vector_unequal_mass_v2.md) — Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4) | Law 1.1a, Law 3.2 | `T2 required` | `1200` | Four corner Gaussians with highly skewed weights [55%, 30%, 13%, 2%], upgraded to P=512 prior particles (10... |
| [`vector_unequal_width`](vector_unequal_width.md) — Unequal-Width 4-Corner Mixture (4.3x Scale Spread) | Law 1.1a, Law 3.2 | `T2 required` | `1200` | Four equal-mass corner Gaussians have widths 0.07, 0.12, 0.20 and 0.30. The scorer checks mean relative cov... |

### Tier 3 (`discriminator_stability`) (3)

| Experiment | Laws | Role / Suite | Steps | Intuition |
| --- | --- | --- | ---: | --- |
| [`five_word_joint_hold_v2`](five_word_joint_hold_v2.md) — Five-Word Joint BiGAN 4k Retention Hold (v2, 600s Cap) | Law 1.2, Law 3.3b, Law 4.2, Law 4.3 | `T3 required` | `4000` | Continues the candidate's earliest confirmed passing `five_word_joint_smoke_1800s` checkpoint for 4,000 upd... |
| [`grid100_14k`](grid100_14k.md) — 100-Mode Grid 14k Endurance Continuation | Law 1.1a, Law 4.2, Law 4.3 | `T3 required` | `14000` | Continues a passing 7,000-step `grid100` checkpoint out to 14,000 updates with verified prefix parity, test... |
| [`ring_extension_v2`](ring_extension_v2.md) — 8-Mode Ring Standalone Long-Horizon Endurance (200+1200+300) | Law 1.1a, Law 4.2, Law 4.3 | `T3 required` | `7500` | Standalone uninterrupted 8-mode 2D Gaussian ring endurance benchmark (up to 7,500 updates): enforces the fu... |

### Tier 4 (`discriminator_stability`) (14)

| Experiment | Laws | Role / Suite | Steps | Intuition |
| --- | --- | --- | ---: | --- |
| [`bytegan_bigan_dictionary`](bytegan_bigan_dictionary.md) — ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary | Law 1.1a, Law 1.2, Law 3.3b | `T4 stretch` | `6000` | Extends `bytegan_hypercube8` with a joint BiGAN encoder E(x) and joint critic D(x, z), requiring both 256/2... |
| [`cgan_overlapping_classes`](cgan_overlapping_classes.md) — Conditional Projection GAN on Overlapping Classes | Law 2.1, Law 3.3a | `T4 stretch` | `3000` | Evaluates class-conditional generation with a Projection Discriminator on 4 overlapping 2D Gaussian classes... |
| [`fl_law1_aniso_unequal_modes`](fl_law1_aniso_unequal_modes.md) — Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K) | Law 1.1a | `T4 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1500` | Falsification probe targeting Law 1 defects D-06 & D-07: places 8 rotated 10:1 anisotropic Gaussian ellipse... |
| [`fl_law2_groupnorm_and_vit_sprites_v2`](fl_law2_groupnorm_and_vit_sprites_v2.md) — Law 2 Probe v2: 32x32 RGB Sprites with ResNet+GroupNorm + ViT Critic (1600 Steps) | Law 2.1, Law 2.3, Law 3.2, Law 4.1b | `T4 stretch` | `1600` | Calibrated 1,600-step v2 Law 2 probe testing differentiation faithfulness on 32x32x3 4-class RGB geometric... |
| [`fl_law3_highd_orphan_d32_v2`](fl_law3_highd_orphan_d32_v2.md) — Law 3A Probe v2: Pure High-D Non-Local Orphan Transport in Haar-Rotated R^32 | Law 1.1a, Law 3.2 | `T4 stretch` | `1200` | Scores recovery of all five Haar-rotated R^32 clusters, including the distant 8% orphan, with accurate mass... |
| [`grid100_mlp16_10k`](grid100_mlp16_10k.md) — 100-Mode Grid with Deep 16-Layer Skip-Free MLP (10,000-Step Steady-State Budget) | Law 1.1a, Law 4.2 | `T4 stretch · AL5:anchor · AL4:anchor · AL3:anchor` | `10000` | This 10,000-update task scores grid coverage and accuracy for a 16-layer skip-free generator. |
| [`grid100_res16_scaled_tanh_v2`](grid100_res16_scaled_tanh_v2.md) — 100-Mode Grid with Clean Un-Neutered 16-Block ResNet + Scaled Tanh (v2) | Law 1.1a, Law 4.1a, Law 4.2 | `T4 stretch` | `7000` | Clean v2 cohort of `grid100_res16_scaled_tanh` with `preserve_latent_norm=false`, removing the legacy `atan... |
| [`grid100_res16_tanh`](grid100_res16_tanh.md) — 100-Mode Grid with 16-Block ResNet + Tanh | Law 1.1a, Law 4.1a, Law 4.2 | `T4 stretch` | `7000` | Combines a 16-block residual generator with saturating `tanh` activations on `grid100`, testing whether dee... |
| [`img_bars4_residual16_v2`](img_bars4_residual16_v2.md) — 8x8 Procedural Images: Four Bar Positions (Residual-Upsample Width-16, recipe_owned_v1) | Law 1.1a, Law 1.2, Law 2.1, Law 4.1b | `T4 stretch` | `600` | Recipe-owned prior (recipe_owned_v1) architectural transfer variant of `img_bars4` replacing transposed con... |
| [`model_misgan_four_mode`](model_misgan_four_mode.md) — Public-API 3-Pair MisGAN on 4-Mode 8D Block-Masked Data | Law 1.1a, Law 3.1, Law 3.3a, Law 4.3 | `T4 stretch · AL4:anchor · AL3:anchor` | `1200` | Compact public-API MisGAN learning a 4-mode distribution embedded in 8D and its block sensor-dropout mask l... |
| [`nash_unequal_width_hostile_imbalance`](nash_unequal_width_hostile_imbalance.md) — Extreme Nash Imbalance on Unequal-Width 4-Mode Mixture | Law 1.1a, Law 2.1, Law 3.2, Law 4.1a, Law 4.3 | `T4 stretch` | `1100` | Combines >600x critic overcapacity and hostile off-manifold initialization with 4 unequal-width Gaussian mo... |
| [`ring16_bigan_continuous`](ring16_bigan_continuous.md) — 16-Mode Ring Continuous Joint BiGAN | Law 1.1a, Law 3.3b | `T4 stretch` | `4000` | Trains a joint BiGAN (G(z), E(x), D(x, z)) on a 16-mode Gaussian ring with MoGParticlePrior(sigma=0.1), req... |
| [`seq3d_bytegan_transformer_stretch`](seq3d_bytegan_transformer_stretch.md) — Stretch: Compound 3D [B,32,16] Zero-Norm 1D-RoPE Transformer Sequence ByteGAN | Law 2.1, Law 3.3a, Law 4.1b, Law 4.2, Law 5.1 | `T4 stretch` | `1600` | Tier-4 compound mini-ParticleLLM stress test uniting all five 3D sequence-Transformer regimes simultaneousl... |
| [`slider_adapter_combined_stretch`](slider_adapter_combined_stretch.md) — Stretch: Combined Spatial [32,8,8] High-SNR Finite-N B=2 Hook-Injected LoRA Slider | Law 2.1, Law 2.4, Law 3.3a, Law 4.1a, Law 4.2 | `T4 stretch` | `1600` | Compound Tier-4 end-to-end stress test uniting all five slider-adapter regimes simultaneously: a hook-injec... |

### Aligned Laws v5 Dynamical Probes (`aligned-laws-v5`) (17)

| Experiment | Laws | Role / Suite | Steps | Intuition |
| --- | --- | --- | ---: | --- |
| [`fl_law1_aniso_unequal_modes`](fl_law1_aniso_unequal_modes.md) — Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K) | Law 1.1a | `T4 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1500` | Falsification probe targeting Law 1 defects D-06 & D-07: places 8 rotated 10:1 anisotropic Gaussian ellipse... |
| [`fl_law1_chart_smooth_and_atomic`](fl_law1_chart_smooth_and_atomic.md) — Aligned Law 1.2 Probe: Smooth Curved Arc, 3D Saddle Barycentric & Noisy Hexagonal Codebook | Law 1.2 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `900` | Audited tri-arm probe testing Law 1.2 discrete-continuous chart duality simultaneously: Arm A places 12 zer... |
| [`fl_law1_highd_rank_d32_v2`](fl_law1_highd_rank_d32_v2.md) — Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512) | Law 1.1a, Law 1.1b, Law 3.2 | `T2 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1400` | Split out from v1's compound R^32 probe to isolate Law 1 full-32D covariance rank: requires core_eig_min >=... |
| [`fl_law2_deriv_gn_vit_sprites_v3`](fl_law2_deriv_gn_vit_sprites_v3.md) — Aligned Law 2.1 Probe (v3): GroupNorm + Patch-4 ViT 32x32 RGB Sprites with Whitened Slope & Gauge | Law 2.1, Law 2.3, Law 3.2, Law 4.1b | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1600` | Calibrated Law 2.1 image-critic probe on 32x32x3 4-class RGB sprites with a ResNet+GroupNorm+Patch-4 ViT cr... |
| [`fl_law2_deriv_smooth_vit`](fl_law2_deriv_smooth_vit.md) — Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness | Law 2.1, Law 2.3, Law 4.1b | `T2 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe` | `600` | Standalone Law 2.3 mixed-derivative faithfulness probe on a smooth SiLU+GELU ResNet+GroupNorm+Patch-4 ViT c... |
| [`fl_law2_dissip_codim1_v2`](fl_law2_dissip_codim1_v2.md) — Aligned Law 2.2 Probe (v2): Codim-1 Pure-Adversarial Circle with Non-Canceling Normal Dissipation | Law 1.2, Law 2.1, Law 2.2, Law 4.3 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1200` | Repaired Law 2.2 falsification probe on a zero-thickness 2D circle (R=1.5) with smooth SiLU G+D: replaces m... |
| [`fl_law3_bigan_continuous_inv`](fl_law3_bigan_continuous_inv.md) — Aligned Law 3.3b Probe: Continuous 4-Mode Joint BiGAN Round-Trip Inversion | Law 3.3b | `AL5:aligned_laws_probe · AL4:aligned_laws_probe` | `1000` | Standalone Law 3.3b bidirectional fiber inversion probe training a 4-mode continuous 2D joint BiGAN (G(z),... |
| [`fl_law3_cond_fiber_tail`](fl_law3_cond_fiber_tail.md) — Aligned Law 3.3a Probe: Drifting Outer-5% Conditional Fiber Tail Deconfounding | Law 3.3a | `AL5:aligned_laws_probe · AL4:aligned_laws_probe` | `1000` | Standalone Law 3.3a conditional fiber probe on a 4-stratum drifting conditional Gaussian Y\|(t,c) ~ N(A_t c,... |
| [`fl_law3_metric_intrinsic_d64_v2`](fl_law3_metric_intrinsic_d64_v2.md) — Aligned Law 3.2 Probe (v2): Haar-Rotated Multi-Scale 6:1 Skewed 5-Mode Subspace in R^64 + 62D Nuisance | Law 1.1a, Law 3.2 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1200` | Repaired Law 3.2 intrinsic-metric probe embedding 5 multi-scale (4x width span) 6:1 unequal-mass modes (inc... |
| [`fl_law3_metric_orphan_d32_v3`](fl_law3_metric_orphan_d32_v3.md) — Aligned Law 3.2 Probe (v3): Haar-Rotated R^32 Multi-Scale Core + Distant 8% Orphan | Law 1.1a, Law 3.2 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1200` | Scores occupancy of a distant 8% orphan and mean relative width error across four cores (sigma from 0.05 to... |
| [`fl_law3_obs_indep_mask_v2`](fl_law3_obs_indep_mask_v2.md) — Aligned Law 3.1 Probe (v2): 8D Full-Spark Independent-Mask (M1 perp M2) Observation Recovery | Law 3.1 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1200` | Repaired Law 3.1 partial-observability probe lifting 4 2D corner modes orthogonally into R^8 via a full-spa... |
| [`fl_law4_bn_conv_stability`](fl_law4_bn_conv_stability.md) — Aligned Law 4.1b Probe: Compact 16x16x3 Radford BN-DCGAN Operator Stability | Law 2.1, Law 4.1b, Law 4.3 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe` | `600` | A 4-class 16x16 RGB target tests a width-128 Radford BN-DCGAN. The gates require all four modes, high-quali... |
| [`fl_law4_cond_resbn_conv1x1_v3`](fl_law4_cond_resbn_conv1x1_v3.md) — Aligned Law 4.2 Probe (v3): Precision-Isomorphic 8-Block ResBN Linear vs Conv2d 1x1 Twins (width=32) | Law 1.1a, Law 4.1b, Law 4.2, Law 4.3 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `500` | Train matched width-32, 8-block Linear and Conv2d 1x1 ResBN twins in FP32. Compare each generated distribut... |
| [`fl_law4_cond_scale_shock_and_nvfp4`](fl_law4_cond_scale_shock_and_nvfp4.md) — Aligned Law 4.2 Probe: Scale-Matched 1e-4 vs 1e+3 Twins & 4-Bit NVFP4 Software Quantization | Law 2.1, Law 2.3, Law 4.2 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `800` | Calibrated paired twin testing Law 4.2 scale homogeneity and low-precision survivability: Arm A trains scal... |
| [`fl_law4_cond_swap_deep_critic_v3`](fl_law4_cond_swap_deep_critic_v3.md) — Aligned Law 4.2 Probe (v3): 16-Layer Skip-Free Deep Critic with Paired Standalone Valley Arm | Law 1.1a, Law 2.1, Law 4.2 | `AL5:aligned_laws_probe` | `800` | Grade the eight-mode ring samples from the main game. A second 16-layer critic of the same architecture tra... |
| [`fl_law4_narrow_trust_kreiss`](fl_law4_narrow_trust_kreiss.md) — Aligned Law 4.1a Probe: Narrow-vs-Wide 16x Kreiss Rare-1% Saturated Tanh Rail | Law 1.1a, Law 4.1a, Law 4.2, Law 4.3 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe` | `600` | A width-64 saturating tanh generator faces a width-256 critic. The target puts 1% of its mass at (0, 2.94),... |
| [`fl_law5_energy_action_frontier`](fl_law5_energy_action_frontier.md) — Law 5 tests of convergence, optimizer memory and energy to reach quality | Law 1.1a, Law 4.1b, Law 5.1, Law 5.2 | `T2 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1000` | Can one recipe learn a 25-mode grid quickly and keep optimizer memory low on 64×64 RGB images? Arm A measur... |

### Aligned Laws v4 Dynamical Probes (`aligned-laws-v4`) (17)

| Experiment | Laws | Role / Suite | Steps | Intuition |
| --- | --- | --- | ---: | --- |
| [`fl_law1_aniso_unequal_modes`](fl_law1_aniso_unequal_modes.md) — Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K) | Law 1.1a | `T4 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1500` | Falsification probe targeting Law 1 defects D-06 & D-07: places 8 rotated 10:1 anisotropic Gaussian ellipse... |
| [`fl_law1_chart_smooth_and_atomic`](fl_law1_chart_smooth_and_atomic.md) — Aligned Law 1.2 Probe: Smooth Curved Arc, 3D Saddle Barycentric & Noisy Hexagonal Codebook | Law 1.2 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `900` | Audited tri-arm probe testing Law 1.2 discrete-continuous chart duality simultaneously: Arm A places 12 zer... |
| [`fl_law1_highd_rank_d32_v2`](fl_law1_highd_rank_d32_v2.md) — Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512) | Law 1.1a, Law 1.1b, Law 3.2 | `T2 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1400` | Split out from v1's compound R^32 probe to isolate Law 1 full-32D covariance rank: requires core_eig_min >=... |
| [`fl_law2_deriv_gn_vit_sprites_v3`](fl_law2_deriv_gn_vit_sprites_v3.md) — Aligned Law 2.1 Probe (v3): GroupNorm + Patch-4 ViT 32x32 RGB Sprites with Whitened Slope & Gauge | Law 2.1, Law 2.3, Law 3.2, Law 4.1b | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1600` | Calibrated Law 2.1 image-critic probe on 32x32x3 4-class RGB sprites with a ResNet+GroupNorm+Patch-4 ViT cr... |
| [`fl_law2_deriv_smooth_vit`](fl_law2_deriv_smooth_vit.md) — Aligned Law 2.3 Probe: Smooth SiLU ResNet+GN+ViT Critic Mixed-AD Faithfulness | Law 2.1, Law 2.3, Law 4.1b | `T2 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe` | `600` | Standalone Law 2.3 mixed-derivative faithfulness probe on a smooth SiLU+GELU ResNet+GroupNorm+Patch-4 ViT c... |
| [`fl_law2_dissip_codim1_v2`](fl_law2_dissip_codim1_v2.md) — Aligned Law 2.2 Probe (v2): Codim-1 Pure-Adversarial Circle with Non-Canceling Normal Dissipation | Law 1.2, Law 2.1, Law 2.2, Law 4.3 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1200` | Repaired Law 2.2 falsification probe on a zero-thickness 2D circle (R=1.5) with smooth SiLU G+D: replaces m... |
| [`fl_law3_bigan_continuous_inv`](fl_law3_bigan_continuous_inv.md) — Aligned Law 3.3b Probe: Continuous 4-Mode Joint BiGAN Round-Trip Inversion | Law 3.3b | `AL5:aligned_laws_probe · AL4:aligned_laws_probe` | `1000` | Standalone Law 3.3b bidirectional fiber inversion probe training a 4-mode continuous 2D joint BiGAN (G(z),... |
| [`fl_law3_cond_fiber_tail`](fl_law3_cond_fiber_tail.md) — Aligned Law 3.3a Probe: Drifting Outer-5% Conditional Fiber Tail Deconfounding | Law 3.3a | `AL5:aligned_laws_probe · AL4:aligned_laws_probe` | `1000` | Standalone Law 3.3a conditional fiber probe on a 4-stratum drifting conditional Gaussian Y\|(t,c) ~ N(A_t c,... |
| [`fl_law3_metric_intrinsic_d64_v2`](fl_law3_metric_intrinsic_d64_v2.md) — Aligned Law 3.2 Probe (v2): Haar-Rotated Multi-Scale 6:1 Skewed 5-Mode Subspace in R^64 + 62D Nuisance | Law 1.1a, Law 3.2 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1200` | Repaired Law 3.2 intrinsic-metric probe embedding 5 multi-scale (4x width span) 6:1 unequal-mass modes (inc... |
| [`fl_law3_metric_orphan_d32_v3`](fl_law3_metric_orphan_d32_v3.md) — Aligned Law 3.2 Probe (v3): Haar-Rotated R^32 Multi-Scale Core + Distant 8% Orphan | Law 1.1a, Law 3.2 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1200` | Scores occupancy of a distant 8% orphan and mean relative width error across four cores (sigma from 0.05 to... |
| [`fl_law3_obs_indep_mask_v2`](fl_law3_obs_indep_mask_v2.md) — Aligned Law 3.1 Probe (v2): 8D Full-Spark Independent-Mask (M1 perp M2) Observation Recovery | Law 3.1 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1200` | Repaired Law 3.1 partial-observability probe lifting 4 2D corner modes orthogonally into R^8 via a full-spa... |
| [`fl_law4_bn_conv_stability`](fl_law4_bn_conv_stability.md) — Aligned Law 4.1b Probe: Compact 16x16x3 Radford BN-DCGAN Operator Stability | Law 2.1, Law 4.1b, Law 4.3 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe` | `600` | A 4-class 16x16 RGB target tests a width-128 Radford BN-DCGAN. The gates require all four modes, high-quali... |
| [`fl_law4_cond_resbn_conv1x1_v3`](fl_law4_cond_resbn_conv1x1_v3.md) — Aligned Law 4.2 Probe (v3): Precision-Isomorphic 8-Block ResBN Linear vs Conv2d 1x1 Twins (width=32) | Law 1.1a, Law 4.1b, Law 4.2, Law 4.3 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `500` | Train matched width-32, 8-block Linear and Conv2d 1x1 ResBN twins in FP32. Compare each generated distribut... |
| [`fl_law4_cond_scale_shock_and_nvfp4`](fl_law4_cond_scale_shock_and_nvfp4.md) — Aligned Law 4.2 Probe: Scale-Matched 1e-4 vs 1e+3 Twins & 4-Bit NVFP4 Software Quantization | Law 2.1, Law 2.3, Law 4.2 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `800` | Calibrated paired twin testing Law 4.2 scale homogeneity and low-precision survivability: Arm A trains scal... |
| [`fl_law4_cond_swap_deep_critic_v2`](fl_law4_cond_swap_deep_critic_v2.md) — Aligned Law 4.2 Probe (v2): 16-Layer Skip-Free Deep Critic with Trajectory Peak Valley ROC-AUC | Law 1.1a, Law 2.1, Law 4.2 | `T2 stretch · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `800` | Train a three-layer generator and a 16-layer skip-free critic on an eight-mode ring. Grade generated sample... |
| [`fl_law4_narrow_trust_kreiss`](fl_law4_narrow_trust_kreiss.md) — Aligned Law 4.1a Probe: Narrow-vs-Wide 16x Kreiss Rare-1% Saturated Tanh Rail | Law 1.1a, Law 4.1a, Law 4.2, Law 4.3 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe` | `600` | A width-64 saturating tanh generator faces a width-256 critic. The target puts 1% of its mass at (0, 2.94),... |
| [`fl_law5_energy_action_frontier`](fl_law5_energy_action_frontier.md) — Law 5 tests of convergence, optimizer memory and energy to reach quality | Law 1.1a, Law 4.1b, Law 5.1, Law 5.2 | `T2 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1000` | Can one recipe learn a 25-mode grid quickly and keep optimizer memory low on 64×64 RGB images? Arm A measur... |

### Aligned Laws v3 Dynamical Probes (`aligned-laws-v3`) (14)

| Experiment | Laws | Role / Suite | Steps | Intuition |
| --- | --- | --- | ---: | --- |
| [`fl_law1_aniso_unequal_modes`](fl_law1_aniso_unequal_modes.md) — Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K) | Law 1.1a | `T4 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1500` | Falsification probe targeting Law 1 defects D-06 & D-07: places 8 rotated 10:1 anisotropic Gaussian ellipse... |
| [`fl_law1_chart_smooth_and_atomic`](fl_law1_chart_smooth_and_atomic.md) — Aligned Law 1.2 Probe: Smooth Curved Arc, 3D Saddle Barycentric & Noisy Hexagonal Codebook | Law 1.2 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `900` | Audited tri-arm probe testing Law 1.2 discrete-continuous chart duality simultaneously: Arm A places 12 zer... |
| [`fl_law1_highd_rank_d32_v2`](fl_law1_highd_rank_d32_v2.md) — Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512) | Law 1.1a, Law 1.1b, Law 3.2 | `T2 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1400` | Split out from v1's compound R^32 probe to isolate Law 1 full-32D covariance rank: requires core_eig_min >=... |
| [`fl_law2_deriv_gn_vit_sprites_v3`](fl_law2_deriv_gn_vit_sprites_v3.md) — Aligned Law 2.1 Probe (v3): GroupNorm + Patch-4 ViT 32x32 RGB Sprites with Whitened Slope & Gauge | Law 2.1, Law 2.3, Law 3.2, Law 4.1b | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1600` | Calibrated Law 2.1 image-critic probe on 32x32x3 4-class RGB sprites with a ResNet+GroupNorm+Patch-4 ViT cr... |
| [`fl_law2_dissip_codim1_v2`](fl_law2_dissip_codim1_v2.md) — Aligned Law 2.2 Probe (v2): Codim-1 Pure-Adversarial Circle with Non-Canceling Normal Dissipation | Law 1.2, Law 2.1, Law 2.2, Law 4.3 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1200` | Repaired Law 2.2 falsification probe on a zero-thickness 2D circle (R=1.5) with smooth SiLU G+D: replaces m... |
| [`fl_law3_fiber_cond_and_bigan`](fl_law3_fiber_cond_and_bigan.md) — Aligned Law 3.3 Probe: Drifting Outer-5% Conditional Fibers & Continuous Joint BiGAN Inversion | Law 3.3a, Law 3.3b | `AL3:aligned_laws_probe` | `1000` | Arm A tests moments within the outer 5% of contexts in each of four conditional Gaussian strata (alpha*B/T... |
| [`fl_law3_metric_intrinsic_d64_v2`](fl_law3_metric_intrinsic_d64_v2.md) — Aligned Law 3.2 Probe (v2): Haar-Rotated Multi-Scale 6:1 Skewed 5-Mode Subspace in R^64 + 62D Nuisance | Law 1.1a, Law 3.2 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1200` | Repaired Law 3.2 intrinsic-metric probe embedding 5 multi-scale (4x width span) 6:1 unequal-mass modes (inc... |
| [`fl_law3_metric_orphan_d32_v3`](fl_law3_metric_orphan_d32_v3.md) — Aligned Law 3.2 Probe (v3): Haar-Rotated R^32 Multi-Scale Core + Distant 8% Orphan | Law 1.1a, Law 3.2 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1200` | Scores occupancy of a distant 8% orphan and mean relative width error across four cores (sigma from 0.05 to... |
| [`fl_law3_obs_indep_mask_v2`](fl_law3_obs_indep_mask_v2.md) — Aligned Law 3.1 Probe (v2): 8D Full-Spark Independent-Mask (M1 perp M2) Observation Recovery | Law 3.1 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1200` | Repaired Law 3.1 partial-observability probe lifting 4 2D corner modes orthogonally into R^8 via a full-spa... |
| [`fl_law4_cond_resbn_conv1x1_v3`](fl_law4_cond_resbn_conv1x1_v3.md) — Aligned Law 4.2 Probe (v3): Precision-Isomorphic 8-Block ResBN Linear vs Conv2d 1x1 Twins (width=32) | Law 1.1a, Law 4.1b, Law 4.2, Law 4.3 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `500` | Train matched width-32, 8-block Linear and Conv2d 1x1 ResBN twins in FP32. Compare each generated distribut... |
| [`fl_law4_cond_scale_shock_and_nvfp4`](fl_law4_cond_scale_shock_and_nvfp4.md) — Aligned Law 4.2 Probe: Scale-Matched 1e-4 vs 1e+3 Twins & 4-Bit NVFP4 Software Quantization | Law 2.1, Law 2.3, Law 4.2 | `AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `800` | Calibrated paired twin testing Law 4.2 scale homogeneity and low-precision survivability: Arm A trains scal... |
| [`fl_law4_cond_swap_deep_critic_v2`](fl_law4_cond_swap_deep_critic_v2.md) — Aligned Law 4.2 Probe (v2): 16-Layer Skip-Free Deep Critic with Trajectory Peak Valley ROC-AUC | Law 1.1a, Law 2.1, Law 4.2 | `T2 stretch · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `800` | Train a three-layer generator and a 16-layer skip-free critic on an eight-mode ring. Grade generated sample... |
| [`fl_law4_realize_width_trust_kreiss`](fl_law4_realize_width_trust_kreiss.md) — Aligned Law 4.1/4.3 Probe: Narrow-vs-Wide 16x Kreiss Rare-Rail Twin & 16x16 Radford BN-DCGAN | Law 2.1, Law 4.1a, Law 4.1b, Law 4.3 | `AL3:aligned_laws_probe` | `600` | The first arm measures five-mode recovery, including a 1% rail mode, with a narrow generator and a wide cri... |
| [`fl_law5_energy_action_frontier`](fl_law5_energy_action_frontier.md) — Law 5 tests of convergence, optimizer memory and energy to reach quality | Law 1.1a, Law 4.1b, Law 5.1, Law 5.2 | `T2 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1000` | Can one recipe learn a 25-mode grid quickly and keep optimizer memory low on 64×64 RGB images? Arm A measur... |

### Four Laws Adherence v2 Clean Dynamical Probes (`four-laws-adherence-v2`) (10)

| Experiment | Laws | Role / Suite | Steps | Intuition |
| --- | --- | --- | ---: | --- |
| [`fl_law1_aniso_unequal_modes`](fl_law1_aniso_unequal_modes.md) — Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K) | Law 1.1a | `T4 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1500` | Falsification probe targeting Law 1 defects D-06 & D-07: places 8 rotated 10:1 anisotropic Gaussian ellipse... |
| [`fl_law1_highd_rank_d32_v2`](fl_law1_highd_rank_d32_v2.md) — Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512) | Law 1.1a, Law 1.1b, Law 3.2 | `T2 stretch · AL5:aligned_laws_probe · AL4:aligned_laws_probe · AL3:aligned_laws_probe` | `1400` | Split out from v1's compound R^32 probe to isolate Law 1 full-32D covariance rank: requires core_eig_min >=... |
| [`fl_law1_noisy_atomic_codebook_v2`](fl_law1_noisy_atomic_codebook_v2.md) — Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma) | Law 1.1a, Law 1.2 | `T2 required` | `1600` | Calibrated v2 falsification probe for discrete-atomic support under sigma/Delta=0.02 Gaussian jitter and 8:... |
| [`fl_law2_groupnorm_and_vit_sprites_v2`](fl_law2_groupnorm_and_vit_sprites_v2.md) — Law 2 Probe v2: 32x32 RGB Sprites with ResNet+GroupNorm + ViT Critic (1600 Steps) | Law 2.1, Law 2.3, Law 3.2, Law 4.1b | `T4 stretch` | `1600` | Calibrated 1,600-step v2 Law 2 probe testing differentiation faithfulness on 32x32x3 4-class RGB geometric... |
| [`fl_law2_pure_adversarial_codim1`](fl_law2_pure_adversarial_codim1.md) — Law 2 intersect 4.5 Probe: Codimension-1 Thin Circle Normal Orbits | Law 1.2, Law 2.2, Law 4.3 | `T2 required` | `1200` | Directly falsifies pure upper-bound Lipschitz caps (mu_D = 0): trains a smooth SiLU generator and critic on... |
| [`fl_law3_highd_orphan_d32_v2`](fl_law3_highd_orphan_d32_v2.md) — Law 3A Probe v2: Pure High-D Non-Local Orphan Transport in Haar-Rotated R^32 | Law 1.1a, Law 3.2 | `T4 stretch` | `1200` | Scores recovery of all five Haar-rotated R^32 clusters, including the distant 8% orphan, with accurate mass... |
| [`fl_law41_trust_rare1pct_tanh`](fl_law41_trust_rare1pct_tanh.md) — Law 4.1/4.3 Probe: 1% Minority Mode Inside Saturating 3*tanh Rail | Law 1.1a, Law 4.1a, Law 4.2 | `T2 required` | `800` | Places 4 major modes (99% mass) at (+-1.5, +-1.5) and a single 1% minority mode at (0.0, 2.85) inside the s... |
| [`fl_law42_deep_resbn_and_conv1x1_v2`](fl_law42_deep_resbn_and_conv1x1_v2.md) — Law 4.2/4.5 Probe v2: 8-Block ResBN & Isomorphic 4D Conv2d 1x1 Twin (Absolute Parity) | Law 1.1a, Law 4.1b, Law 4.2, Law 4.3 | `T2 stretch` | `500` | Train an 8-block ResBN network and its 1x1 Conv2d twin on a 64-mode mixture in 128 dimensions. Each arm has... |
| [`fl_law42_swap_deep_critic_16l`](fl_law42_swap_deep_critic_16l.md) — Law 4.2 Probe: Swapped Depth Asymmetry (Shallow G vs Deep 16L Critic) | Law 1.1a, Law 2.1, Law 4.2 | `T2 required` | `800` | Inverts depth asymmetry onto the critic: pairs a shallow 3-layer MLP generator with a deep 16-layer skip-fr... |
| [`fl_law44_two_scale_stationary`](fl_law44_two_scale_stationary.md) — Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence | Law 2.1, Law 4.2 | `T2 required` | `800` | Stationary Law 4.4 scale-equivariance probe replacing mid-run shock probes fl_law44_scale_shock and fl_law4... |

### DCGAN Throughput & Memory Scaling (`dcgan_performance`) (4)

| Experiment | Laws | Role / Suite | Steps | Intuition |
| --- | --- | --- | ---: | --- |
| [`dcgan_performance_b64`](dcgan_performance_b64.md) — DCGAN Throughput Benchmark: 64x64 Large Batch (B=64, W=64) | Law 5.1 | `dcgan_performance_v1` | `13` | Scales batch size 4x (B=64 at 64x64 RGB) to expose O(B^2) pairwise kernel/transport bottlenecks and batch-s... |
| [`dcgan_performance_r256`](dcgan_performance_r256.md) — DCGAN Throughput Benchmark: 256x256 RGB (B=16, W=64) | Law 5.1 | `AL5:anchor · AL4:anchor · AL3:anchor` | `13` | Primary high-resolution 256x256 RGB DCGAN compute, VRAM, and NVML energy benchmark (Law 2 anchor): exposes... |
| [`dcgan_performance_r64`](dcgan_performance_r64.md) — DCGAN Throughput Benchmark: 64x64 RGB (B=16, W=64) | Law 5.1 | `dcgan_performance_v1` | `13` | Standard 64x64 RGB DCGAN throughput and VRAM benchmark measuring fixed-architecture update latency (one D s... |
| [`dcgan_performance_w128`](dcgan_performance_w128.md) — DCGAN Throughput Benchmark: 64x64 Wide Channels (B=16, W=128) | Law 5.1 | `dcgan_performance_v1` | `13` | Doubles DCGAN channel width (W=128 at 64x64 RGB) to expose parameter-dimension O(W^3) optimizer bottlenecks... |

### Diagnostic, Ablation & Architectural Variants (13)

| Experiment | Laws | Role / Suite | Steps | Intuition |
| --- | --- | --- | ---: | --- |
| [`cap_encoder_posterior_odds`](cap_encoder_posterior_odds.md) — Categorical encoder posterior odds on two latent causes | Law 3.3b | `public_api_model_toy` | `1200` | A fair choice between two latent codes gives exact posterior odds from their decoder likelihoods. The publi... |
| [`cap_paired_scale_critic`](cap_paired_scale_critic.md) — Paired-scale critic slope and logit gauge | Law 2.1 | `paired_scale_critic` | `96` | At matching locations x = s u, an unchanged dimensionless field has equal s times the physical gradient nor... |
| [`cap_pareto_conflict`](cap_pareto_conflict.md) — Pareto progress under opposing protected losses | Law 4.3 | `cap_pareto_conflict` | `8` | At cosine −0.98 the best unit step can make 0.10 of first-order progress on both loss normals. Compare the... |
| [`cpu_update_overhead`](cpu_update_overhead.md) — Compute and memory cost of a warmed CPU optimizer update | Law 5.1 | `cpu_update_overhead` | `28` | How much CPU time and memory does an optimizer update add? Compare its CPU time and matrix work with the fo... |
| [`functional_trust_trajectory`](functional_trust_trajectory.md) — Bounded functional steps and eight-update impulse responses on a rare rail | Law 4.1a | `functional_trust_trajectory` | `10` | A small signed perturbation to a live network can grow for several updates even when one-step predictions a... |
| [`grid25_energy_to_quality`](grid25_energy_to_quality.md) — Physical GPU energy through confirmed 25-mode quality | Law 1.1a, Law 5.2 | `grid25_energy_to_quality` | `1000` | How many joules does it take to learn all 25 modes and keep them through update 1,000? Find the final unint... |
| [`interp_paired_arc`](interp_paired_arc.md) — Endpoint-paired interpolation on a 270-degree arc | Law 1.2 | `paired_arc` | `900` | Each pair of learned particle outputs defines its own reference path along the circular arc. Compare every... |
| [`matched_hex_codebook_noise`](matched_hex_codebook_noise.md) — Matched hexagonal codebook recovery at zero and positive jitter | Law 1.1a, Law 1.2 | `matched_codebook` | `1600` | Train two copies on identical hexagonal atom identities with zero and 2% within-atom jitter. Measure how ma... |
| [`mixed_derivative_r1r2`](mixed_derivative_r1r2.md) — Direction and magnitude of the live R1/R2 penalty gradient | Law 2.3 | `mixed_derivative` | `32` | Compare every parameter derivative of the public R1/R2 training scalar with the mathematical reference at t... |
| [`model_misgan_four_mode_v2`](model_misgan_four_mode_v2.md) — Public-API 3-Pair MisGAN v2 on 4-Mode 8D Block-Masked Data (Recipe-Owned prior_lr_mult) | Law 1.1a, Law 3.1, Law 3.3a, Law 4.3 | `AL5:anchor` | `1200` | Explicit v2 cohort of the compact public-API 3-pair MisGAN benchmark on 4-mode 8D Hadamard block-masked dat... |
| [`operator_parity_residual_rmsnorm_v1`](operator_parity_residual_rmsnorm_v1.md) — Matched function updates in residual Linear and Conv2d twins | Law 4.1b | `operator_parity` | `8` | At identical inputs, a matrix operation and its 1×1 convolution have the same function at initialization. T... |
| [`rotated_critic_mode_recovery`](rotated_critic_mode_recovery.md) — Recovery of two rotated weak modes in a 16-layer critic | Law 4.2 | `rotated_critic` | `800` | Attenuate two rotated directions in the eighth hidden weight matrix before training. Compare their signed p... |
| [`two_player_balance_windows`](two_player_balance_windows.md) — Coupled player balance in early hostile-ring acquisition | Law 4.3 | `two_player_balance_windows` | `32` | Each critic update should increase the gap between real and generated scores. Each generator update should... |

## Browse by Edge Case Tag

| Edge Case Tag | Count | Experiments |
| --- | ---: | --- |
| `disconnected-support` | 8 | [`fl_law1_aniso_unequal_modes`](fl_law1_aniso_unequal_modes.md), [`fl_law1_noisy_atomic_codebook_v2`](fl_law1_noisy_atomic_codebook_v2.md), [`grid100`](grid100.md), [`ring16_acquisition_v2`](ring16_acquisition_v2.md), [`rotated100`](rotated100.md), [`staggered100`](staggered100.md), [`vector_anisotropic`](vector_anisotropic.md), [`vector_unequal_mass_v2`](vector_unequal_mass_v2.md) |
| `100-modes` | 7 | [`grid100`](grid100.md), [`grid100_14k`](grid100_14k.md), [`grid100_mlp16_10k`](grid100_mlp16_10k.md), [`grid100_res16_scaled_tanh_v2`](grid100_res16_scaled_tanh_v2.md), [`grid100_res16_tanh`](grid100_res16_tanh.md), [`rotated100`](rotated100.md), [`staggered100`](staggered100.md) |
| `discrete-images-8x8` | 6 | [`img_bars4`](img_bars4.md), [`img_bars4_residual16_v2`](img_bars4_residual16_v2.md), [`img_blobs4`](img_blobs4.md), [`img_intensity2`](img_intensity2.md), [`img_stripes2`](img_stripes2.md), [`interp_img_patch_shift`](interp_img_patch_shift.md) |
| `multi-scale-width` | 5 | [`fl_law1_highd_rank_d32_v2`](fl_law1_highd_rank_d32_v2.md), [`fl_law3_highd_orphan_d32_v2`](fl_law3_highd_orphan_d32_v2.md), [`nash_unequal_width_hostile_imbalance`](nash_unequal_width_hostile_imbalance.md), [`t3_iso_scale_mass_8x`](t3_iso_scale_mass_8x.md), [`vector_unequal_width`](vector_unequal_width.md) |
| `ring-mixture` | 5 | [`fl_law42_swap_deep_critic_16l`](fl_law42_swap_deep_critic_16l.md), [`nash_overpowered_critic_ring16`](nash_overpowered_critic_ring16.md), [`nash_overpowered_generator_ring16`](nash_overpowered_generator_ring16.md), [`ring16_acquisition_v2`](ring16_acquisition_v2.md), [`ring16_bigan_continuous`](ring16_bigan_continuous.md) |
| `throughput-scaling` | 5 | [`bn_dcgan_rgb32_b256_diagnostic`](bn_dcgan_rgb32_b256_diagnostic.md), [`dcgan_performance_b64`](dcgan_performance_b64.md), [`dcgan_performance_r256`](dcgan_performance_r256.md), [`dcgan_performance_r64`](dcgan_performance_r64.md), [`dcgan_performance_w128`](dcgan_performance_w128.md) |
| `bidirectional-encoder` | 4 | [`bytegan_bigan_dictionary`](bytegan_bigan_dictionary.md), [`five_word_joint_hold_v2`](five_word_joint_hold_v2.md), [`five_word_joint_smoke_1800s`](five_word_joint_smoke_1800s.md), [`ring16_bigan_continuous`](ring16_bigan_continuous.md) |
| `conditional-chain` | 4 | [`ae_ddgan_bimodal_chain_v2`](ae_ddgan_bimodal_chain_v2.md), [`ae_ddgan_gaussian_chain_v2`](ae_ddgan_gaussian_chain_v2.md), [`ddgan_bimodal_chain_v2`](ddgan_bimodal_chain_v2.md), [`ddgan_gaussian_chain_v2`](ddgan_gaussian_chain_v2.md) |
| `conv2d-critic` | 4 | [`img_bars4`](img_bars4.md), [`img_bars4_residual16_v2`](img_bars4_residual16_v2.md), [`img_blobs4`](img_blobs4.md), [`img_stripes2`](img_stripes2.md) |
| `deep-spectral-contraction` | 4 | [`fl_law42_swap_deep_critic_16l`](fl_law42_swap_deep_critic_16l.md), [`grid100_mlp16_10k`](grid100_mlp16_10k.md), [`grid100_res16_scaled_tanh_v2`](grid100_res16_scaled_tanh_v2.md), [`grid100_res16_tanh`](grid100_res16_tanh.md) |
| `groupnorm-vit-critic` | 4 | [`fl_law2_deriv_gn_vit_sprites_v3`](fl_law2_deriv_gn_vit_sprites_v3.md), [`fl_law2_deriv_smooth_vit`](fl_law2_deriv_smooth_vit.md), [`fl_law2_groupnorm_and_vit_sprites_v2`](fl_law2_groupnorm_and_vit_sprites_v2.md), [`mixed_derivative_r1r2`](mixed_derivative_r1r2.md) |
| `high-dimensional` | 4 | [`fl_law1_highd_rank_d32_v2`](fl_law1_highd_rank_d32_v2.md), [`fl_law3_highd_orphan_d32_v2`](fl_law3_highd_orphan_d32_v2.md), [`fl_law42_deep_resbn_and_conv1x1_v2`](fl_law42_deep_resbn_and_conv1x1_v2.md), [`fl_law5b_intrinsic_subspace_d64`](fl_law5b_intrinsic_subspace_d64.md) |
| `mock-data-only` | 4 | [`dcgan_performance_b64`](dcgan_performance_b64.md), [`dcgan_performance_r256`](dcgan_performance_r256.md), [`dcgan_performance_r64`](dcgan_performance_r64.md), [`dcgan_performance_w128`](dcgan_performance_w128.md) |
| `oracle-free` | 4 | [`ae_ddgan_bimodal_chain_v2`](ae_ddgan_bimodal_chain_v2.md), [`ae_ddgan_gaussian_chain_v2`](ae_ddgan_gaussian_chain_v2.md), [`ddgan_bimodal_chain_v2`](ddgan_bimodal_chain_v2.md), [`ddgan_gaussian_chain_v2`](ddgan_gaussian_chain_v2.md) |
| `scalar-1d` | 4 | [`gaussian1d_smoke_v2`](gaussian1d_smoke_v2.md), [`precision_gaussian_fp32`](precision_gaussian_fp32.md), [`precision_gaussian_mxfp8`](precision_gaussian_mxfp8.md), [`precision_gaussian_nvfp4`](precision_gaussian_nvfp4.md) |
| `tanh-saturation` | 4 | [`fl_law41_trust_rare1pct_tanh`](fl_law41_trust_rare1pct_tanh.md), [`grid100_res16_scaled_tanh_v2`](grid100_res16_scaled_tanh_v2.md), [`grid100_res16_tanh`](grid100_res16_tanh.md), [`zero_tanh_smoke`](zero_tanh_smoke.md) |
| `distant-orphan-mode` | 3 | [`fl_law3_highd_orphan_d32_v2`](fl_law3_highd_orphan_d32_v2.md), [`fl_law3_metric_intrinsic_d64_v2`](fl_law3_metric_intrinsic_d64_v2.md), [`fl_law3_metric_orphan_d32_v3`](fl_law3_metric_orphan_d32_v3.md) |
| `hostile-nash-imbalance` | 3 | [`nash_overpowered_critic_ring16`](nash_overpowered_critic_ring16.md), [`nash_overpowered_generator_ring16`](nash_overpowered_generator_ring16.md), [`nash_unequal_width_hostile_imbalance`](nash_unequal_width_hostile_imbalance.md) |
| `latent-interpolation` | 3 | [`interp_img_patch_shift`](interp_img_patch_shift.md), [`interp_saddle_barycentric`](interp_saddle_barycentric.md), [`interp_sparse_arc`](interp_sparse_arc.md) |
| `masked-observation` | 3 | [`fl_law5a_masked_obs_recovery`](fl_law5a_masked_obs_recovery.md), [`model_misgan_four_mode`](model_misgan_four_mode.md), [`model_misgan_four_mode_v2`](model_misgan_four_mode_v2.md) |
| `8d-hypercube` | 2 | [`bytegan_bigan_dictionary`](bytegan_bigan_dictionary.md), [`bytegan_hypercube8`](bytegan_hypercube8.md) |
| `8d-subspace` | 2 | [`model_misgan_four_mode`](model_misgan_four_mode.md), [`model_misgan_four_mode_v2`](model_misgan_four_mode_v2.md) |
| `bimodal-posterior` | 2 | [`ae_ddgan_bimodal_chain_v2`](ae_ddgan_bimodal_chain_v2.md), [`ddgan_bimodal_chain_v2`](ddgan_bimodal_chain_v2.md) |
| `bn-dcgan-1d-overdrive` | 2 | [`fl_law4_bn_conv_stability`](fl_law4_bn_conv_stability.md), [`fl_law4_realize_width_trust_kreiss`](fl_law4_realize_width_trust_kreiss.md) |
| `checkpoint-continuation` | 2 | [`five_word_joint_hold_v2`](five_word_joint_hold_v2.md), [`grid100_14k`](grid100_14k.md) |
| `codimension-1-manifold` | 2 | [`fl_law2_dissip_codim1_v2`](fl_law2_dissip_codim1_v2.md), [`fl_law2_pure_adversarial_codim1`](fl_law2_pure_adversarial_codim1.md) |
| `conditional-outer-tail` | 2 | [`fl_law3_cond_fiber_tail`](fl_law3_cond_fiber_tail.md), [`fl_law3_fiber_cond_and_bigan`](fl_law3_fiber_cond_and_bigan.md) |
| `continuous-bigan-inversion` | 2 | [`fl_law3_bigan_continuous_inv`](fl_law3_bigan_continuous_inv.md), [`fl_law3_fiber_cond_and_bigan`](fl_law3_fiber_cond_and_bigan.md) |
| `continuous-manifold` | 2 | [`interp_sparse_arc`](interp_sparse_arc.md), [`vector_spiral`](vector_spiral.md) |
| `core-spill-v4` | 2 | [`ring16_acquisition_v2`](ring16_acquisition_v2.md), [`vector_unequal_mass_v2`](vector_unequal_mass_v2.md) |
| `covariance-calibration` | 2 | [`ring16_acquisition_v2`](ring16_acquisition_v2.md), [`vector_unequal_width`](vector_unequal_width.md) |
| `cross-valley-averaging` | 2 | [`img_bars4`](img_bars4.md), [`img_bars4_residual16_v2`](img_bars4_residual16_v2.md) |
| `dcgan-conv2d` | 2 | [`dcgan_performance_r256`](dcgan_performance_r256.md), [`dcgan_performance_r64`](dcgan_performance_r64.md) |
| `dead-critic-ot-loophole` | 2 | [`fl_law4_cond_swap_deep_critic_v2`](fl_law4_cond_swap_deep_critic_v2.md), [`fl_law4_cond_swap_deep_critic_v3`](fl_law4_cond_swap_deep_critic_v3.md) |
| `deep-16-layer-critic` | 2 | [`fl_law4_cond_swap_deep_critic_v2`](fl_law4_cond_swap_deep_critic_v2.md), [`fl_law4_cond_swap_deep_critic_v3`](fl_law4_cond_swap_deep_critic_v3.md) |
| `discrete-atomic` | 2 | [`bytegan_bigan_dictionary`](bytegan_bigan_dictionary.md), [`bytegan_hypercube8`](bytegan_hypercube8.md) |
| `discrete-center-snapping` | 2 | [`fl_law3_bigan_continuous_inv`](fl_law3_bigan_continuous_inv.md), [`fl_law3_fiber_cond_and_bigan`](fl_law3_fiber_cond_and_bigan.md) |
| `discrete-vocabulary` | 2 | [`five_word_joint_hold_v2`](five_word_joint_hold_v2.md), [`five_word_joint_smoke_1800s`](five_word_joint_smoke_1800s.md) |
| `encoder-decoder-loop` | 2 | [`model_ae_gan_multimodal`](model_ae_gan_multimodal.md), [`model_ae_reconstruction`](model_ae_reconstruction.md) |
| `exact-capacity-prior` | 2 | [`bytegan_hypercube8`](bytegan_hypercube8.md), [`five_word_joint_smoke_1800s`](five_word_joint_smoke_1800s.md) |
| `finite-sample-memorization` | 2 | [`cap_finite_sample_critic_memorization`](cap_finite_sample_critic_memorization.md), [`cap_small_batch_critic_generalization`](cap_small_batch_critic_generalization.md) |
| `foreign-gpu-work` | 2 | [`grid25_convergence_efficiency`](grid25_convergence_efficiency.md), [`grid25_energy_to_quality`](grid25_energy_to_quality.md) |
| `high-d-32` | 2 | [`fl_law3_metric_orphan_d32_v3`](fl_law3_metric_orphan_d32_v3.md), [`fl_law4_cond_resbn_conv1x1_v3`](fl_law4_cond_resbn_conv1x1_v3.md) |
| `idle-baseline` | 2 | [`grid25_convergence_efficiency`](grid25_convergence_efficiency.md), [`grid25_energy_to_quality`](grid25_energy_to_quality.md) |
| `kl-identity` | 2 | [`model_vae_categorical`](model_vae_categorical.md), [`model_vae_hard`](model_vae_hard.md) |
| `latent-diffusion` | 2 | [`ae_ddgan_bimodal_chain_v2`](ae_ddgan_bimodal_chain_v2.md), [`ae_ddgan_gaussian_chain_v2`](ae_ddgan_gaussian_chain_v2.md) |
| `long-horizon-stability` | 2 | [`grid100_14k`](grid100_14k.md), [`ring_extension_v2`](ring_extension_v2.md) |
| `low-precision-quantization` | 2 | [`precision_gaussian_mxfp8`](precision_gaussian_mxfp8.md), [`precision_gaussian_nvfp4`](precision_gaussian_nvfp4.md) |
| `mean-canceling-orbit` | 2 | [`cap_curved_normal_dissipation`](cap_curved_normal_dissipation.md), [`fl_law2_dissip_codim1_v2`](fl_law2_dissip_codim1_v2.md) |
| `multi-objective-conflict` | 2 | [`ae_ddgan_gaussian_chain_v2`](ae_ddgan_gaussian_chain_v2.md), [`model_ae_gan_multimodal`](model_ae_gan_multimodal.md) |
| `neural-imputer` | 2 | [`model_misgan_four_mode`](model_misgan_four_mode.md), [`model_misgan_four_mode_v2`](model_misgan_four_mode_v2.md) |
| `no-yield` | 2 | [`grid25_convergence_efficiency`](grid25_convergence_efficiency.md), [`grid25_energy_to_quality`](grid25_energy_to_quality.md) |
| `noisy-atomic-codebook` | 2 | [`fl_law1_chart_smooth_and_atomic`](fl_law1_chart_smooth_and_atomic.md), [`fl_law1_noisy_atomic_codebook_v2`](fl_law1_noisy_atomic_codebook_v2.md) |
| `off-manifold-init` | 2 | [`nash_overpowered_critic_ring16`](nash_overpowered_critic_ring16.md), [`nash_unequal_width_hostile_imbalance`](nash_unequal_width_hostile_imbalance.md) |
| `quality-relapse` | 2 | [`grid25_convergence_efficiency`](grid25_convergence_efficiency.md), [`grid25_energy_to_quality`](grid25_energy_to_quality.md) |
| `rank-collapse` | 2 | [`fl_law4_cond_swap_deep_critic_v2`](fl_law4_cond_swap_deep_critic_v2.md), [`fl_law4_cond_swap_deep_critic_v3`](fl_law4_cond_swap_deep_critic_v3.md) |
| `rare-1pct-tanh-rail` | 2 | [`fl_law4_narrow_trust_kreiss`](fl_law4_narrow_trust_kreiss.md), [`fl_law4_realize_width_trust_kreiss`](fl_law4_realize_width_trust_kreiss.md) |
| `rare-mode` | 2 | [`fl_law41_trust_rare1pct_tanh`](fl_law41_trust_rare1pct_tanh.md), [`vector_unequal_mass_v2`](vector_unequal_mass_v2.md) |
| `ray-length-ambiguity` | 2 | [`t3_iso_scale_mass_8x`](t3_iso_scale_mass_8x.md), [`vector_unequal_width`](vector_unequal_width.md) |
| `scale-equivariance` | 2 | [`fl_law44_two_scale_stationary`](fl_law44_two_scale_stationary.md), [`fl_law4_cond_scale_shock_and_nvfp4`](fl_law4_cond_scale_shock_and_nvfp4.md) |
| `screening-horizon` | 2 | [`fl_law3_highd_orphan_d32_v2`](fl_law3_highd_orphan_d32_v2.md), [`t3_iso_beyond_horizon_init`](t3_iso_beyond_horizon_init.md) |
| `skip-free-conditioning` | 2 | [`fl_law4_cond_swap_deep_critic_v2`](fl_law4_cond_swap_deep_critic_v2.md), [`fl_law4_cond_swap_deep_critic_v3`](fl_law4_cond_swap_deep_critic_v3.md) |
| `sparse-stratum-budget` | 2 | [`fl_law3_cond_fiber_tail`](fl_law3_cond_fiber_tail.md), [`fl_law3_fiber_cond_and_bigan`](fl_law3_fiber_cond_and_bigan.md) |
| `sustained-settling` | 2 | [`gaussian1d_smoke_v2`](gaussian1d_smoke_v2.md), [`vector_overlap`](vector_overlap.md) |
| `theory-isolation` | 2 | [`t3_iso_beyond_horizon_init`](t3_iso_beyond_horizon_init.md), [`t3_iso_scale_mass_8x`](t3_iso_scale_mass_8x.md) |
| `three-curve-capacity-contrast` | 2 | [`cap_cond_finite_sample_memorization`](cap_cond_finite_sample_memorization.md), [`cap_finite_sample_critic_memorization`](cap_finite_sample_critic_memorization.md) |
| `unequal-mass` | 2 | [`fl_law1_aniso_unequal_modes`](fl_law1_aniso_unequal_modes.md), [`vector_unequal_mass_v2`](vector_unequal_mass_v2.md) |
| `variational-posterior` | 2 | [`model_vae_categorical`](model_vae_categorical.md), [`model_vae_hard`](model_vae_hard.md) |
| `width-mismatch-16x` | 2 | [`fl_law4_narrow_trust_kreiss`](fl_law4_narrow_trust_kreiss.md), [`fl_law4_realize_width_trust_kreiss`](fl_law4_realize_width_trust_kreiss.md) |
| `zero-sigma-prior` | 2 | [`interp_saddle_barycentric`](interp_saddle_barycentric.md), [`interp_sparse_arc`](interp_sparse_arc.md) |
| `16-layer-mlp` | 1 | [`grid100_mlp16_10k`](grid100_mlp16_10k.md) |
| `3d-128d-above-64d-threshold` | 1 | [`cap_3d_discrete_thermal_settling`](cap_3d_discrete_thermal_settling.md) |
| `3d-curved-surface` | 1 | [`interp_saddle_barycentric`](interp_saddle_barycentric.md) |
| `3d-discrete-conditional-dispersion` | 1 | [`cap_3d_small_strata_dispersion`](cap_3d_small_strata_dispersion.md) |
| `3d-sequence-tensor-shape-preservation` | 1 | [`cap_3d_tensor_reshape_and_op_parity`](cap_3d_tensor_reshape_and_op_parity.md) |
| `3d-sequence-transformer-conditioning` | 1 | [`cap_3d_discrete_cond_diversity`](cap_3d_discrete_cond_diversity.md) |
| `4d-subspace` | 1 | [`fl_law5a_masked_obs_recovery`](fl_law5a_masked_obs_recovery.md) |
| `additive-gauge-shift` | 1 | [`cap_paired_scale_critic`](cap_paired_scale_critic.md) |
| `aliasing` | 1 | [`cpu_update_overhead`](cpu_update_overhead.md) |
| `ambient-nuisance-62d` | 1 | [`fl_law3_metric_intrinsic_d64_v2`](fl_law3_metric_intrinsic_d64_v2.md) |
| `ambient-shrinkage-bias` | 1 | [`fl_law3_obs_indep_mask_v2`](fl_law3_obs_indep_mask_v2.md) |
| `analytical-chi2-tail-eval` | 1 | [`fl_law3_cond_fiber_tail`](fl_law3_cond_fiber_tail.md) |
| `anisotropic-10to1` | 1 | [`fl_law1_aniso_unequal_modes`](fl_law1_aniso_unequal_modes.md) |
| `anisotropic-covariance` | 1 | [`vector_anisotropic`](vector_anisotropic.md) |
| `antiparallel-gradients` | 1 | [`cap_pareto_conflict`](cap_pareto_conflict.md) |
| `attention-bound-sequence-transformer-overhead` | 1 | [`cap_3d_seq_probe_efficiency`](cap_3d_seq_probe_efficiency.md) |
| `background-mean-flat-critic-saddle` | 1 | [`cap_3d_sparse_critic_revival`](cap_3d_sparse_critic_revival.md) |
| `batch-normalized-critic-forward-accounting` | 1 | [`cap_3d_seq_probe_efficiency`](cap_3d_seq_probe_efficiency.md) |
| `batch-size-starved-regularization` | 1 | [`cap_small_batch_critic_generalization`](cap_small_batch_critic_generalization.md) |
| `batchnorm-critic-mode` | 1 | [`bn_dcgan_rgb32_b256_diagnostic`](bn_dcgan_rgb32_b256_diagnostic.md) |
| `batchnorm-optimizer-stability` | 1 | [`bn_dcgan_rgb32_b256_diagnostic`](bn_dcgan_rgb32_b256_diagnostic.md) |
| `beyond-horizon-init` | 1 | [`t3_iso_beyond_horizon_init`](t3_iso_beyond_horizon_init.md) |
| `borell-tis-cliff` | 1 | [`grid100`](grid100.md) |
| `capacity-mismatch` | 1 | [`fl_law1_noisy_atomic_codebook_v2`](fl_law1_noisy_atomic_codebook_v2.md) |
| `carrier-subtracted-control` | 1 | [`cap_cond_carrier_lockdown`](cap_cond_carrier_lockdown.md) |
| `chart-duality` | 1 | [`fl_law1_chart_smooth_and_atomic`](fl_law1_chart_smooth_and_atomic.md) |
| `checkpoint-producer` | 1 | [`zero_tanh_smoke`](zero_tanh_smoke.md) |
| `clock-invariance` | 1 | [`clockfree_audit_measurement_v1`](clockfree_audit_measurement_v1.md) |
| `cohort-isolated-nvml` | 1 | [`fl_law5_energy_action_frontier`](fl_law5_energy_action_frontier.md) |
| `compound-3d-bytegan-transformer` | 1 | [`seq3d_bytegan_transformer_stretch`](seq3d_bytegan_transformer_stretch.md) |
| `compound-slider-adapter` | 1 | [`slider_adapter_combined_stretch`](slider_adapter_combined_stretch.md) |
| `computable-lp-global-minimum` | 1 | [`global_minima_lp_polytope`](global_minima_lp_polytope.md) |
| `condition-adherence-under-regularization` | 1 | [`cap_cond_finite_sample_memorization`](cap_cond_finite_sample_memorization.md) |
| `conditional-bimodal-z-diversity` | 1 | [`cap_3d_discrete_cond_diversity`](cap_3d_discrete_cond_diversity.md) |
| `conditional-class-overlap` | 1 | [`cgan_overlapping_classes`](cgan_overlapping_classes.md) |
| `conditional-fiber-deconfounding` | 1 | [`cap_cond_fiber_bipolar_det`](cap_cond_fiber_bipolar_det.md) |
| `conditional-finite-sample-memorization` | 1 | [`cap_cond_finite_sample_memorization`](cap_cond_finite_sample_memorization.md) |
| `conditioned-settling-and-probe-economy` | 1 | [`seq3d_bytegan_transformer_stretch`](seq3d_bytegan_transformer_stretch.md) |
| `conditioning-modality-invariance-of-cooling` | 1 | [`cap_3d_discrete_thermal_settling`](cap_3d_discrete_thermal_settling.md) |
| `continuous-rgb32-b256` | 1 | [`bn_dcgan_rgb32_b256_diagnostic`](bn_dcgan_rgb32_b256_diagnostic.md) |
| `conv1d-k1-vs-linear-isomorphism` | 1 | [`cap_3d_tensor_reshape_and_op_parity`](cap_3d_tensor_reshape_and_op_parity.md) |
| `conv1x1-isomorphism` | 1 | [`fl_law42_deep_resbn_and_conv1x1_v2`](fl_law42_deep_resbn_and_conv1x1_v2.md) |
| `conv2d-batchnorm-stability` | 1 | [`fl_law4_bn_conv_stability`](fl_law4_bn_conv_stability.md) |
| `conv2d-only-spatial-cap-blind-spot` | 1 | [`cap_3d_transformer_margin_saturation`](cap_3d_transformer_margin_saturation.md) |
| `convergence-rate-gate` | 1 | [`fl_law5_energy_action_frontier`](fl_law5_energy_action_frontier.md) |
| `corner-cutting` | 1 | [`interp_paired_arc`](interp_paired_arc.md) |
| `critic-logit-band` | 1 | [`fl_law4_bn_conv_stability`](fl_law4_bn_conv_stability.md) |
| `cross-law-valley-starvation` | 1 | [`fl_law4_cond_swap_deep_critic_v3`](fl_law4_cond_swap_deep_critic_v3.md) |
| `curved-codim1-normal-bundle` | 1 | [`cap_curved_normal_dissipation`](cap_curved_normal_dissipation.md) |
| `curved-manifold-chords` | 1 | [`fl_law1_chart_smooth_and_atomic`](fl_law1_chart_smooth_and_atomic.md) |
| `curved-support` | 1 | [`vector_spiral`](vector_spiral.md) |
| `dead-critic-loophole` | 1 | [`fl_law2_dissip_codim1_v2`](fl_law2_dissip_codim1_v2.md) |
| `dead-relu-local-minimum` | 1 | [`global_minima_algebraic_net`](global_minima_algebraic_net.md) |
| `deep-critic-16l` | 1 | [`fl_law42_swap_deep_critic_16l`](fl_law42_swap_deep_critic_16l.md) |
| `dense-convergence-gate` | 1 | [`ring_extension_v2`](ring_extension_v2.md) |
| `deterministic-conditional-edit` | 1 | [`cap_cond_fiber_bipolar_det`](cap_cond_fiber_bipolar_det.md) |
| `dim-le-64-auto-hollow-cutoff-cliff` | 1 | [`cap_3d_small_strata_dispersion`](cap_3d_small_strata_dispersion.md) |
| `dimension-radius-scale-equivariance` | 1 | [`cap_3d_transformer_margin_saturation`](cap_3d_transformer_margin_saturation.md) |
| `direct-ot-bypass-closed` | 1 | [`cap_curved_normal_dissipation`](cap_curved_normal_dissipation.md) |
| `discontinuous-normal-cone-jumps` | 1 | [`global_minima_lp_polytope`](global_minima_lp_polytope.md) |
| `discrete-conditioned-equilibrium-settling` | 1 | [`cap_3d_discrete_thermal_settling`](cap_3d_discrete_thermal_settling.md) |
| `distribution-matching` | 1 | [`vector_overlap`](vector_overlap.md) |
| `double-backward-ad` | 1 | [`fl_law2_deriv_smooth_vit`](fl_law2_deriv_smooth_vit.md) |
| `double-exposure-ghosting` | 1 | [`interp_img_patch_shift`](interp_img_patch_shift.md) |
| `endpoint-collapse` | 1 | [`interp_paired_arc`](interp_paired_arc.md) |
| `energy-action-frontier` | 1 | [`fl_law5_energy_action_frontier`](fl_law5_energy_action_frontier.md) |
| `energy-telemetry` | 1 | [`dcgan_performance_r256`](dcgan_performance_r256.md) |
| `exact-minimal-capacity` | 1 | [`global_minima_algebraic_net`](global_minima_algebraic_net.md) |
| `extreme-polytope-vertices` | 1 | [`global_minima_lp_polytope`](global_minima_lp_polytope.md) |
| `extreme-scale-1e-5x` | 1 | [`fl_law44_two_scale_stationary`](fl_law44_two_scale_stationary.md) |
| `extreme-scale-1e4x` | 1 | [`fl_law44_two_scale_stationary`](fl_law44_two_scale_stationary.md) |
| `finite-prior-enumeration` | 1 | [`img_stripes2`](img_stripes2.md) |
| `fp32-baseline` | 1 | [`precision_gaussian_fp32`](precision_gaussian_fp32.md) |
| `fp32-precision-parity` | 1 | [`fl_law4_cond_resbn_conv1x1_v3`](fl_law4_cond_resbn_conv1x1_v3.md) |
| `frozen-critic` | 1 | [`functional_trust_trajectory`](functional_trust_trajectory.md) |
| `frozen-player` | 1 | [`two_player_balance_windows`](two_player_balance_windows.md) |
| `full-gan-trainer` | 1 | [`fl_law3_obs_indep_mask_v2`](fl_law3_obs_indep_mask_v2.md) |
| `fwad-probe-count-dim-cliff-1024` | 1 | [`cap_3d_seq_probe_efficiency`](cap_3d_seq_probe_efficiency.md) |
| `haar-rotated-64d` | 1 | [`fl_law5b_intrinsic_subspace_d64`](fl_law5b_intrinsic_subspace_d64.md) |
| `hard-routing` | 1 | [`model_vae_hard`](model_vae_hard.md) |
| `hardware-invariant-aten-dispatch-scaling` | 1 | [`cap_3d_mixed_cond_stratum_scaling`](cap_3d_mixed_cond_stratum_scaling.md) |
| `healthy-reference-drift` | 1 | [`rotated_critic_mode_recovery`](rotated_critic_mode_recovery.md) |
| `high-cardinality-int64-32-context` | 1 | [`seq3d_bytegan_transformer_stretch`](seq3d_bytegan_transformer_stretch.md) |
| `high-cardinality-multi-token-discrete-conditioning` | 1 | [`cap_3d_discrete_cond_diversity`](cap_3d_discrete_cond_diversity.md) |
| `high-dim-conditioning-d64` | 1 | [`cap_highd_cond_fiber_bank`](cap_highd_cond_fiber_bank.md) |
| `high-dim-output-d512` | 1 | [`cap_highd_cond_fiber_bank`](cap_highd_cond_fiber_bank.md) |
| `high-dim-spatial-cond-2048` | 1 | [`slider_adapter_combined_stretch`](slider_adapter_combined_stretch.md) |
| `high-euclidean-radius-margin-saturation` | 1 | [`cap_3d_transformer_margin_saturation`](cap_3d_transformer_margin_saturation.md) |
| `high-res-conv` | 1 | [`dcgan_performance_r256`](dcgan_performance_r256.md) |
| `high-snr-carrier-plus-det-edit` | 1 | [`slider_adapter_combined_stretch`](slider_adapter_combined_stretch.md) |
| `high-snr-conditional-carrier` | 1 | [`cap_cond_carrier_lockdown`](cap_cond_carrier_lockdown.md) |
| `hook-injected-frozen-backbone-trust` | 1 | [`cap_cond_secant_and_thermal`](cap_cond_secant_and_thermal.md) |
| `hook-lora-bottleneck-frozen-backbone` | 1 | [`slider_adapter_combined_stretch`](slider_adapter_combined_stretch.md) |
| `horizon-screening` | 1 | [`fl_law3_metric_orphan_d32_v3`](fl_law3_metric_orphan_d32_v3.md) |
| `image-dimension-scaling` | 1 | [`fl_law2_deriv_gn_vit_sprites_v3`](fl_law2_deriv_gn_vit_sprites_v3.md) |
| `independent-masks` | 1 | [`fl_law3_obs_indep_mask_v2`](fl_law3_obs_indep_mask_v2.md) |
| `interior-reflection` | 1 | [`interp_paired_arc`](interp_paired_arc.md) |
| `intra-mode-rank` | 1 | [`fl_law1_highd_rank_d32_v2`](fl_law1_highd_rank_d32_v2.md) |
| `intrinsic-subspace` | 1 | [`fl_law5b_intrinsic_subspace_d64`](fl_law5b_intrinsic_subspace_d64.md) |
| `joint-encoder-discriminator` | 1 | [`fl_law3_bigan_continuous_inv`](fl_law3_bigan_continuous_inv.md) |
| `kreiss-blowup` | 1 | [`nash_overpowered_generator_ring16`](nash_overpowered_generator_ring16.md) |
| `kreiss-transient-control` | 1 | [`fl_law4_narrow_trust_kreiss`](fl_law4_narrow_trust_kreiss.md) |
| `ks-cdf-gate` | 1 | [`gaussian1d_smoke_v2`](gaussian1d_smoke_v2.md) |
| `large-batch` | 1 | [`dcgan_performance_b64`](dcgan_performance_b64.md) |
| `late-cold-coordinate-wakeup` | 1 | [`cap_temporal_shock_and_cold_wakeup`](cap_temporal_shock_and_cold_wakeup.md) |
| `late-mean-drift-and-step-jitter-chatter` | 1 | [`cap_3d_discrete_thermal_settling`](cap_3d_discrete_thermal_settling.md) |
| `likelihood-overlap` | 1 | [`cap_encoder_posterior_odds`](cap_encoder_posterior_odds.md) |
| `linear-conv1x1-isomorphism` | 1 | [`fl_law4_cond_resbn_conv1x1_v3`](fl_law4_cond_resbn_conv1x1_v3.md) |
| `localized-spatial-modes` | 1 | [`img_blobs4`](img_blobs4.md) |
| `logit-gauge-anchor` | 1 | [`fl_law2_deriv_gn_vit_sprites_v3`](fl_law2_deriv_gn_vit_sprites_v3.md) |
| `logit-gauge-drift` | 1 | [`fl_law2_dissip_codim1_v2`](fl_law2_dissip_codim1_v2.md) |
| `mantissa-exponent-step` | 1 | [`fl_law4_cond_scale_shock_and_nvfp4`](fl_law4_cond_scale_shock_and_nvfp4.md) |
| `marginal-preserving-routing-damage` | 1 | [`cap_encoder_posterior_odds`](cap_encoder_posterior_odds.md) |
| `matched-input-hidden-trajectory` | 1 | [`operator_parity_residual_rmsnorm_v1`](operator_parity_residual_rmsnorm_v1.md) |
| `matched-observation-noise` | 1 | [`matched_hex_codebook_noise`](matched_hex_codebook_noise.md) |
| `matched-terminal-functions` | 1 | [`functional_trust_trajectory`](functional_trust_trajectory.md) |
| `mixed-continuous-and-high-cardinality-discrete-conditioning` | 1 | [`cap_3d_mixed_cond_stratum_scaling`](cap_3d_mixed_cond_stratum_scaling.md) |
| `mixed-derivative-bias` | 1 | [`fl_law2_deriv_smooth_vit`](fl_law2_deriv_smooth_vit.md) |
| `mode-consistency` | 1 | [`ring16_bigan_continuous`](ring16_bigan_continuous.md) |
| `mode-retention` | 1 | [`ring_extension_v2`](ring_extension_v2.md) |
| `momentum-stability-ceiling` | 1 | [`cap_pure_adversarial_rotation`](cap_pure_adversarial_rotation.md) |
| `multi-input-conditional-secant-trust` | 1 | [`cap_cond_secant_and_thermal`](cap_cond_secant_and_thermal.md) |
| `multiscale-core-hierarchy` | 1 | [`fl_law3_metric_orphan_d32_v3`](fl_law3_metric_orphan_d32_v3.md) |
| `multiscale-widths-4x` | 1 | [`fl_law3_metric_intrinsic_d64_v2`](fl_law3_metric_intrinsic_d64_v2.md) |
| `mxfp8` | 1 | [`precision_gaussian_mxfp8`](precision_gaussian_mxfp8.md) |
| `nested-state` | 1 | [`cpu_update_overhead`](cpu_update_overhead.md) |
| `non-axis-aligned` | 1 | [`rotated100`](rotated100.md) |
| `non-degeneracy-revival-above-transport-dim-cap` | 1 | [`cap_3d_sparse_critic_revival`](cap_3d_sparse_critic_revival.md) |
| `non-stationary-scale-shock` | 1 | [`cap_temporal_shock_and_cold_wakeup`](cap_temporal_shock_and_cold_wakeup.md) |
| `nonstationary-ring-warmup-dispatch-growth` | 1 | [`cap_3d_mixed_cond_stratum_scaling`](cap_3d_mixed_cond_stratum_scaling.md) |
| `normal-orbit-cycles` | 1 | [`fl_law2_pure_adversarial_codim1`](fl_law2_pure_adversarial_codim1.md) |
| `nvfp4` | 1 | [`precision_gaussian_nvfp4`](precision_gaussian_nvfp4.md) |
| `nvfp4-4bit-quantization` | 1 | [`fl_law4_cond_scale_shock_and_nvfp4`](fl_law4_cond_scale_shock_and_nvfp4.md) |
| `observation-injectivity` | 1 | [`fl_law5a_masked_obs_recovery`](fl_law5a_masked_obs_recovery.md) |
| `off-basis-growth` | 1 | [`rotated_critic_mode_recovery`](rotated_critic_mode_recovery.md) |
| `one-arm-gain-damage` | 1 | [`cap_paired_scale_critic`](cap_paired_scale_critic.md) |
| `optimizer-state-bandwidth` | 1 | [`fl_law5_energy_action_frontier`](fl_law5_energy_action_frontier.md) |
| `outer-tail-conditional-covariance` | 1 | [`cap_highd_cond_fiber_bank`](cap_highd_cond_fiber_bank.md) |
| `output-only-metrics` | 1 | [`cap_temporal_shock_and_cold_wakeup`](cap_temporal_shock_and_cold_wakeup.md) |
| `overlapping-support` | 1 | [`vector_overlap`](vector_overlap.md) |
| `overparameterized-spatial-critic` | 1 | [`cap_finite_sample_critic_memorization`](cap_finite_sample_critic_memorization.md) |
| `oversized-step` | 1 | [`functional_trust_trajectory`](functional_trust_trajectory.md) |
| `paired-unit-change` | 1 | [`cap_paired_scale_critic`](cap_paired_scale_critic.md) |
| `partial-observability` | 1 | [`fl_law3_obs_indep_mask_v2`](fl_law3_obs_indep_mask_v2.md) |
| `peak-norm-freeze` | 1 | [`cap_temporal_shock_and_cold_wakeup`](cap_temporal_shock_and_cold_wakeup.md) |
| `per-stratum-cpu-loop-latency-blowup` | 1 | [`cap_3d_mixed_cond_stratum_scaling`](cap_3d_mixed_cond_stratum_scaling.md) |
| `permuted-pair-interiors` | 1 | [`interp_paired_arc`](interp_paired_arc.md) |
| `permuted-query-correspondence` | 1 | [`operator_parity_residual_rmsnorm_v1`](operator_parity_residual_rmsnorm_v1.md) |
| `photometric-intensity` | 1 | [`img_intensity2`](img_intensity2.md) |
| `piecewise-linear-kink` | 1 | [`global_minima_algebraic_net`](global_minima_algebraic_net.md) |
| `planted-global-minimum` | 1 | [`global_minima_algebraic_net`](global_minima_algebraic_net.md) |
| `point-mass-dirac` | 1 | [`zero_tanh_smoke`](zero_tanh_smoke.md) |
| `posterior-collapse` | 1 | [`model_vae_categorical`](model_vae_categorical.md) |
| `precision-control` | 1 | [`precision_gaussian_fp32`](precision_gaussian_fp32.md) |
| `premature-step-scale-lockdown` | 1 | [`cap_cond_carrier_lockdown`](cap_cond_carrier_lockdown.md) |
| `projection-conditioned-spatial-critic` | 1 | [`cap_cond_finite_sample_memorization`](cap_cond_finite_sample_memorization.md) |
| `projection-critic` | 1 | [`cgan_overlapping_classes`](cgan_overlapping_classes.md) |
| `pure-adversarial-rotation` | 1 | [`cap_pure_adversarial_rotation`](cap_pure_adversarial_rotation.md) |
| `pushforward-trust` | 1 | [`fl_law41_trust_rare1pct_tanh`](fl_law41_trust_rare1pct_tanh.md) |
| `rare-only-excursion` | 1 | [`functional_trust_trajectory`](functional_trust_trajectory.md) |
| `recipe-owned-prior-lr` | 1 | [`model_misgan_four_mode_v2`](model_misgan_four_mode_v2.md) |
| `reconstruction-only` | 1 | [`model_ae_reconstruction`](model_ae_reconstruction.md) |
| `redundant-matrix-products` | 1 | [`cpu_update_overhead`](cpu_update_overhead.md) |
| `resbn-8-blocks` | 1 | [`fl_law4_cond_resbn_conv1x1_v3`](fl_law4_cond_resbn_conv1x1_v3.md) |
| `resbn-depth` | 1 | [`fl_law42_deep_resbn_and_conv1x1_v2`](fl_law42_deep_resbn_and_conv1x1_v2.md) |
| `reshape-invariance-3d-vs-2d` | 1 | [`cap_3d_tensor_reshape_and_op_parity`](cap_3d_tensor_reshape_and_op_parity.md) |
| `residual-upsample-conv` | 1 | [`img_bars4_residual16_v2`](img_bars4_residual16_v2.md) |
| `restart-parity` | 1 | [`clockfree_audit_measurement_v1`](clockfree_audit_measurement_v1.md) |
| `reversed-margin` | 1 | [`two_player_balance_windows`](two_player_balance_windows.md) |
| `reversed-player-capacity` | 1 | [`two_player_balance_windows`](two_player_balance_windows.md) |
| `rgb-sprites-32x32` | 1 | [`fl_law2_groupnorm_and_vit_sprites_v2`](fl_law2_groupnorm_and_vit_sprites_v2.md) |
| `rotated-ellipses` | 1 | [`vector_anisotropic`](vector_anisotropic.md) |
| `same-direction-gain-damage` | 1 | [`mixed_derivative_r1r2`](mixed_derivative_r1r2.md) |
| `same-particle-local-noise` | 1 | [`cap_encoder_posterior_odds`](cap_encoder_posterior_odds.md) |
| `scale-imbalance` | 1 | [`cap_pareto_conflict`](cap_pareto_conflict.md) |
| `scale-span-7-decades` | 1 | [`fl_law4_cond_scale_shock_and_nvfp4`](fl_law4_cond_scale_shock_and_nvfp4.md) |
| `sdpa-fwad-compatibility` | 1 | [`fl_law2_groupnorm_and_vit_sprites_v2`](fl_law2_groupnorm_and_vit_sprites_v2.md) |
| `shared-atom-coverage` | 1 | [`matched_hex_codebook_noise`](matched_hex_codebook_noise.md) |
| `sign-reversal` | 1 | [`mixed_derivative_r1r2`](mixed_derivative_r1r2.md) |
| `singleton-stratum-paired-regression-collapse` | 1 | [`cap_3d_discrete_cond_diversity`](cap_3d_discrete_cond_diversity.md) |
| `sketched-fiber-bank` | 1 | [`cap_highd_cond_fiber_bank`](cap_highd_cond_fiber_bank.md) |
| `skewed-codebook` | 1 | [`matched_hex_codebook_noise`](matched_hex_codebook_noise.md) |
| `small-batch-b2-b4` | 1 | [`cap_small_batch_critic_generalization`](cap_small_batch_critic_generalization.md) |
| `small-batch-b2-finite-n64` | 1 | [`slider_adapter_combined_stretch`](slider_adapter_combined_stretch.md) |
| `small-batch-starvation` | 1 | [`fl_law1_aniso_unequal_modes`](fl_law1_aniso_unequal_modes.md) |
| `small-discrete-strata-diagonal-leakage` | 1 | [`cap_3d_small_strata_dispersion`](cap_3d_small_strata_dispersion.md) |
| `small-edit-over-large-carrier` | 1 | [`cap_cond_carrier_lockdown`](cap_cond_carrier_lockdown.md) |
| `smooth-silu-sdpa` | 1 | [`fl_law2_deriv_smooth_vit`](fl_law2_deriv_smooth_vit.md) |
| `sparse-bipolar-sequence-bimodality` | 1 | [`seq3d_bytegan_transformer_stretch`](seq3d_bytegan_transformer_stretch.md) |
| `sparse-onehot-flat-1152d-pm1` | 1 | [`cap_3d_sparse_critic_revival`](cap_3d_sparse_critic_revival.md) |
| `sparse-onehot-highd-3d-4608d` | 1 | [`cap_3d_sparse_critic_revival`](cap_3d_sparse_critic_revival.md) |
| `spatial-heuristic-misclassification` | 1 | [`cap_3d_tensor_reshape_and_op_parity`](cap_3d_tensor_reshape_and_op_parity.md) |
| `spurious-bipolar-z-splitting` | 1 | [`cap_cond_fiber_bipolar_det`](cap_cond_fiber_bipolar_det.md) |
| `stable-shear` | 1 | [`functional_trust_trajectory`](functional_trust_trajectory.md) |
| `staggered-lattice` | 1 | [`staggered100`](staggered100.md) |
| `state-hygiene` | 1 | [`clockfree_audit_measurement_v1`](clockfree_audit_measurement_v1.md) |
| `stateless-exact-ror-gradient-fidelity` | 1 | [`cap_3d_seq_probe_efficiency`](cap_3d_seq_probe_efficiency.md) |
| `stationary-functions` | 1 | [`operator_parity_residual_rmsnorm_v1`](operator_parity_residual_rmsnorm_v1.md) |
| `stiff-high-gain-generator` | 1 | [`cap_cond_secant_and_thermal`](cap_cond_secant_and_thermal.md) |
| `symplectic-limit-cycle` | 1 | [`cap_pure_adversarial_rotation`](cap_pure_adversarial_rotation.md) |
| `temporary-allocations` | 1 | [`cpu_update_overhead`](cpu_update_overhead.md) |
| `thermal-floor-equilibrium-chatter` | 1 | [`cap_cond_secant_and_thermal`](cap_cond_secant_and_thermal.md) |
| `tight-rmse` | 1 | [`img_intensity2`](img_intensity2.md) |
| `training-set-copying-bypass` | 1 | [`cap_finite_sample_critic_memorization`](cap_finite_sample_critic_memorization.md) |
| `transport-only-generator` | 1 | [`two_player_balance_windows`](two_player_balance_windows.md) |
| `two-player-logit-band` | 1 | [`fl_law4_realize_width_trust_kreiss`](fl_law4_realize_width_trust_kreiss.md) |
| `underestimated-jvp` | 1 | [`functional_trust_trajectory`](functional_trust_trajectory.md) |
| `unequal-mass-6to1` | 1 | [`fl_law3_metric_intrinsic_d64_v2`](fl_law3_metric_intrinsic_d64_v2.md) |
| `unequal-normal-cone-masses` | 1 | [`global_minima_lp_polytope`](global_minima_lp_polytope.md) |
| `unequal-response` | 1 | [`two_player_balance_windows`](two_player_balance_windows.md) |
| `unmodified-gan-trainer` | 1 | [`cap_small_batch_critic_generalization`](cap_small_batch_critic_generalization.md) |
| `vanishing-displacement` | 1 | [`cap_pareto_conflict`](cap_pareto_conflict.md) |
| `weak-rotated-modes` | 1 | [`rotated_critic_mode_recovery`](rotated_critic_mode_recovery.md) |
| `whitened-slope-band` | 1 | [`fl_law2_deriv_gn_vit_sprites_v3`](fl_law2_deriv_gn_vit_sprites_v3.md) |
| `whole-layer-expansion` | 1 | [`rotated_critic_mode_recovery`](rotated_critic_mode_recovery.md) |
| `wide-channels` | 1 | [`dcgan_performance_w128`](dcgan_performance_w128.md) |
| `within-class-amplitude-contraction` | 1 | [`cap_3d_small_strata_dispersion`](cap_3d_small_strata_dispersion.md) |
| `within-class-variance` | 1 | [`cgan_overlapping_classes`](cgan_overlapping_classes.md) |
| `zero-covariance-nullspace` | 1 | [`cap_curved_normal_dissipation`](cap_curved_normal_dissipation.md) |
| `zero-fiber-variance-target` | 1 | [`cap_cond_fiber_bipolar_det`](cap_cond_fiber_bipolar_det.md) |
| `zero-gradient` | 1 | [`mixed_derivative_r1r2`](mixed_derivative_r1r2.md) |
| `zero-norm-1d-rope-transformer-512d` | 1 | [`seq3d_bytegan_transformer_stretch`](seq3d_bytegan_transformer_stretch.md) |
| `zero-norm-1d-rope-transformer-critic` | 1 | [`cap_3d_transformer_margin_saturation`](cap_3d_transformer_margin_saturation.md) |
| `zero-ot-bypass-closed` | 1 | [`cap_pure_adversarial_rotation`](cap_pure_adversarial_rotation.md) |
| `zero-sigma-particle-cloud` | 1 | [`fl_law1_chart_smooth_and_atomic`](fl_law1_chart_smooth_and_atomic.md) |
| `zero-thickness-support` | 1 | [`fl_law2_pure_adversarial_codim1`](fl_law2_pure_adversarial_codim1.md) |
| `zipf-8to1-skew` | 1 | [`fl_law1_noisy_atomic_codebook_v2`](fl_law1_noisy_atomic_codebook_v2.md) |

[Working theory of adversarial learning](../../../docs/theory-laws.md)
