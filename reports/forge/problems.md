<!-- Generated Forge problem list -->
# Unresolved training problems

[Full-suite leaderboard](technique-inventory.md) · [All test/protocol results](test-performance.md)

This page explains the outstanding tests, including the held failures. **Held means excluded from qualification, not solved:** these failures are included in the leaderboard's full-suite comparison. Passing one problem does not establish that the same configuration passes the whole suite.

Selected results below use one recorded recipe/source/runtime cohort per family. Research, diagnostic and historical configurations are named separately, with links to their original evidence. An oracle or hand-built solution demonstrates feasibility, not successful training. Not measured, blocked, timeout and error are never relabelled FAIL.

Passer summaries reflect the evidence audit dated **2026-12-24**. Selected-result tables are regenerated from the registered publication.

| Problem | What it tests | Has any configuration passed? |
| --- | --- | --- |
| [Learn narrow and broad clusters together](problems.md#vector_unequal_width) | Give four equally likely blobs different widths while preserving both their shapes and their equal probabilities. | Selected recorded PASS: Unified, WFR-Core. |
| [Learn stretched and tilted clusters](problems.md#vector_anisotropic) | Match the populations and shapes of three equally likely blobs stretched horizontally, vertically and diagonally. | Selected recorded PASS: Axiom, WFR-Core. |
| [Settle on an overlapping distribution](problems.md#vector_overlap) | Match the observable centre, spread and distribution of two overlapping blobs; no hidden component labels are required. | Selected recorded PASS: Unified, Axiom, WFR-Core. |
| [Generate all four bar images](problems.md#img_bars4) | Generate each of four simple bar pictures, rather than producing only a few convincing examples. | Selected recorded PASS: Unified, WFR-Core. |
| [Generate all four image corners](problems.md#img_blobs4) | Generate a small bright square at each of four corners, with enough clean examples of every corner. | Selected recorded PASS: Unified. |
| [Generate both brightness levels accurately](problems.md#img_intensity2) | Generate a square at either of two target brightnesses, with both levels represented and little brightness error. | Selected recorded PASS: Unified. |
| [A grid of 100 clusters](problems.md#grid100) | Learn all 100 small blobs with correct locations, populations and widths, scoring the current model's clean outputs without adding evaluation noise. | Selected recorded PASS: Unified, Axiom. |
| [A rotated grid of 100 clusters](problems.md#rotated100) | Learn all 100 small blobs with correct locations, populations and widths, scoring the current model's clean outputs without adding evaluation noise. | Selected recorded PASS: Unified, Axiom. |
| [A staggered grid of 100 clusters](problems.md#staggered100) | Learn all 100 small blobs with correct locations, populations and widths, scoring the current model's clean outputs without adding evaluation noise. | Selected recorded PASS: Unified, Axiom. |
| [Keep the 100-cluster grid correct for longer](problems.md#grid100_14k) | Continue a model that passed the 7,000-update 100-cluster test to 14,000 updates without losing quality. | Selected recorded PASS: Unified, Axiom. |
| [Learning must not depend on external clock labels](problems.md#clockfree_audit_measurement_v1) | Check that the same learning state and inputs produce the same update despite changed step labels, declared horizon, evaluation cadence or a save/restart. | Selected recorded PASS: Unified, Atlas, Axiom, BCAP, BISPF, EMPF, RHBI, WFR-Core. |
| [Learn the 100-cluster grid with a 16-layer residual MLP and bounded tanh head](problems.md#grid100_res16_tanh) | Recover all 100 Gaussian modes on `grid100` using a 16-layer identity-skip residual MLP generator and a bounded `S=5.25` scaled `tanh` output head without saturating the `\|x\| > 0.99 * 5.25` rails. | Selected recorded PASS: Unified. |
| [Learn a continuous 16-mode ring joint Encoder-Generator-Critic BiGAN](problems.md#ring16_bigan_continuous) | Train a continuous 2D multimodal joint BiGAN `(G(z), E(x), D(x, z))` on the 16-Gaussian ring (`MoGParticlePrior(sigma=0.1)`), simultaneously satisfying forward 16-mode generation and paired round-trip reconstruction `x -> G(E(x))`. | Selected recorded PASS: Unified. |
| [Reconstruct four noisy corner Gaussians and generate balanced independent modes (AE-GAN)](problems.md#model_ae_gan_multimodal) | Train a public-API multimodal AE-GAN to reconstruct four equally weighted corner Gaussians (`reconstruction_mse <= 0.025`, `reconstruction_mode_agreement >= 0.98`) while independently generating all four modes with balanced masses (`mass_tv <= 0.15`) and well-conditioned within-mode covariances (`0.10 <= eigen_ratio <= 4.0`) across the final five checks. | Selected recorded PASS: Unified, Atlas, BCAP, EMPF, GAN v3 release 0.7, K3P, KA2, R1/R2. |
| [Learn a Gaussian with 8-bit MXFP8 training arithmetic](problems.md#precision_gaussian_mxfp8) | Train from the shared deterministic initialization using Blackwell-format MXFP8 software-reference forward and backward GEMM operands; match the full scalar Gaussian law at five final checks. | Selected recorded PASS: Unified, Axiom. |
| [Learn a Gaussian with 4-bit NVFP4 training arithmetic](problems.md#precision_gaussian_nvfp4) | Train from the shared deterministic initialization using Blackwell-format NVFP4 software-reference forward and backward GEMM operands; match the full scalar Gaussian law at five final checks. | Selected recorded PASS: Unified. |
| [Interpolate unseen latent k-NN chords along a 270-degree circular arc from 12 zero-sigma particles without MoG](problems.md#interp_sparse_arc) | Train 12 discrete zero-sigma `ParticlePrior` locations and an MLP generator on a 2D circular arc (`R = 2.0`, `sigma = 0.03`) under protocol seed 0 so both endpoints (`endpoint_hq >= 0.85`) and unseen latent k-NN chords (`interp_hq >= 0.80`, `interp_arc_bins >= 22`, `midpoint_novelty >= 0.20`) stay on the curved manifold across five final live checks. | Selected recorded PASS: Unified, GAN v3 release 0.7, K3P, KA2, RHBI. |
| [Translate a sharp 2x2 patch smoothly across unseen latent chords in 8x8 images from 16 zero-sigma particles](problems.md#interp_img_patch_shift) | Train 16 zero-sigma `ParticlePrior` codes (`z_dim = 4`) and a `residual_upsample` convolutional generator on continuous single-patch 8x8 images so unseen latent k-NN chords render single sharp shifted patches (`interp_rmse <= 0.10`, `interp_peak >= 0.78`, `midpoint_novelty >= 0.18`, `quadrant_coverage == 4`) rather than 0.5-peak pixel double exposures. | Selected recorded PASS: Unified. |
| [Interpolate unseen 2D latent triangle barycenters across a curved 3D saddle sheet from 24 zero-sigma particles](problems.md#interp_saddle_barycentric) | Train 24 zero-sigma `ParticlePrior` locations (`z_dim = 2`) and a 3D-output MLP generator on $w = 0.8(x^2 - y^2) + 0.9\cos(0.75\pi x)\cos(0.75\pi y)$ so unseen 2D latent k-NN triangle barycenters stay on the curved surface (`barycenter_surface_mae <= 0.09`, `barycenter_hq >= 0.78`, `xy_bins_covered >= 12`, `barycenter_novelty >= 0.18`) across five final live checks. | Selected recorded PASS: Unified. |
| [Learn all 256 uint8 bytes on {-1, +1}^8 as an exact 1-to-1 zero-sigma particle codebook](problems.md#bytegan_hypercube8) | Train 256 zero-sigma `ParticlePrior` codes (`z_dim = 8`) and an unbounded MLP generator on uniform random `uint8` bytes encoded on `{-1, +1}^8` under protocol seed 0 so every enumerated particle lands within `bit_tol = 0.25` of a distinct hypercube corner (`valid_particle_fraction == 1.0`, `valid_unique_bytes == 256`, `rms_bit_error <= 0.12`) across five final clean live checks. | Selected recorded PASS: Unified, Axiom. |
| [Learn a bidirectional 1-to-1 256-byte dictionary over {-1, +1}^8 with a joint BiGAN](problems.md#bytegan_bigan_dictionary) | Train a joint BiGAN `(G(z), E(x), D(x, z))` with 256 zero-sigma `ParticlePrior` codes (`z_dim = 8`) over `public_components` so forward generation forms an exact 256-byte bijection (`valid_unique_bytes == 256`, `rms_bit_error <= 0.12`), round-trip reconstruction `G(E(x))` recovers every canonical byte (`recon_valid_exact_bytes == 256`, `recon_rms_bit_error <= 0.12`), and the encoder indexes all 256 distinct particles 1-to-1 (`encoder_particle_bijection_bytes == 256`) across five final clean live checks. | Selected recorded PASS: Unified, Axiom. |
| [Learn a continuous curved 2D spiral manifold](problems.md#vector_spiral) | Match continuous curved probability mass along a 1.5-turn Archimedes spiral with radial noise (sigma = 0.08), satisfying global sliced W1, mean, and covariance fidelity across five final clean checks. | Selected recorded PASS: Unified, WFR-Core. |
| [Particle VAE categorical posterior fidelity and KL identity](problems.md#model_vae_categorical) | Train a particle VAE with categorical posterior routing on two separated modes with low reconstruction MSE (<= 0.05), high shuffle-reconstruction ratio (>= 5.0), non-collapsed mutual information (>= 0.30), calibrated posterior noise variance, and exact KL identity (<= 1e-5). | Selected recorded PASS: Unified, BCAP, BISPF, EMPF, GAN v3 release 0.7. |
| [Particle VAE hard-assigned posterior fidelity and KL identity](problems.md#model_vae_hard) | Maintain reconstruction accuracy, shuffle-reconstruction sensitivity, posterior mutual information, calibrated posterior noise, and exact KL identity under hard-assigned discrete posterior routing. | Selected recorded PASS: Unified, BCAP, BISPF, EMPF, GAN v3 release 0.7, K3P, KA2, R1/R2, RHBI. |
| [Law 3A isolation: 8x width and 6x mass disparity with G = Identity](problems.md#t3_iso_scale_mass_8x) | Eliminate generator topology distortion via G = nn.Identity() over a 512-particle cloud with a smooth SiLU critic (critic_grad_med <= 1.0), isolating Law 3A W1 ray-length non-identifiability across an 8x mode-width ratio and 6x mass ratio. | Selected recorded PASS: Unified, Axiom. |
| [Clean Oracle-Free v2 AE + 4-Step DDGAN Bimodal Chain](problems.md#ae_ddgan_bimodal_chain_v2) | Clean oracle-free v2 AE-DDGAN bimodal chain coupling a learned particle autoencoder with four public DDGAN reverse steps under terminal_observations=1 and a calibrated 900s budget, with zero host-owned whitening, cluster tethering, or div_loss. | Selected recorded PASS: Unified. |
| [Clean Oracle-Free v2 AE + 4-Step DDGAN Gaussian Chain](problems.md#ae_ddgan_gaussian_chain_v2) | Clean oracle-free v2 AE-DDGAN Gaussian chain coupling a learned particle autoencoder with four public DDGAN reverse steps under terminal_observations=1 and zero host-owned whitening, target-mean cluster tethering, or div_loss. | Selected recorded PASS: Unified. |
| [Radford 32x32 BN-DCGAN (B=256) Convergence Gate & Throughput Telemetry](problems.md#bn_dcgan_rgb32_b256_diagnostic) | Bounded hermetic 1,200-step 32x32 RGB image convergence benchmark running a standard Radford BatchNorm DCGAN (B=256, z_dim=128) on a continuous 10-class RGB scene distribution (pooled 8x8 nn/med > 0.50) to catch BatchNorm critic train/eval collapse, optimizer period-2 limit cycles, and natural-image quality regressions while recording SHA-256-verified B=256 step latency as hardware-independent telemetry. | Selected recorded PASS: Unified, Axiom. |
| [Conditional Projection GAN on Overlapping Classes](problems.md#cgan_overlapping_classes) | Evaluates class-conditional generation with a Projection Discriminator on 4 overlapping 2D Gaussian classes (sigma=0.35), specifically checking that within-class variance and central overlap density (>= 0.55) are preserved. | Selected recorded PASS: Unified, WFR-Core. |
| [Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain](problems.md#ddgan_gaussian_chain_v2) | Clean oracle-free v2 DDGAN Gaussian chain testing public conditional reverse transitions and final ancestral distribution accuracy with calibrated terminal_observations=1 and zero host-owned target-variance div_loss. | Selected recorded PASS: Unified. |
| [Five-Word Joint BiGAN 4k Retention Hold (v2, 600s Cap)](problems.md#five_word_joint_hold_v2) | Continues the candidate's earliest confirmed passing `five_word_joint_smoke_1800s` checkpoint for 4,000 updates, requiring all 25 checks (exact restored state plus 24 scheduled continuation checks) and their independent confirmations to pass without drift. | Selected recorded PASS: Unified. |
| [Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K)](problems.md#fl_law1_aniso_unequal_modes) | Falsification probe targeting Law 1 defects D-06 & D-07: places 8 rotated 10:1 anisotropic Gaussian ellipses (sigma_major=0.25, sigma_minor=0.025) with 4:1 weight skew on a ring under severe minibatch starvation (B=16 << P=256). | No selected recorded PASS; see exact outcomes and dated diagnostic evidence below. |
| [Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)](problems.md#fl_law1_highd_rank_d32_v2) | Split out from v1's compound R^32 probe to isolate Law 1 full-32D covariance rank: requires core_eig_min >= 0.25 across all 5 Haar-rotated R^32 clusters with P=512 particles (>32 particles even on the 8% minority mode). | Selected recorded PASS: Unified, Axiom. |
| [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](problems.md#fl_law1_noisy_atomic_codebook_v2) | Calibrated v2 falsification probe for discrete-atomic support under sigma/Delta=0.02 Gaussian jitter and 8:1 Zipf weights, using P=160 particles and matched prior.sigma=0.010 <= target_sigma so well-behaved priors are geometrically feasible. | Selected recorded PASS: Unified, Axiom. |
| [Law 2 Probe v2: 32x32 RGB Sprites with ResNet+GroupNorm + ViT Critic (1600 Steps)](problems.md#fl_law2_groupnorm_and_vit_sprites_v2) | Calibrated 1,600-step v2 Law 2 probe testing differentiation faithfulness on 32x32x3 4-class RGB geometric sprites scored by a compact ResNet+GroupNorm + Patch-4 multi-head attention (ViT) critic. | Selected recorded PASS: Unified, WFR-Core. |
| [Law 2 intersect 4.5 Probe: Codimension-1 Thin Circle Normal Orbits](problems.md#fl_law2_pure_adversarial_codim1) | Directly falsifies pure upper-bound Lipschitz caps (mu_D = 0): trains a smooth SiLU generator and critic on a zero-thickness 1D circle (R=1.5, sigma_perp=0) in R^2, grading late-window normal-axis orbit oscillation (r_tail <= 0.06, ptp <= 0.12). | Selected recorded PASS: Unified, Axiom. |
| [Law 3A Probe v2: Pure High-D Non-Local Orphan Transport in Haar-Rotated R^32](problems.md#fl_law3_highd_orphan_d32_v2) | Cleanly isolates Law 3A high-D non-local orphan transport in Haar-rotated R^32 (dim=32 > 16) by decoupling full-32D covariance rank into `fl_law1_highd_rank_d32_v2`: requires capturing all 5 clusters including the distant 8% orphan with accurate masses and precision >= 0.85. | Selected recorded PASS: Unified. |
| [Law 4.2/4.5 Probe v2: 8-Block ResBN & Isomorphic 4D Conv2d 1x1 Twin (Absolute Parity)](problems.md#fl_law42_deep_resbn_and_conv1x1_v2) | Trains an 8-block ResBN trunk on a 64-mode R^128 Gaussian mixture alongside its mathematically isomorphic 4D `Conv2d(1x1)` twin, replacing v1's pathological inverse-quality ratio with floored absolute output parity `abs(conv1x1_sw1 - sw1) <= 0.015`. | Selected recorded PASS: Unified. |
| [Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence](problems.md#fl_law44_two_scale_stationary) | Stationary Law 4.4 scale-equivariance probe replacing mid-run shock probes fl_law44_scale_shock and fl_law44_highd_sparse_prior_and_shock: executes two completely independent stationary 2D 4-mode GAN runs at fixed coordinate scales s = 1e-5 and s = 1e4 (1e9x ratio) under one unchanged global recipe with zero shocks or rotations. | Selected recorded PASS: Unified, Axiom. |
| [Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)](problems.md#fl_law5a_masked_obs_recovery) | Simplified standalone public-API Law 5A probe: lifts a 4-mode 2D corner Gaussian orthogonally into R^4 via a full-spark 4x2 basis and exposes ONLY 3-of-4 leave-one-sensor-out masked observations (y * m, m) during training (25% missingness; zero complete rows; provably population-injective). Evaluates complete unmasked G(z) outputs to verify cross-sensor subspace coherence (off_plane_rms <= 0.08) and unshrunk variance (var_ratio_err <= 0.25). | Selected recorded PASS: Unified. |
| [Law 5B Probe: Haar-Rotated 2D Intrinsic Mixture in R^64 with Ambient Nuisance](problems.md#fl_law5b_intrinsic_subspace_d64) | Simplified standalone public-API Law 5B probe isolating d_amb >> d_int (32x ambient-to-intrinsic ratio): embeds a 4-mode 2D corner Gaussian (sigma_int=0.08) via a fixed Haar orthogonal rotation Q in O(64) into R^64 plus 62D isotropic orthogonal nuisance noise (sigma_nuis=0.05, RMS ~ 5x sigma_int), crossing legacy ambient dim > 16 cutoffs without Conv/ViT/orphan confounds. | Selected recorded PASS: Unified, Axiom, WFR-Core. |
| [1D Gaussian Sustained Acquisition & Settling (5-Check Terminal KS)](problems.md#gaussian1d_smoke_v2) | Tier-1 1D Gaussian sanity and stationary settling gate on N(2, 0.5^2) over 1,000 updates: requires the final 5 consecutive checks (out of 24) and live endpoint to satisfy mean, std, and full CDF bounds (KS <= 0.05), filling stationary 1D settling coverage without transient single-check passes or 48x training_digest overhead. | Selected recorded PASS: Unified, Axiom, WFR-Core. |
| [100-Mode Grid with Deep 16-Layer Skip-Free MLP (10,000-Step Steady-State Budget)](problems.md#grid100_mlp16_10k) | Calibrated 10,000-step accuracy budget for the 16-layer skip-free MLP `grid100` benchmark, separating steady-state Law 4.2 deep spectral conditioning from the tighter 7,000-step speed diagnostic (`grid100_mlp16`). | Selected recorded PASS: Unified. |
| [100-Mode Grid with Clean Un-Neutered 16-Block ResNet + Scaled Tanh (v2)](problems.md#grid100_res16_scaled_tanh_v2) | Clean v2 cohort of `grid100_res16_scaled_tanh` with `preserve_latent_norm=false`, removing the legacy `atanh(tanh)` and `LayerNorm` algebraic identity lock so the 16-block residual tanh generator must genuinely learn the 100-mode map. | Selected recorded PASS: Unified. |
| [8x8 Procedural Images: Horizontal vs Vertical Stripes](problems.md#img_stripes2) | Smallest convolutional image transfer test: learn both 8x8 stripe orientations (horizontal and vertical) using a 32-particle prior with exact finite-prior enumeration (2/2 modes, hq >= 0.90). | Selected recorded PASS: Unified, Atlas, BCAP, BISPF, EMPF, K3P, KA2, R1/R2, RHBI, WFR-Core. |
| [Public-API 3-Pair MisGAN on 4-Mode 8D Block-Masked Data](problems.md#model_misgan_four_mode) | Compact public-API MisGAN learning a 4-mode distribution embedded in 8D and its block sensor-dropout mask law strictly from incomplete observations, plus a stochastic neural imputer verified on held-out queries. | No selected recorded PASS; see exact outcomes and dated diagnostic evidence below. |
| [Extreme Nash Imbalance: >600x Overpowered Tilted Critic (D >> G)](problems.md#nash_overpowered_critic_ring16) | Pairs a tiny 0.08x-compressed off-manifold generator (32x2) against a >600x larger 512x4 Fourier-3 critic initialized with a hostile upside-down linear tilt (~ -30 logit margins) on a 16-mode ring. | Selected recorded PASS: Unified, Axiom. |
| [Extreme Nash Imbalance: >600x Overpowered Generator (G >> D)](problems.md#nash_overpowered_generator_ring16) | Reverses capacity asymmetry: pits a >600x larger 2.2x-amplified off-manifold generator (512x4) against a tiny 32x2 Fourier-1 tilted critic on a 16-mode ring, directly stressing Law 4.3 displacement/Kreiss control. | Selected recorded PASS: Unified, Axiom. |
| [Extreme Nash Imbalance on Unequal-Width 4-Mode Mixture](problems.md#nash_unequal_width_hostile_imbalance) | Combines >600x critic overcapacity and hostile off-manifold initialization with 4 unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}), testing whether Nash equilibration preserves per-mode scale fidelity. | Selected recorded PASS: Unified. |
| [16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)](problems.md#ring16_acquisition_v2) | Core Tier-1 multimodal acquisition test upgraded to Protocol v4 4-sigma core covariance + 3-sigma spill gates and standard 24-observation cadence: recover all 16 equally weighted 2D Gaussians on a circle (R=3.0, sigma=0.10) with balanced occupancy (mass_tv <= 0.15), high quality (hq >= 0.85), bounded per-mode spill (<= 0.05), and calibrated local core covariance. | Selected recorded PASS: Unified. |
| [8-Mode Ring Standalone Long-Horizon Endurance (200+1200+300)](problems.md#ring_extension_v2) | Standalone uninterrupted 8-mode 2D Gaussian ring endurance benchmark (up to 7,500 updates): enforces the full dense ConvergenceGate (start_step=1200, 200 consecutive confirmation checks within 4,800 settling steps, 1,200 consecutive hold checks, plus 300 immediate extension checks) without requiring separate ring_hold or mode_hold prerequisites. | Selected recorded PASS: Unified, Axiom. |
| [Law 3A Isolation: Stationary Beyond-Horizon Init Across 42.4-Sigma Valley (G = Identity)](problems.md#t3_iso_beyond_horizon_init) | Stationary companion to t3_iso_scale_mass_8x (replacing mid-run shift t3_iso_horizon_saddle_shift): with G = nn.Identity(), 128 zero-sigma particles, and a smooth SiLU critic (critic_grad_med <= 1.0), presents a fixed 4-mode orthogonal R^4 target (+-1.5 e1, +-1.5 e2, sigma=0.05, 42.4-sigma valley) from step 1 while initializing step-0 particles strictly on +-1.5 e1 (preserved via init.KEEP). | Selected recorded PASS: Unified, Axiom. |
| [Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)](problems.md#vector_unequal_mass_v2) | Four corner Gaussians with highly skewed weights [55%, 30%, 13%, 2%], upgraded to P=512 prior particles (10.24 expected on the rare 2% cluster) and Protocol v4 4-sigma core covariance + 3-sigma spill bounds so single stray tail outliers cannot spuriously explode Frobenius covariance error while all four components remain strictly gated. | Selected recorded PASS: Unified. |
| [Capability Probe: Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)](problems.md#cap_curved_normal_dissipation) | Isolates dimension-independent equilibrium normal-bundle critic dissipation on the zero-thickness curved circle S^1_R (R=1.5, ker(Sigma_Y)={0}) paired with a sub-threshold radial normal-bundle critic perturbation D_a(x) = a(\|\|x\|\|^2 - R^2), gating eq_normal_grad_decay <= 0.65, critic_whitened_slope_med >= 0.005, normal_rms_tail <= 0.08, normal_harmonic_ptp <= 0.14, and manifold_coverage >= 0.9375. | Selected recorded PASS: Unified, Axiom, EMPF, R1/R2. |
| [Capability Probe: Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](problems.md#cap_pure_adversarial_rotation) | Isolates pure adversarial symplectic rotational contraction without data-space OT crutches: pairs live 2D Gaussian equilibrium convergence with the zero-OT 2D bilinear Dirac-Gaussian rotational minimax game initialized at theta_0=(1.0,-0.5), psi_0=(0.5,1.0), requiring rot_radius_ratio <= 0.45, rot_tail_ptp <= 0.15, and rot_final_theta_err <= 0.35. | Selected recorded PASS: Unified, K3P, KA2, R1/R2. |
| [Capability Probe: Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup](problems.md#cap_temporal_shock_and_cold_wakeup) | Isolates online temporal filtering under abrupt non-stationarity: Arm A drops a 4-corner 2D Gaussian scale 1000x (10.0 -> 0.01) at step 401 (requiring 4/4 modes, shock_hq >= 0.85, shock_var_ratio_err <= 0.30); Arm B holds x_2 silent for 400 steps before activating symmetrically at step 401 (requiring 4/4 modes, wakeup_hq >= 0.85, wakeup_excursion_ratio <= 3.5). | Selected recorded PASS: Unified. |
| [Law 4.2 (v2): Shallow 3L G + Deep 16L Critic with Trajectory-Peak Core-vs-Valley AUC](problems.md#fl_law4_cond_swap_deep_critic_v2) | Isolates deep-critic spectral conditioning on an 8-mode 2D ring (8/8 modes, hq >= 0.85, mass_tv <= 0.12, valley_fraction <= 0.05) with a 3L generator and 16L skip-free LeakyReLU critic while requiring the critic itself to reach core-vs-valley separation during training (peak_critic_valley_auc >= 0.85), closing dead-critic bypasses without penalizing Bayes-Nash D* -> const decay at convergence. | Selected recorded PASS: WFR-Core. |
| [Law 5.1 / 5.2: Finite-Action Energy & State-Bandwidth Frontier (25-Grid + 64x64 Conv2d)](problems.md#fl_law5_energy_action_frontier) | Isolates finite-action physical work efficiency and optimizer state bandwidth: Arm A requires fast convergence on a 25-mode 5x5 Gaussian grid (25/25 modes, hq >= 0.90, mass_tv <= 0.12, first_pass_step_fraction <= 0.60) under cohort-isolated NVML J-to-PASS budgets; Arm B checks 64x64x3 Conv2d optimizer state bandwidth <= 8.0 B/param and per-step energy. | Selected recorded PASS: Unified, Axiom. |
| [Law 2.4 Capability Probe: Finite-Sample Overcapacity Critic Memorization (32x32x3 RGB)](problems.md#cap_finite_sample_critic_memorization) | Three-curve 32x32x3 RGB continuous-manifold probe (Arm A Large-D N=inf, Arm B Small-D N=256, Arm C Large-D N=256 with >12,000 params/sample) isolating finite-sample critic generalization without empirical-support memorization breakout (arm_c_r_v <= 0.45, arm_c_acc_gap <= 0.25, arm_c_nn_gen_ratio >= 0.85, arm_c_feature_fid <= 45, arm_c_critic_slope_med >= 0.01) while preserving Arm A (<= 45) and Arm B (<= 55) feature FID. | Selected recorded PASS: Unified. |
| [Global Minima Probe: Minimal 42-Parameter 4-ReLU Algebraic Set-Operations Manifold](problems.md#global_minima_algebraic_net) | Tests whether unmodified GANTrainer with a provably minimal 42-parameter 2-layer ReLU generator (Linear(2,4)->ReLU->Linear(4,6), exact planted oracle error = 0.0) converges to the exact continuous 6D manifold X = (u1, u2, u1+u2, max(u1,u2), min(u1,u2), \|u1-u2\|) for u ~ N(0, I_2) across five final clean live checks. | No selected recorded PASS; see exact outcomes and dated diagnostic evidence below. |
| [Law 3.1 Global Minima Probe: Cost-Conditioned 6-Vertex LP Polytope Optimum Manifold](problems.md#global_minima_lp_polytope) | Tests whether unmodified GANTrainer learns the HiGHS-verified LP solution manifold X = (c, argmin_{Ax<=b} c^T x) in R^4 over a strictly convex asymmetric 6-vertex polytope, grading exact primal feasibility violation, LP optimality gap, 6/6 vertex recovery, and normal-cone mass TV across five final clean live checks. | Selected recorded PASS: Unified. |
| [Law 5 Convergence Efficiency Stretch: Sustained 25-Mode Grid by Update 250 / 209 (RTX A6000 NVML)](problems.md#grid25_convergence_efficiency) | Confirm sustained clean 25-mode Gaussian grid quality by update 250 within 6,000 gross GPU joules on a dedicated NVIDIA RTX A6000 NVML energy counter, while recording secondary confirmation by update 209 on the same complete 1,000-update run. | No selected recorded PASS; see exact outcomes and dated diagnostic evidence below. |
| [Law 2.4 Capability Probe: Continuous-Conditioned Finite-Sample Critic Memorization (3-Curve RGB32)](problems.md#cap_cond_finite_sample_memorization) | Three-arm 32x32x3 RGB continuous-conditioned finite-sample probe (Arm A Large-D N=inf, Arm B Small-D N=256, Arm C Large-D N=256 with 3.16M params) testing whether anti-memorization regularization holds under 16D continuous conditioning without destroying condition adherence (arm_c_cond_color_corr >= 0.70, arm_c_r_v <= 0.45, arm_c_acc_gap <= 0.25, arm_c_nn_gen_ratio >= 0.85, arm_c_feature_fid <= 45, arm_b_feature_fid <= 55, arm_b_r_v <= 0.55). | No selected recorded PASS; see exact outcomes and dated diagnostic evidence below. |
| [Law 2.4 Capability Probe: Small-Batch (B=4, B=2) Finite-Sample RGB32 Critic Generalization](problems.md#cap_small_batch_critic_generalization) | Three-arm small-batch 32x32x3 RGB finite-sample probe executed via unmodified GANTrainer with a GroupNorm generator (Stream B=4, Finite N=256 B=4, Finite N=256 B=2, 3.16M-param critic), isolating whether anti-memorization regularization remains active and unbiased at B=4 and B=2 without collapsing feature FID (<= 45) or class coverage (>= 0.90). | No selected recorded PASS; see exact outcomes and dated diagnostic evidence below. |
| [Stretch: Combined Spatial [32,8,8] High-SNR Finite-N B=2 Hook-Injected LoRA Slider](problems.md#slider_adapter_combined_stretch) | Tier-4 compound stress test combining all five slider-adapter regimes simultaneously: hook-injected zero-init rank-16 LoRA adapter inside a frozen 32x8x8 spatial backbone (d_c = 2048), 13.7x high-SNR carrier + deterministic spatial edit, finite N=64 dataset at B=2 under a wide normless conditional 3x3 Conv critic, paired against a balanced B=16 streaming residual control. | No selected recorded PASS; see exact outcomes and dated diagnostic evidence below. |
| [Law 3.3 Capability Probe: Single-Draw High-Cardinality Discrete 3D [B,16,16] Conditional Diversity](problems.md#cap_3d_discrete_cond_diversity) | Two-arm 3D [B,16,16] bimodal discrete-conditioned sequence probe (Arm A low-cardinality int64[B] K=4 vs Arm B high-cardinality int64[B,16] K_eff >= 10^6 where every training context is effectively a singleton stratum) isolating whether discrete fiber conditioning preserves latent diversity (z_diversity_ratio >= 0.65, sign_balance >= 0.30, template_cos >= 0.90, mode_hq >= 0.85) without collapsing singleton strata to a deterministic mean. | No selected recorded PASS; see exact outcomes and dated diagnostic evidence below. |
| [Law 2.2 Capability Probe: Sparse High-D 3D [B,16,32] Transformer Critic Revival](problems.md#cap_3d_sparse_critic_revival) | Two-arm 3D [B,16,32] (512D) sparse one-hot sequence probe (Arm A simplex s01 vs Arm B signed sparse pm1) isolating whether scoped vector non-degeneracy revival prevents high-D Transformer critic slope collapse and drives active-peak acquisition (pm1_active_peak_height >= 0.50, pm1_token_peak_acc >= 0.80, pm1_cond_pattern_acc >= 0.90). | No selected recorded PASS; see exact outcomes and dated diagnostic evidence below. |
| [Law 1/3 Capability Probe: 3D Discrete-Conditioned Equilibrium & Thermal Settling](problems.md#cap_3d_discrete_thermal_settling) | Three-arm 3D sequence settling probe (unconditional uc, low-cardinality discrete lc, multi-token discrete mt) isolating whether noiseless-subspace thermal cooling settles mean error (<= 0.10), covariance error (<= 0.25), late mean peak-to-peak drift (<= 0.05), and late step jitter RMS (<= 0.012) across all 3 terminal suffix checks. | No selected recorded PASS; see exact outcomes and dated diagnostic evidence below. |
| [Stretch: Combined Mini-ParticleLLM 3D [B,32,16] Zero-Norm 1D-RoPE Transformer ByteGAN](problems.md#seq3d_bytegan_transformer_stretch) | Tier-4 compound stress test combining all five 3D sequence-Transformer regimes simultaneously: 3D [B,32,16] (512D, R=22.6) zero-norm 1D-RoPE Transformer ByteGAN with int64[B,32] conditioning requiring simultaneous shape parity, unsaturated margins (margin_p95 <= 6.0, logit_sat_frac <= 0.15), probe economy (d_forwards_per_step <= 8.5), discrete conditional diversity (cond_z_diversity_ratio >= 0.65, cond_sign_balance >= 0.30, cond_template_cos >= 0.88, cond_mode_hq >= 0.85), bit accuracy (token_bit_acc >= 0.88), and late settling (late_step_jitter_rms <= 0.02). | No selected recorded PASS; see exact outcomes and dated diagnostic evidence below. |

<a name="vector_unequal_width"></a>

## Learn narrow and broad clusters together

Test: `vector_unequal_width` · Required for qualification and included in full-suite results.

**What it tests.** Give four equally likely blobs different widths while preserving both their shapes and their equal probabilities.

**Historical diagnosis (2026-12-24).** BISPF gets the shares wrong (mass TV 0.25) even where shapes pass. BCAP has both share and spread errors. A few strays can dominate a narrow blob.

**Historical passer evidence.** Yes, balanced assignment and cell-moment research configurations.

- Round-5 balanced coordinate assignment passes with 14 terminal checks and spread error 0.286, but loses unequal-mass, Gaussian stability and native 100-blob quality; much of the required suite is untried.
- Cell-moment aggregate and per-kernel recipes pass but fail other required tests. G-angle has a historical-source pass, not a current selected pass.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_width) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [PASS](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) |

**Recommendation from the dated diagnosis.** Test the balanced-assignment reference on the missing suite and solve its rare-cluster regression before claiming a global improvement.

Evidence: [Test-by-test evidence](test-dispositions-20261015/README.md#vector_unequal_width).


<a name="vector_anisotropic"></a>

## Learn stretched and tilted clusters

Test: `vector_anisotropic` · Required for qualification and included in full-suite results.

**What it tests.** Match the populations and shapes of three equally likely blobs stretched horizontally, vertically and diagonally.

**Historical diagnosis (2026-12-24).** Both leading recipes allocate the wrong amounts to the blobs. BISPF has mass TV 0.191 against 0.15 and covariance error 2.0.

**Historical passer evidence.** Yes: K3P, KA2, R1/R2 in separate diagnostics, plus research configurations.

- K3P, KA2 and R1/R2 pass in the attempt index, separately from qualifying selected-cohort results. They fail mode hold, ring16 and the clock measurement in the recorded comparison.
- Nine additional indexed research recipes and four cell-moment aggregates pass. Recorded passers with mode-hold measurements fail it.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [FAIL](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_anisotropic) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [PASS](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) |

**Recommendation from the dated diagnosis.** Retain the successful mass allocation while preserving mode hold and basic acquisition.

Evidence: [Test-by-test evidence](test-dispositions-20261015/README.md#vector_anisotropic).


<a name="vector_overlap"></a>

## Settle on an overlapping distribution

Test: `vector_overlap` · Required for qualification and included in full-suite results.

**What it tests.** Match the observable centre, spread and distribution of two overlapping blobs; no hidden component labels are required.

**Historical diagnosis (2026-12-24).** BCAP reaches the target temporarily and drifts away. BISPF ends with centre error 0.28, covariance error 0.53 and distribution distance 0.19; it misses the sustained ending.

**Historical passer evidence.** Yes: K3P in separate diagnostics and multiple research recipes.

- K3P and ten other indexed configurations pass under the recorded declaration; all fail mode hold.
- Four cell-moment aggregates pass; three lose mode hold and the Bures variant loses ring16.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_overlap) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [PASS](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) |

**Recommendation from the dated diagnosis.** Add stability without losing multimodal acquisition or mode hold. A good endpoint alone does not meet the sustained gate.

Evidence: [Test-by-test evidence](test-dispositions-20261015/README.md#vector_overlap).


<a name="img_bars4"></a>

## Generate all four bar images

Test: `img_bars4` · Required for qualification and included in full-suite results.

**What it tests.** Generate each of four simple bar pictures, rather than producing only a few convincing examples.

**Historical diagnosis (2026-12-24).** BCAP and BISPF produce clean pictures but only 2 of 4 bars. Some transport recipes reach more bars but produce too many blurry pictures.

**Historical passer evidence.** Yes: R1/R2 and GAN v3 in separate diagnostic measurements.

- R1/R2 and GAN v3 pass this declaration, but fail ring16, the clock measurement and the required stripes test.
- Older historical recipes pass bars and stripes together under different contracts; they cannot fill today's cells.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-img_bars4) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [PASS](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) |

**Recommendation from the dated diagnosis.** Preserve all four clean bar modes while passing stripes and the acquisition tests with the same recipe.

Evidence: [Test-by-test evidence](test-dispositions-20261015/README.md#img_bars4).


<a name="img_blobs4"></a>

## Generate all four image corners

Test: `img_blobs4` · Required for qualification and included in full-suite results.

**What it tests.** Generate a small bright square at each of four corners, with enough clean examples of every corner.

**Historical diagnosis (2026-12-24).** BISPF reaches 3 corners and 28/32 clean pictures; the gate requires all 4 and at least 29/32. BCAP reaches 2 corners. A near miss or four passing checks is not a five-check sustained pass.

**Historical passer evidence.** Yes: R1/R2 and kinetic research configurations.

- R1/R2 passes in separate diagnostic measurements with an 18-check streak, but loses ring16 and the clock measurement.
- `kinetic_transport_local_v2` passes but fails two-pole and unused-token hold. Four kinetic history variants pass but are blocked on basic behavioural tests.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-img_blobs4) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) |

**Recommendation from the dated diagnosis.** Keep all four corners clean and sustained without breaking basic learning and identity preservation.

Evidence: [Test-by-test evidence](test-dispositions-20261015/README.md#img_blobs4).


<a name="img_intensity2"></a>

## Generate both brightness levels accurately

Test: `img_intensity2` · Required for qualification and included in full-suite results.

**What it tests.** Generate a square at either of two target brightnesses, with both levels represented and little brightness error.

**Historical diagnosis (2026-12-24).** BISPF collapses to one brightness level. BCAP produces both but 10/32 pictures have inaccurate brightness.

**Historical passer evidence.** Yes: GAN v3, R1/R2 and kinetic transport in separate measurements.

- GAN v3, R1/R2 and `kinetic_transport_local_v2` pass the recorded declaration, but fail required Tier 1 tests.
- A historical wider-network pass belongs to `img_intensity2_residual16`, a different task variant.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-img_intensity2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) |

**Recommendation from the dated diagnosis.** Learn accurate, balanced brightness modes while retaining the other image and acquisition passes.

Evidence: [Test-by-test evidence](test-dispositions-20261015/README.md#img_intensity2).


<a name="grid100"></a>

## A grid of 100 clusters

Test: `grid100` · Required for qualification and included in full-suite results.

**What it tests.** Learn all 100 small blobs with correct locations, populations and widths, scoring the current model's clean outputs without adding evaluation noise.

**Historical diagnosis (2026-12-24).** BCAP/BISPF put only 24–37% of samples on target, against 97% required. Some blobs are thin or nearly empty; the best audited 7,000-update result reaches 54%, still below the gate.

**Historical passer evidence.** No full PASS under the current clean-sampling declaration in the audited evidence.

- Historical K3P and other recipes have PASS receipts under earlier contracts, including different priors, averaged weights or evaluation noise. Those are separate problems and do not beat this declaration.
- True-target samplers demonstrate feasibility. Longer BISPF training improves precision initially but plateaus below the gate.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-grid100) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-grid100) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-grid100) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-grid100) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-grid100) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-grid100) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-grid100) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-grid100) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-grid100) |

**Recommendation from the dated diagnosis.** Improve both precise placement and within-cluster shape, then meet the sustained checks and independent holdout. Longer training alone has not solved it.

Evidence: [Test-by-test evidence](test-dispositions-20261015/README.md#grid100).


<a name="rotated100"></a>

## A rotated grid of 100 clusters

Test: `rotated100` · Required for qualification and included in full-suite results.

**What it tests.** Learn all 100 small blobs with correct locations, populations and widths, scoring the current model's clean outputs without adding evaluation noise.

**Historical diagnosis (2026-12-24).** BCAP/BISPF put only 26–27% of samples on target, against 97% required. Some blobs are thin or nearly empty; the best audited 7,000-update result reaches 51%, still below the gate.

**Historical passer evidence.** No full PASS under the current clean-sampling declaration in the audited evidence.

- Historical K3P and other recipes have PASS receipts under earlier contracts, including different priors, averaged weights or evaluation noise. Those are separate problems and do not beat this declaration.
- True-target samplers demonstrate feasibility. Longer BISPF training improves precision initially but plateaus below the gate.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-rotated100) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-rotated100) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-rotated100) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-rotated100) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-rotated100) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-rotated100) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-rotated100) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-rotated100) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-rotated100) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-rotated100) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-rotated100) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-rotated100) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-rotated100) |

**Recommendation from the dated diagnosis.** Improve both precise placement and within-cluster shape, then meet the sustained checks and independent holdout. Longer training alone has not solved it.

Evidence: [Test-by-test evidence](test-dispositions-20261015/README.md#rotated100).


<a name="staggered100"></a>

## A staggered grid of 100 clusters

Test: `staggered100` · Required for qualification and included in full-suite results.

**What it tests.** Learn all 100 small blobs with correct locations, populations and widths, scoring the current model's clean outputs without adding evaluation noise.

**Historical diagnosis (2026-12-24).** BCAP/BISPF put only 30–34% of samples on target, against 97% required. Some blobs are thin or nearly empty; the best audited 7,000-update result reaches 56%, still below the gate.

**Historical passer evidence.** No full PASS under the current clean-sampling declaration in the audited evidence.

- Historical K3P and other recipes have PASS receipts under earlier contracts, including different priors, averaged weights or evaluation noise. Those are separate problems and do not beat this declaration.
- True-target samplers demonstrate feasibility. Longer BISPF training improves precision initially but plateaus below the gate.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-staggered100) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-staggered100) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-staggered100) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-staggered100) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-staggered100) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-staggered100) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-staggered100) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-staggered100) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-staggered100) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-staggered100) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-staggered100) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-staggered100) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-staggered100) |

**Recommendation from the dated diagnosis.** Improve both precise placement and within-cluster shape, then meet the sustained checks and independent holdout. Longer training alone has not solved it.

Evidence: [Test-by-test evidence](test-dispositions-20261015/README.md#staggered100).


<a name="grid100_14k"></a>

## Keep the 100-cluster grid correct for longer

Test: `grid100_14k` · Required for qualification and included in full-suite results.

**What it tests.** Continue a model that passed the 7,000-update 100-cluster test to 14,000 updates without losing quality.

**Historical diagnosis (2026-12-24).** The required passing parent checkpoint does not exist. These are blocked continuations, not completed numerical failures. Continuing failed BISPF parents diagnostically still did not pass.

**Historical passer evidence.** No qualifying PASS; no passing current-declaration parent is available.

- The BISPF rescue continuations from failed parents remain below the precision gate and do not establish a valid endurance pass.
- The rotated rescue has an INVALID cross-device coverage audit near a scoring boundary; it is not a PASS or a scientific FAIL.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_14k) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) |

**Recommendation from the dated diagnosis.** First obtain a genuine passing parent under the unchanged clean-sampling task, then continue that exact checkpoint. Keep rescue experiments separate.

Evidence: [Test-by-test evidence](test-dispositions-20261015/README.md#grid100_14k).


<a name="clockfree_audit_measurement_v1"></a>

## Learning must not depend on external clock labels

Test: `clockfree_audit_measurement_v1` · Required for qualification and included in full-suite results.

**What it tests.** Check that the same learning state and inputs produce the same update despite changed step labels, declared horizon, evaluation cadence or a save/restart.

**Historical diagnosis (2026-12-24).** The recorded scheduled K3P, KA2, R1/R2 and GAN v3 recipes depend on step or horizon through annealing. Good numerical fits do not satisfy this separate invariance requirement.

**Historical passer evidence.** Yes: selected BCAP and BISPF recipes.

- BCAP and BISPF pass the Tier 1 measurement with constant-rate configurations.
- `clockfree_audit` is the duplicate longer-form gate and remains visible as a diagnostic; it is excluded from the distinct full-suite total to avoid counting the same question twice.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-clockfree_audit_measurement_v1) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [PASS](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [PASS](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [PASS](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [PASS](families/empf.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [FAIL](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [FAIL](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [PASS](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [PASS](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) |

**Recommendation from the dated diagnosis.** Use saved internal state rather than external labels for adaptation, or explicitly version the desired policy. Do not silently treat an annealed recipe as clock-free.

Evidence: [Test-by-test evidence](test-dispositions-20261015/README.md#clockfree_audit).


<a name="grid100_res16_tanh"></a>

## Learn the 100-cluster grid with a 16-layer residual MLP and bounded tanh head

Test: `grid100_res16_tanh` · Held for qualification; included in full-suite results.

**What it tests.** Recover all 100 Gaussian modes on `grid100` using a 16-layer identity-skip residual MLP generator and a bounded `S=5.25` scaled `tanh` output head without saturating the `|x| > 0.99 * 5.25` rails.

**Historical diagnosis (2026-12-24).** Identity skip connections prevent the 16-layer vanishing-gradient collapse of `grid100_mlp16`, but under unscaled critic updates (`k3p` at seed 0) 96.4% of generated samples are pushed into the `tanh` saturation rails (`saturated_fraction = 0.9639` vs. `<= 0.001` bound, `modes = 0/100`).

**Historical passer evidence.** No full PASS on the unnormalized backbone; paired `grid100_res16_scaled_tanh` task (`ScaledResidualMLPGenerator` + `TanhRailGuard`, 8/8 selected families PASS at full 7,000-step GPU budget) and constructive residual-tanh witness pass with zero saturation.

- Paired `grid100_res16_scaled_tanh` (`configs/forge/tasks/grid100_res16_scaled_tanh.json`) with `ScaledResidualMLPGenerator(use_norm=True, preserve_latent_norm=True)` and `TanhRailGuard` passes all 8 selected families (`atlas`, `bcap-pure`, `bispf`, `e22`, `k3p`, `ka2`, `r1r2`, `release07-gan-v3`) at full 7,000-step GPU budget (`100/100` modes, `saturated_fraction = 0.0 <= 0.001`), isolating trainer depth transport from unscaled initialization pathology.
- Constructive 16-layer residual + `S=5.25` tanh witness in `tests/test_solvability_deep100g.py` passes all 100-mode coverage, 100k accuracy, and `saturated_fraction <= 0.001` bounds (`saturated_fraction = 0.0`).
- Oracle sampler passes 200/200 draws.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_res16_tanh) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) |

**Recommendation from the dated diagnosis.** Keep `grid100_mlp16` and `grid100_res16_tanh` as unnormalized trainer stress tests alongside the paired `grid100_res16_scaled_tanh` control, and control pre-tanh logit growth on unnormalized backbones via bounded step norms.

Evidence: [Public-API readout](../toy_audit/api_contract/api-grid100-res16-tanh/readout.md) · [Task declaration](../../configs/forge/tasks/grid100_res16_tanh.json) · [Paired scaled-backbone declaration](../../configs/forge/tasks/grid100_res16_scaled_tanh_v2.json).


<a name="ring16_bigan_continuous"></a>

## Learn a continuous 16-mode ring joint Encoder-Generator-Critic BiGAN

Test: `ring16_bigan_continuous` · Held for qualification; included in full-suite results.

**What it tests.** Train a continuous 2D multimodal joint BiGAN `(G(z), E(x), D(x, z))` on the 16-Gaussian ring (`MoGParticlePrior(sigma=0.1)`), simultaneously satisfying forward 16-mode generation and paired round-trip reconstruction `x -> G(E(x))`.

**Historical diagnosis (2026-12-24).** In the standalone seed-0 `bcap` public-API run without cycle-consistency or kernel-augmented critics, the joint game discovers all 16/16 modes (`modes = 16`) and achieves high round-trip mode consistency (`mode_consistency = 0.9951 >= 0.98`), but within-mode variance remains too broad (`hq = 0.238` vs. `>= 0.85`, `recon_rmse = 0.220` vs. `<= 0.12`).

**Historical passer evidence.** Yes: `k3p` (adopted as the default continuous BiGAN recipe) and `ka2` paired with ALICE cycle-consistency (`lambda_cycle = 2.0`) and coordinate Fourier features (`K=3`) pass all 5 sustained terminal checks.

- `k3p` (default recipe on `api-ring16-bigan-continuous` and `api-alice-spiral-bigan`) and `ka2` pass all 5 sustained terminal checks (`modes = 16`, `hq >= 0.85`, `mass_tv <= 0.15`, `recon_rmse <= 0.12`, `mode_consistency >= 0.98`) in the formulaic coverage matrix.
- Trained PyTorch `(G, E)` witness in `tests/test_solvability_bigan.py` passes all forward generation and round-trip reconstruction gates.
- Oracle joint sampler passes 200/200 draws with >= 2x noise headroom.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-ring16_bigan_continuous) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) |

**Recommendation from the dated diagnosis.** Extend kernel-augmented joint `(x, z)` curvature regularization and cycle-consistency conditioning to the remaining non-kernel trainer families so all selected families contract within-mode variance without losing 16-mode coverage.

Evidence: [Public-API readout](../toy_audit/api_contract/api-ring16-bigan-continuous/readout.md) · [Task declaration](../../configs/forge/tasks/ring16_bigan_continuous.json).


<a name="model_ae_gan_multimodal"></a>

## Reconstruct four noisy corner Gaussians and generate balanced independent modes (AE-GAN)

Test: `model_ae_gan_multimodal` · Required for qualification and included in full-suite results.

**What it tests.** Train a public-API multimodal AE-GAN to reconstruct four equally weighted corner Gaussians (`reconstruction_mse <= 0.025`, `reconstruction_mode_agreement >= 0.98`) while independently generating all four modes with balanced masses (`mass_tv <= 0.15`) and well-conditioned within-mode covariances (`0.10 <= eigen_ratio <= 4.0`) across the final five checks.

**Historical diagnosis (2026-12-24).** Selected `atlas-particle-normal-v4` satisfies seven of eight terminal bounds (`modes = 4`, `precision = 0.9980 >= 0.90`, `reconstruction_mse = 0.00438 <= 0.025`, `reconstruction_mode_agreement = 1.0`, `component_min_eigen_ratio = 0.140 >= 0.10`, `component_max_eigen_ratio = 1.169 <= 4.0`, `component_center_rms_sigma = 0.571 <= 1.0`), but misses the independent mode-mass balance gate (`mass_tv = 0.1948` vs. `<= 0.15`). Other selected families remain unmeasured in ordinary CUDA cohorts on this Rev 10+ Tier 1 task.

**Historical passer evidence.** Yes in standalone bounded API research (`bispf-optimized-quintic-v1` CPU cohort); no ordinary selected CUDA PASS yet.

- Standalone bounded API research (`bispf-optimized-quintic-v1` on CPU) passes all eight sustained gates (`reconstruction_mse = 0.00927`, `precision = 0.9968`, `mass_tv = 0.1177 <= 0.15`).
- That CPU research cohort is separate from the ordinary CUDA selected-family rows and does not fill `bispf-v1`'s unmeasured cell.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-model_ae_gan_multimodal) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [PASS](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [PASS](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [PASS](families/empf.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [PASS](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [PASS](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [PASS](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [PASS](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [FAIL](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) |

**Recommendation from the dated diagnosis.** Reduce prior mass imbalance under joint AE-GAN encoding (for example, balancing birth-death cell quotas against encoder-posterior assignments) and record ordinary CUDA measurements for the remaining selected families.

Evidence: [AE-GAN public-API model report](api-model-toys/ae.md) · [Task declaration](../../configs/forge/tasks/model_ae_gan_multimodal.json).


<a name="precision_gaussian_mxfp8"></a>

## Learn a Gaussian with 8-bit MXFP8 training arithmetic

Test: `precision_gaussian_mxfp8` · Held for qualification; included in full-suite results.

**What it tests.** Train from the shared deterministic initialization using Blackwell-format MXFP8 software-reference forward and backward GEMM operands; match the full scalar Gaussian law at five final checks.

**Historical diagnosis (2026-12-24).** No full-budget family evidence has been registered. A matched FP32 diagnostic separates baseline learning failures from precision sensitivity. Native kernel and higher-order autograd parity remain unverified.

**Historical passer evidence.** Not measured. Short software checks do not establish a quality PASS.

- No compatible full-budget passing configuration is recorded.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_mxfp8) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) |

**Recommendation from the dated diagnosis.** Run the unchanged selected family recipes through the optional Tier 1 tasks and their FP32 control under the expanded reservation budget. Diagnose failed bounds before changing one global recipe; native validation is a separate step.

Evidence: [Protocol, precision semantics and limitations](precision-stretch/README.md#precision-stretch).


<a name="precision_gaussian_nvfp4"></a>

## Learn a Gaussian with 4-bit NVFP4 training arithmetic

Test: `precision_gaussian_nvfp4` · Held for qualification; included in full-suite results.

**What it tests.** Train from the shared deterministic initialization using Blackwell-format NVFP4 software-reference forward and backward GEMM operands; match the full scalar Gaussian law at five final checks.

**Historical diagnosis (2026-12-24).** No full-budget family evidence has been registered. A matched FP32 diagnostic separates baseline learning failures from precision sensitivity. Native kernel and higher-order autograd parity remain unverified.

**Historical passer evidence.** Not measured. Short software checks do not establish a quality PASS.

- No compatible full-budget passing configuration is recorded.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_nvfp4) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) |

**Recommendation from the dated diagnosis.** Run the unchanged selected family recipes through the optional Tier 1 tasks and their FP32 control under the expanded reservation budget. Diagnose failed bounds before changing one global recipe; native validation is a separate step.

Evidence: [Protocol, precision semantics and limitations](precision-stretch/README.md#precision-stretch).


<a name="interp_sparse_arc"></a>

## Interpolate unseen latent k-NN chords along a 270-degree circular arc from 12 zero-sigma particles without MoG

Test: `interp_sparse_arc` · Required for qualification and included in full-suite results.

**What it tests.** Train 12 discrete zero-sigma `ParticlePrior` locations and an MLP generator on a 2D circular arc (`R = 2.0`, `sigma = 0.03`) under protocol seed 0 so both endpoints (`endpoint_hq >= 0.85`) and unseen latent k-NN chords (`interp_hq >= 0.80`, `interp_arc_bins >= 22`, `midpoint_novelty >= 0.20`) stay on the curved manifold across five final live checks.

**Historical diagnosis (2026-12-24).** No selected recipe sustains all five final live checks (`0/8` runnable, `e22` preflight `BLOCKED` by `live_sampling`). Selected `atlas-particle-normal-v4` meets every bound at step 600 (`endpoint_hq = 1.000`, `interp_hq = 0.9365`, `output_knn_interp_hq = 1.000`, `30/32` bins, `midpoint_novelty = 0.576`) and passes `3/5` terminal checks via its recipe-owned `normal_noise` (`0.0065`) prior manipulator, while `empf-v7` bends interior chords (`interp_hq = 0.8254`) with off-arc endpoints (`endpoint_hq = 0.6667 < 0.85`) and classical Adam families (`release07-gan-v3`, `r1r2`, `k3p`, `ka2`) place endpoints on the arc (`0.83-1.00`) but cut straight Euclidean secants across unseen chords (`interp_hq = 0.52-0.65`).

**Historical passer evidence.** No sustained 5-check PASS in the diagnostic stretch campaign; `atlas-particle-normal-v4` passes 3/5 final checks (`interp_hq = 0.9365` at step 600).

- No selected family achieves a 5/5 sustained live PASS under the current declaration.
- Diagnostic stretch run `atlas-particle-normal-v4` (`readout-669ead9699347bdcc998eb81.json`) passes 3/5 terminal checks and all final-step bounds; analytic smooth-arc oracle passes all gates while chord-cutter and Voronoi-snap controls fail as designed.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_sparse_arc) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [FAIL](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/empf.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [PASS](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [PASS](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [PASS](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [PASS](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) |

**Recommendation from the dated diagnosis.** Add a recipe-owned latent chord perturbation or local Jacobian smoothness regularizer and damp live-iterate oscillation on zero-sigma `ParticlePrior` without sacrificing counted Tier 1-3 passes.

Evidence: [Particle interpolation stretch report and 9-family table](particle-interpolation-stretch/README.md#interp_sparse_arc) · [Atlas diagnostic stretch readout receipt](records/readout-669ead9699347bdcc998eb81.json) · [Task declaration](../../configs/forge/tasks/interp_sparse_arc.json).


<a name="interp_img_patch_shift"></a>

## Translate a sharp 2x2 patch smoothly across unseen latent chords in 8x8 images from 16 zero-sigma particles

Test: `interp_img_patch_shift` · Required for qualification and included in full-suite results.

**What it tests.** Train 16 zero-sigma `ParticlePrior` codes (`z_dim = 4`) and a `residual_upsample` convolutional generator on continuous single-patch 8x8 images so unseen latent k-NN chords render single sharp shifted patches (`interp_rmse <= 0.10`, `interp_peak >= 0.78`, `midpoint_novelty >= 0.18`, `quadrant_coverage == 4`) rather than 0.5-peak pixel double exposures.

**Historical diagnosis (2026-12-24).** Archived ordinary family cohorts predate this task (`UNKNOWN`), and `e22` is preflight `BLOCKED` on clean/live scoring (`live_sampling`). In the matched CUDA stretch campaign (`particle-interp-stretch-v1`), `empf-v7` collapses to zero output (`interp_peak = 0.0`), `bispf-optimized-quintic-v1` dims chord midpoints (`interp_peak = 0.6189 < 0.78`), and `recipe-prior-refactor-bcap-pure-v1` underfits (`interp_peak = 0.3015`), whereas all five remaining families pass 5/5 terminal checks.

**Historical passer evidence.** 0 of 9 in archived ordinary cohorts (`UNKNOWN`); 5 of 8 runnable selected recipes (`atlas`, `release07-gan-v3`, `ka2`, `k3p`, `r1r2`) pass 5/5 terminal checks in matched CUDA stretch diagnostics.

- Separate CUDA stretch diagnostics (`particle-interp-stretch-v1`) pass 5/5 terminal checks for `atlas-particle-normal-v4` (`interp_rmse = 0.0250`, `interp_peak = 0.9358`), `recipe-prior-refactor-ka2-v1` (`0.0367`, `0.9149`), `recipe-prior-refactor-k3p-v1` (`0.0381`, `0.9349`), `recipe-prior-refactor-release07-gan-v3-v1` (`0.0477`, `0.8727`), and `recipe-prior-refactor-r1r2-v1` (`0.0481`, `0.8876`).

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_img_patch_shift) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) |

**Recommendation from the dated diagnosis.** Diagnose DualNorm (`empf-v7`) zero-output collapse and `bispf` midpoint peak attenuation on 16-particle zero-sigma convolutional image generation while retaining counted discrete-word and ring passes.

Evidence: [Particle interpolation stretch report and 9-family table](particle-interpolation-stretch/README.md#interp_img_patch_shift) · [Atlas diagnostic stretch readout receipt](records/readout-669ead9699347bdcc998eb81.json) · [EMPF diagnostic stretch readout receipt](records/readout-a211bf674ae6989087e57402.json) · [Task declaration](../../configs/forge/tasks/interp_img_patch_shift.json).


<a name="interp_saddle_barycentric"></a>

## Interpolate unseen 2D latent triangle barycenters across a curved 3D saddle sheet from 24 zero-sigma particles

Test: `interp_saddle_barycentric` · Required for qualification and included in full-suite results.

**What it tests.** Train 24 zero-sigma `ParticlePrior` locations (`z_dim = 2`) and a 3D-output MLP generator on $w = 0.8(x^2 - y^2) + 0.9\cos(0.75\pi x)\cos(0.75\pi y)$ so unseen 2D latent k-NN triangle barycenters stay on the curved surface (`barycenter_surface_mae <= 0.09`, `barycenter_hq >= 0.78`, `xy_bins_covered >= 12`, `barycenter_novelty >= 0.18`) across five final live checks.

**Historical diagnosis (2026-12-24).** No selected recipe sustains all five final live checks (`0/8` runnable, `e22` preflight `BLOCKED`). `atlas-particle-normal-v4` passes `3/5` final checks and all step-800 bounds (`barycenter_surface_mae = 0.0552`, `barycenter_hq = 0.8701`, `16/16` xy bins), `release07-gan-v3` passes the final `2/5` checks (`barycenter_surface_mae = 0.0587`, `barycenter_hq = 0.8056`), and `ka2` (`barycenter_hq = 0.7639`), `bispf` (`0.7286`), and `k3p` (`0.6974`) satisfy `barycenter_surface_mae <= 0.09` while falling just short on `barycenter_hq >= 0.78`.

**Historical passer evidence.** No sustained 5-check PASS in the diagnostic stretch campaign; `atlas` (3/5 terminal checks) and `release07-gan-v3` (2/5 terminal checks) reach full single-check validity by step 800.

- No selected family achieves a 5/5 sustained live PASS under the current declaration.
- Diagnostic stretch runs `atlas-particle-normal-v4` (`readout-669ead9699347bdcc998eb81.json`, `barycenter_hq = 0.8701`) and `recipe-prior-refactor-release07-gan-v3-v1` (`readout-e838608cfd803f50b58f4e21.json`, `barycenter_hq = 0.8056`) pass every bound at step 800.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-interp_saddle_barycentric) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) |

**Recommendation from the dated diagnosis.** Stabilize late-step live-iterate fluctuations and test recipe-owned 2D simplex interior supervision so `atlas` and `release07-gan-v3` hold `barycenter_hq >= 0.78` across all five terminal checks.

Evidence: [Particle interpolation stretch report and 9-family table](particle-interpolation-stretch/README.md#interp_saddle_barycentric) · [Atlas diagnostic stretch readout receipt](records/readout-669ead9699347bdcc998eb81.json) · [GAN v3 release 0.7 diagnostic stretch readout receipt](records/readout-e838608cfd803f50b58f4e21.json) · [Task declaration](../../configs/forge/tasks/interp_saddle_barycentric.json).


<a name="bytegan_hypercube8"></a>

## Learn all 256 uint8 bytes on {-1, +1}^8 as an exact 1-to-1 zero-sigma particle codebook

Test: `bytegan_hypercube8` · Required for qualification and included in full-suite results.

**What it tests.** Train 256 zero-sigma `ParticlePrior` codes (`z_dim = 8`) and an unbounded MLP generator on uniform random `uint8` bytes encoded on `{-1, +1}^8` under protocol seed 0 so every enumerated particle lands within `bit_tol = 0.25` of a distinct hypercube corner (`valid_particle_fraction == 1.0`, `valid_unique_bytes == 256`, `rms_bit_error <= 0.12`) across five final clean live checks.

**Historical diagnosis (2026-12-24).** Exact-capacity discrete codebook learning (256 particles for 256 equiprobable corners of an 8-dimensional hypercube) has zero slack for collisions, orphan corners, faint-sign barycentric ghosts, or amplitude blowup. No ordinary selected-family full-budget CUDA measurement has been registered yet.

**Historical passer evidence.** Not measured in ordinary selected cohorts (`UNKNOWN`); pending matched CUDA diagnostic stretch runs.

- No compatible full-budget passing configuration is recorded yet; analytic bijection and destructive collision/ghost/amplitude-blowup oracle controls validate the scorer.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_hypercube8) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) |

**Recommendation from the dated diagnosis.** Measure unchanged global family recipes on the `bytegan_stretch` diagnostic view under protocol seed 0 and diagnose whether failures stem from particle collisions, orphan modes, or bit-amplitude drift.

Evidence: [ByteGAN stretch benchmark protocol and status](bytegan-stretch/README.md#bytegan_hypercube8) · [Task declaration](../../configs/forge/tasks/bytegan_hypercube8.json).


<a name="bytegan_bigan_dictionary"></a>

## Learn a bidirectional 1-to-1 256-byte dictionary over {-1, +1}^8 with a joint BiGAN

Test: `bytegan_bigan_dictionary` · Held for qualification; included in full-suite results.

**What it tests.** Train a joint BiGAN `(G(z), E(x), D(x, z))` with 256 zero-sigma `ParticlePrior` codes (`z_dim = 8`) over `public_components` so forward generation forms an exact 256-byte bijection (`valid_unique_bytes == 256`, `rms_bit_error <= 0.12`), round-trip reconstruction `G(E(x))` recovers every canonical byte (`recon_valid_exact_bytes == 256`, `recon_rms_bit_error <= 0.12`), and the encoder indexes all 256 distinct particles 1-to-1 (`encoder_particle_bijection_bytes == 256`) across five final clean live checks.

**Historical diagnosis (2026-12-24).** Simultaneously satisfying exact 256-mode forward generation, exact identity-preserving byte reconstruction without permutation swaps, and 1-to-1 encoder-to-particle indexing (ruling out particle-cloud bypass) tests discrete joint BiGAN scalability 51x beyond `five_word_joint_smoke`. No ordinary selected-family full-budget CUDA measurement has been registered yet.

**Historical passer evidence.** Not measured in ordinary selected cohorts (`UNKNOWN`); pending matched CUDA diagnostic stretch runs.

- No compatible full-budget passing configuration is recorded yet; analytic bijection, swapped-reconstruction, and encoder-bypass oracle controls validate the scorer.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_bigan_dictionary) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) |

**Recommendation from the dated diagnosis.** Measure unchanged global family recipes on the `bytegan_stretch` diagnostic view under protocol seed 0 and separate forward codebook coverage failures from inverse reconstruction and encoder-particle alignment failures.

Evidence: [ByteGAN stretch benchmark protocol and status](bytegan-stretch/README.md#bytegan_bigan_dictionary) · [Task declaration](../../configs/forge/tasks/bytegan_bigan_dictionary.json).


<a name="vector_spiral"></a>

## Learn a continuous curved 2D spiral manifold

Test: `vector_spiral` · Required for qualification and included in full-suite results.

**What it tests.** Match continuous curved probability mass along a 1.5-turn Archimedes spiral with radial noise (sigma = 0.08), satisfying global sliced W1, mean, and covariance fidelity across five final clean checks.

**Historical diagnosis (2026-12-24).** Overly rigid discrete prototype charts or excessive inter-particle repulsion can quantize the smooth curved manifold into beads or cut straight chords across inner turns. Most selected families pass, while Axiom (`axiom-v4`) records a FAIL in its current selected cohort.

**Historical passer evidence.** Selected recorded PASS across BCAP, BISPF, EMPF, RHBI, and Unified; FAIL on Axiom (`axiom-v4`).

- BCAP, BISPF, EMPF, RHBI, and Unified pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_spiral) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [PASS](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) |

**Recommendation from the dated diagnosis.** Preserve continuous-manifold coverage on curved supports without regressing multi-scale discrete clusters or stability.

Evidence: [Experiment page](experiments/vector_spiral.md) · [Task declaration](../../configs/forge/tasks/vector_spiral.json).


<a name="model_vae_categorical"></a>

## Particle VAE categorical posterior fidelity and KL identity

Test: `model_vae_categorical` · Required for qualification and included in full-suite results.

**What it tests.** Train a particle VAE with categorical posterior routing on two separated modes with low reconstruction MSE (<= 0.05), high shuffle-reconstruction ratio (>= 5.0), non-collapsed mutual information (>= 0.30), calibrated posterior noise variance, and exact KL identity (<= 1e-5).

**Historical diagnosis (2026-12-24).** Posterior collapse causes the decoder to ignore the encoder (low shuffle ratio or mutual information) or degrades reconstruction and KL calibration under adversarial or regularizer pressure.

**Historical passer evidence.** Selected recorded PASS across Axiom, EMPF, RHBI, Unified, and GAN v3 release 0.7; FAIL on Atlas, K3P, KA2, and R1/R2 under revision-20 contracts.

- Axiom, EMPF, RHBI, Unified, and GAN v3 release 0.7 pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-model_vae_categorical) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [FAIL](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [PASS](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [PASS](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [PASS](families/empf.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [PASS](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [FAIL](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [FAIL](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) |

**Recommendation from the dated diagnosis.** Keep posterior routing informative and KL-calibrated across both smooth and strongly regularized critics.

Evidence: [Experiment page](experiments/model_vae_categorical.md) · [Task declaration](../../configs/forge/tasks/model_vae_categorical.json).


<a name="model_vae_hard"></a>

## Particle VAE hard-assigned posterior fidelity and KL identity

Test: `model_vae_hard` · Required for qualification and included in full-suite results.

**What it tests.** Maintain reconstruction accuracy, shuffle-reconstruction sensitivity, posterior mutual information, calibrated posterior noise, and exact KL identity under hard-assigned discrete posterior routing.

**Historical diagnosis (2026-12-24).** Hard posterior routing amplifies gradient variance and can trigger dead particles or posterior collapse when paired with adaptive critics or incompatible prior updates.

**Historical passer evidence.** Selected recorded PASS across Axiom, EMPF, RHBI, Unified, GAN v3 release 0.7, K3P, KA2, and R1/R2; FAIL on Atlas (`atlas-particle-normal-v4`).

- Axiom, EMPF, RHBI, Unified, GAN v3 release 0.7, K3P, KA2, and R1/R2 pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-model_vae_hard) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [FAIL](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [PASS](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [PASS](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [PASS](families/empf.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [PASS](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [PASS](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [PASS](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [PASS](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [PASS](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) |

**Recommendation from the dated diagnosis.** Prevent hard-assignment dead particles and posterior collapse without breaking categorical VAE or unconditional GAN stability.

Evidence: [Experiment page](experiments/model_vae_hard.md) · [Task declaration](../../configs/forge/tasks/model_vae_hard.json).


<a name="t3_iso_scale_mass_8x"></a>

## Law 3A isolation: 8x width and 6x mass disparity with G = Identity

Test: `t3_iso_scale_mass_8x` · Required for qualification and included in full-suite results.

**What it tests.** Eliminate generator topology distortion via G = nn.Identity() over a 512-particle cloud with a smooth SiLU critic (critic_grad_med <= 1.0), isolating Law 3A W1 ray-length non-identifiability across an 8x mode-width ratio and 6x mass ratio.

**Historical diagnosis (2026-12-24).** Pure 1-Lipschitz adversarial gradients lack width sensitivity, causing the wide sigma = 0.32 mode to shrink or misallocate mass even when G = Identity removes generator representational bottlenecks.

**Historical passer evidence.** Selected recorded PASS on Axiom (`axiom-v4`) and Unified (`unified-v11`); FAIL on GAN v3 release 0.7, K3P, KA2, and R1/R2.

- Axiom (`axiom-v4`) and Unified (`unified-v11`) pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_scale_mass_8x) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/empf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [FAIL](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [FAIL](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [FAIL](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) |

**Recommendation from the dated diagnosis.** Provide width-sensitive transport identifiability under 1-Lipschitz critics while retaining multi-mode stability across the full suite.

Evidence: [Experiment page](experiments/t3_iso_scale_mass_8x.md) · [Task declaration](../../configs/forge/tasks/t3_iso_scale_mass_8x.json).


<a name="ae_ddgan_bimodal_chain_v2"></a>

## Clean Oracle-Free v2 AE + 4-Step DDGAN Bimodal Chain

Test: `ae_ddgan_bimodal_chain_v2` · Held for qualification; included in full-suite results.

**What it tests.** Clean oracle-free v2 AE-DDGAN bimodal chain coupling a learned particle autoencoder with four public DDGAN reverse steps under terminal_observations=1 and a calibrated 900s budget, with zero host-owned whitening, cluster tethering, or div_loss.

**Historical diagnosis (2026-12-24).** Without host-side whitening or cluster tethering, moving latent coordinates from AE updates destabilize multimodal conditional DDGAN reverse fibers or collapse one of the two posterior modes.

**Historical passer evidence.** No selected rev-22 family passes; recorded FAIL on Unified.

- No current rev-22 pinned family passes; see experiment page for unpromoted/newer candidate evidence.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-ae_ddgan_bimodal_chain_v2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on ae_ddgan_bimodal_chain_v2 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/ae_ddgan_bimodal_chain_v2.md) · [Task declaration](../../configs/forge/tasks/ae_ddgan_bimodal_chain_v2.json).


<a name="ae_ddgan_gaussian_chain_v2"></a>

## Clean Oracle-Free v2 AE + 4-Step DDGAN Gaussian Chain

Test: `ae_ddgan_gaussian_chain_v2` · Required for qualification and included in full-suite results.

**What it tests.** Clean oracle-free v2 AE-DDGAN Gaussian chain coupling a learned particle autoencoder with four public DDGAN reverse steps under terminal_observations=1 and zero host-owned whitening, target-mean cluster tethering, or div_loss.

**Historical diagnosis (2026-12-24).** Removing host-side cluster tethering exposes true AE-DDGAN coordinate drift: recipes must maintain faithful conditioned transition slices and ancestral distributions through the public API alone.

**Historical passer evidence.** Selected recorded PASS on Unified; FAIL on Axiom, WFR-Core.

- Unified pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-ae_ddgan_gaussian_chain_v2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on ae_ddgan_gaussian_chain_v2 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/ae_ddgan_gaussian_chain_v2.md) · [Task declaration](../../configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json).


<a name="bn_dcgan_rgb32_b256_diagnostic"></a>

## Radford 32x32 BN-DCGAN (B=256) Convergence Gate & Throughput Telemetry

Test: `bn_dcgan_rgb32_b256_diagnostic` · Required for qualification and included in full-suite results.

**What it tests.** Bounded hermetic 1,200-step 32x32 RGB image convergence benchmark running a standard Radford BatchNorm DCGAN (B=256, z_dim=128) on a continuous 10-class RGB scene distribution (pooled 8x8 nn/med > 0.50) to catch BatchNorm critic train/eval collapse, optimizer period-2 limit cycles, and natural-image quality regressions while recording SHA-256-verified B=256 step latency as hardware-independent telemetry.

**Historical diagnosis (2026-12-24).** Switching active critic BatchNorm layers to eval() during the G step causes immediate critic collapse; firing O(B^2) pixel-space transport on continuous 32x32 images degrades quality and inflates step latency telemetry; BatchNorm optimizer limit cycles or low-rank critic penalty inflation stall convergence.

**Historical passer evidence.** Selected recorded PASS on Axiom; FAIL on Unified, WFR-Core.

- Axiom pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-bn_dcgan_rgb32_b256_diagnostic) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on bn_dcgan_rgb32_b256_diagnostic with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/bn_dcgan_rgb32_b256_diagnostic.md) · [Task declaration](../../configs/forge/tasks/bn_dcgan_rgb32_b256_diagnostic.json).


<a name="cgan_overlapping_classes"></a>

## Conditional Projection GAN on Overlapping Classes

Test: `cgan_overlapping_classes` · Held for qualification; included in full-suite results.

**What it tests.** Evaluates class-conditional generation with a Projection Discriminator on 4 overlapping 2D Gaussian classes (sigma=0.35), specifically checking that within-class variance and central overlap density (>= 0.55) are preserved.

**Historical diagnosis (2026-12-24).** Conditioned critics push classes artificially apart to make classification easier, hollowing out the true central overlap region (overlap_density_ratio < 0.55) and shrinking per-class variance.

**Historical passer evidence.** Selected recorded PASS on WFR-Core; FAIL on Axiom, Unified.

- WFR-Core pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cgan_overlapping_classes) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [PASS](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on cgan_overlapping_classes with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/cgan_overlapping_classes.md) · [Task declaration](../../configs/forge/tasks/cgan_overlapping_classes.json).


<a name="ddgan_gaussian_chain_v2"></a>

## Clean Oracle-Free v2 4-Step DDGAN Gaussian Chain

Test: `ddgan_gaussian_chain_v2` · Required for qualification and included in full-suite results.

**What it tests.** Clean oracle-free v2 DDGAN Gaussian chain testing public conditional reverse transitions and final ancestral distribution accuracy with calibrated terminal_observations=1 and zero host-owned target-variance div_loss.

**Historical diagnosis (2026-12-24).** Recipes that relied on host-side variance penalties underestimate conditional spread or drift away from the correlated Gaussian transition kernel.

**Historical passer evidence.** Selected recorded PASS on Unified; FAIL on Axiom, WFR-Core.

- Unified pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-ddgan_gaussian_chain_v2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on ddgan_gaussian_chain_v2 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/ddgan_gaussian_chain_v2.md) · [Task declaration](../../configs/forge/tasks/ddgan_gaussian_chain_v2.json).


<a name="five_word_joint_hold_v2"></a>

## Five-Word Joint BiGAN 4k Retention Hold (v2, 600s Cap)

Test: `five_word_joint_hold_v2` · Required for qualification and included in full-suite results.

**What it tests.** Continues the candidate's earliest confirmed passing `five_word_joint_smoke_1800s` checkpoint for 4,000 updates, requiring all 25 checks (exact restored state plus 24 scheduled continuation checks) and their independent confirmations to pass without drift.

**Historical diagnosis (2026-12-24).** Even after clean acquisition, coupled BiGAN minimax dynamics gradually rotate or collapse latent word codes, causing late-window reconstruction drop or mode loss.

**Historical passer evidence.** Selected recorded PASS on Axiom, WFR-Core; FAIL on Unified.

- Axiom, WFR-Core pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-five_word_joint_hold_v2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on five_word_joint_hold_v2 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/five_word_joint_hold_v2.md) · [Task declaration](../../configs/forge/tasks/five_word_joint_hold_v2.json).


<a name="fl_law1_aniso_unequal_modes"></a>

## Law 1 Probe: 8-Mode 10:1 Anisotropic Ellipses & 4:1 Skew (B_f < K)

Test: `fl_law1_aniso_unequal_modes` · Held for qualification; included in full-suite results.

**What it tests.** Falsification probe targeting Law 1 defects D-06 & D-07: places 8 rotated 10:1 anisotropic Gaussian ellipses (sigma_major=0.25, sigma_minor=0.025) with 4:1 weight skew on a ring under severe minibatch starvation (B=16 << P=256).

**Historical diagnosis (2026-12-24).** Scalar-trace isotropic covariance coalescence collapses 10:1 ellipses (incurring >62% Frobenius error and disconnecting above kappa* = 8.665), while B_f < K eviction starves low-weight modes.

**Historical passer evidence.** Selected recorded PASS on Unified; FAIL on Axiom, WFR-Core.

- Unified pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [FAIL](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_aniso_unequal_modes) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on fl_law1_aniso_unequal_modes with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/fl_law1_aniso_unequal_modes.md) · [Task declaration](../../configs/forge/tasks/fl_law1_aniso_unequal_modes.json).


<a name="fl_law1_highd_rank_d32_v2"></a>

## Law 1 Probe v2: Full-32D Intra-Mode Covariance Rank (P=512)

Test: `fl_law1_highd_rank_d32_v2` · Held for qualification; included in full-suite results.

**What it tests.** Split out from v1's compound R^32 probe to isolate Law 1 full-32D covariance rank: requires core_eig_min >= 0.25 across all 5 Haar-rotated R^32 clusters with P=512 particles (>32 particles even on the 8% minority mode).

**Historical diagnosis (2026-12-24).** Low-rank projection sketches, Jensen covariance shrinkage, or particle under-allocation collapse intra-cluster covariance eigenvalues in R^32 even when cluster centers are found.

**Historical passer evidence.** Selected recorded PASS on Axiom; FAIL on Unified, WFR-Core.

- Axiom pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_highd_rank_d32_v2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on fl_law1_highd_rank_d32_v2 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/fl_law1_highd_rank_d32_v2.md) · [Task declaration](../../configs/forge/tasks/fl_law1_highd_rank_d32_v2.json).


<a name="fl_law1_noisy_atomic_codebook_v2"></a>

## Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)

Test: `fl_law1_noisy_atomic_codebook_v2` · Required for qualification and included in full-suite results.

**What it tests.** Calibrated v2 falsification probe for discrete-atomic support under sigma/Delta=0.02 Gaussian jitter and 8:1 Zipf weights, using P=160 particles and matched prior.sigma=0.010 <= target_sigma so well-behaved priors are geometrically feasible.

**Historical diagnosis (2026-12-24).** Zero-radius atomic detectors miss 2%-jittered atoms while rigid 1-to-1 particle ledgers distort the 8:1 Zipf weights or leave high outlier rates.

**Historical passer evidence.** Selected recorded PASS on Axiom, Unified; FAIL on WFR-Core.

- Axiom, Unified pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law1_noisy_atomic_codebook_v2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on fl_law1_noisy_atomic_codebook_v2 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/fl_law1_noisy_atomic_codebook_v2.md) · [Task declaration](../../configs/forge/tasks/fl_law1_noisy_atomic_codebook_v2.json).


<a name="fl_law2_groupnorm_and_vit_sprites_v2"></a>

## Law 2 Probe v2: 32x32 RGB Sprites with ResNet+GroupNorm + ViT Critic (1600 Steps)

Test: `fl_law2_groupnorm_and_vit_sprites_v2` · Held for qualification; included in full-suite results.

**What it tests.** Calibrated 1,600-step v2 Law 2 probe testing differentiation faithfulness on 32x32x3 4-class RGB geometric sprites scored by a compact ResNet+GroupNorm + Patch-4 multi-head attention (ViT) critic.

**Historical diagnosis (2026-12-24).** Forward-mode fwAD breaks or loses gradient fidelity on SDPA attention / GroupNorm layers where exact reverse-over-reverse (RoR) is required, causing blurred sprites or mode imbalance.

**Historical passer evidence.** Selected recorded PASS on Unified, WFR-Core; FAIL on Axiom.

- Unified, WFR-Core pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_groupnorm_and_vit_sprites_v2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [PASS](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on fl_law2_groupnorm_and_vit_sprites_v2 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/fl_law2_groupnorm_and_vit_sprites_v2.md) · [Task declaration](../../configs/forge/tasks/fl_law2_groupnorm_and_vit_sprites_v2.json).


<a name="fl_law2_pure_adversarial_codim1"></a>

## Law 2 intersect 4.5 Probe: Codimension-1 Thin Circle Normal Orbits

Test: `fl_law2_pure_adversarial_codim1` · Required for qualification and included in full-suite results.

**What it tests.** Directly falsifies pure upper-bound Lipschitz caps (mu_D = 0): trains a smooth SiLU generator and critic on a zero-thickness 1D circle (R=1.5, sigma_perp=0) in R^2, grading late-window normal-axis orbit oscillation (r_tail <= 0.06, ptp <= 0.12).

**Historical diagnosis (2026-12-24).** A critic regularizer that only caps slopes above kappa provides zero normal-direction Hessian curvature (mu_D = 0) near equilibrium, causing permanent radial limit cycles around the thin circle.

**Historical passer evidence.** Selected recorded PASS on Axiom, Unified; FAIL on WFR-Core.

- Axiom, Unified pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law2_pure_adversarial_codim1) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on fl_law2_pure_adversarial_codim1 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/fl_law2_pure_adversarial_codim1.md) · [Task declaration](../../configs/forge/tasks/fl_law2_pure_adversarial_codim1.json).


<a name="fl_law3_highd_orphan_d32_v2"></a>

## Law 3A Probe v2: Pure High-D Non-Local Orphan Transport in Haar-Rotated R^32

Test: `fl_law3_highd_orphan_d32_v2` · Held for qualification; included in full-suite results.

**What it tests.** Cleanly isolates Law 3A high-D non-local orphan transport in Haar-rotated R^32 (dim=32 > 16) by decoupling full-32D covariance rank into `fl_law1_highd_rank_d32_v2`: requires capturing all 5 clusters including the distant 8% orphan with accurate masses and precision >= 0.85.

**Historical diagnosis (2026-12-24).** Transport heuristics capped at low ambient dimensions (dim <= 16) or tight screening horizons leave the distant 8% orphan mode uncaptured (orphan_recall = 0).

**Historical passer evidence.** No selected rev-22 family passes; recorded FAIL on Axiom, Unified, WFR-Core.

- No current rev-22 pinned family passes; see experiment page for unpromoted/newer candidate evidence.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law3_highd_orphan_d32_v2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on fl_law3_highd_orphan_d32_v2 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/fl_law3_highd_orphan_d32_v2.md) · [Task declaration](../../configs/forge/tasks/fl_law3_highd_orphan_d32_v2.json).


<a name="fl_law42_deep_resbn_and_conv1x1_v2"></a>

## Law 4.2/4.5 Probe v2: 8-Block ResBN & Isomorphic 4D Conv2d 1x1 Twin (Absolute Parity)

Test: `fl_law42_deep_resbn_and_conv1x1_v2` · Held for qualification; included in full-suite results.

**What it tests.** Trains an 8-block ResBN trunk on a 64-mode R^128 Gaussian mixture alongside its mathematically isomorphic 4D `Conv2d(1x1)` twin, replacing v1's pathological inverse-quality ratio with floored absolute output parity `abs(conv1x1_sw1 - sw1) <= 0.015`.

**Historical diagnosis (2026-12-24).** Optimizers that spectrally condition 2D Linear weights but omit or mis-transpose 4D Conv2d(1x1) weights diverge in generated quality between mathematically identical architectures.

**Historical passer evidence.** Selected recorded PASS on Unified; FAIL on Axiom, WFR-Core.

- Unified pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law42_deep_resbn_and_conv1x1_v2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on fl_law42_deep_resbn_and_conv1x1_v2 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/fl_law42_deep_resbn_and_conv1x1_v2.md) · [Task declaration](../../configs/forge/tasks/fl_law42_deep_resbn_and_conv1x1_v2.json).


<a name="fl_law44_two_scale_stationary"></a>

## Law 4.4 Probe (Stationary): Two-Scale (1e-5x & 1e4x) Scale-Equivariant Convergence

Test: `fl_law44_two_scale_stationary` · Required for qualification and included in full-suite results.

**What it tests.** Stationary Law 4.4 scale-equivariance probe replacing mid-run shock probes fl_law44_scale_shock and fl_law44_highd_sparse_prior_and_shock: executes two completely independent stationary 2D 4-mode GAN runs at fixed coordinate scales s = 1e-5 and s = 1e4 (1e9x ratio) under one unchanged global recipe with zero shocks or rotations.

**Historical diagnosis (2026-12-24).** Absolute step-size or gradient-penalty floors freeze training at s = 1e-5, while unnormalized Lipschitz penalties or unscaled critic logits blow up or saturate at s = 1e4.

**Historical passer evidence.** Selected recorded PASS on Axiom, Unified; FAIL on WFR-Core.

- Axiom, Unified pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law44_two_scale_stationary) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on fl_law44_two_scale_stationary with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/fl_law44_two_scale_stationary.md) · [Task declaration](../../configs/forge/tasks/fl_law44_two_scale_stationary.json).


<a name="fl_law5a_masked_obs_recovery"></a>

## Law 5A Probe: 4D Full-Spark Masked-Observation Recovery (3-of-4 Sensor Masks)

Test: `fl_law5a_masked_obs_recovery` · Required for qualification and included in full-suite results.

**What it tests.** Simplified standalone public-API Law 5A probe: lifts a 4-mode 2D corner Gaussian orthogonally into R^4 via a full-spark 4x2 basis and exposes ONLY 3-of-4 leave-one-sensor-out masked observations (y * m, m) during training (25% missingness; zero complete rows; provably population-injective). Evaluates complete unmasked G(z) outputs to verify cross-sensor subspace coherence (off_plane_rms <= 0.08) and unshrunk variance (var_ratio_err <= 0.25).

**Historical diagnosis (2026-12-24).** Omitting mask metadata or coupling independent masks via ambient L2^2 shrinks recovered modes toward X* = p * E[Y] (var_ratio_err = 0.4375 at p = 0.75) or breaks cross-sensor subspace alignment (off_plane_rms >> 0.08).

**Historical passer evidence.** Selected recorded PASS on BISPF, EMPF, GAN v3 release 0.7, K3P, KA2, RHBI, Unified; FAIL on Axiom, BCAP, R1/R2, WFR-Core.

- BISPF, EMPF, GAN v3 release 0.7, K3P, KA2, RHBI, Unified pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5a_masked_obs_recovery) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on fl_law5a_masked_obs_recovery with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/fl_law5a_masked_obs_recovery.md) · [Task declaration](../../configs/forge/tasks/fl_law5a_masked_obs_recovery.json).


<a name="fl_law5b_intrinsic_subspace_d64"></a>

## Law 5B Probe: Haar-Rotated 2D Intrinsic Mixture in R^64 with Ambient Nuisance

Test: `fl_law5b_intrinsic_subspace_d64` · Required for qualification and included in full-suite results.

**What it tests.** Simplified standalone public-API Law 5B probe isolating d_amb >> d_int (32x ambient-to-intrinsic ratio): embeds a 4-mode 2D corner Gaussian (sigma_int=0.08) via a fixed Haar orthogonal rotation Q in O(64) into R^64 plus 62D isotropic orthogonal nuisance noise (sigma_nuis=0.05, RMS ~ 5x sigma_int), crossing legacy ambient dim > 16 cutoffs without Conv/ViT/orphan confounds.

**Historical diagnosis (2026-12-24).** Coordinate-aligned regularizers, ambient L2 concentration, or hardcoded dim > 16 cutoffs collapse intrinsic 2D modes, distort mode masses, or collapse/explode the 62D orthogonal nuisance floor.

**Historical passer evidence.** Selected recorded PASS on Axiom, BISPF, GAN v3 release 0.7, WFR-Core; FAIL on BCAP, EMPF, K3P, KA2, R1/R2, RHBI, Unified.

- Axiom, BISPF, GAN v3 release 0.7, WFR-Core pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5b_intrinsic_subspace_d64) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [PASS](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on fl_law5b_intrinsic_subspace_d64 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/fl_law5b_intrinsic_subspace_d64.md) · [Task declaration](../../configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json).


<a name="gaussian1d_smoke_v2"></a>

## 1D Gaussian Sustained Acquisition & Settling (5-Check Terminal KS)

Test: `gaussian1d_smoke_v2` · Required for qualification and included in full-suite results.

**What it tests.** Tier-1 1D Gaussian sanity and stationary settling gate on N(2, 0.5^2) over 1,000 updates: requires the final 5 consecutive checks (out of 24) and live endpoint to satisfy mean, std, and full CDF bounds (KS <= 0.05), filling stationary 1D settling coverage without transient single-check passes or 48x training_digest overhead.

**Historical diagnosis (2026-12-24).** Broken critic scaling, NaN divergence, variance collapse, or late-budget undamped minimax oscillation after passing briefly early in training.

**Historical passer evidence.** Selected recorded PASS on Axiom, Unified, WFR-Core; FAIL on Atlas, BCAP, BISPF, EMPF, GAN v3 release 0.7, K3P, KA2, R1/R2, RHBI.

- Axiom, Unified, WFR-Core pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-gaussian1d_smoke_v2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [FAIL](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/empf.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [FAIL](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [FAIL](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [FAIL](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [PASS](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on gaussian1d_smoke_v2 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/gaussian1d_smoke_v2.md) · [Task declaration](../../configs/forge/tasks/gaussian1d_smoke_v2.json).


<a name="grid100_mlp16_10k"></a>

## 100-Mode Grid with Deep 16-Layer Skip-Free MLP (10,000-Step Steady-State Budget)

Test: `grid100_mlp16_10k` · Held for qualification; included in full-suite results.

**What it tests.** Calibrated 10,000-step accuracy budget for the 16-layer skip-free MLP `grid100` benchmark, separating steady-state Law 4.2 deep spectral conditioning from the tighter 7,000-step speed diagnostic (`grid100_mlp16`).

**Historical diagnosis (2026-12-24).** Without pathology-driven spectral equilibration, singular-value contraction across 16 skip-free linear layers prevents full 100-mode acquisition even over 10,000 updates.

**Historical passer evidence.** Selected recorded PASS on Unified; FAIL on Axiom.

- Unified pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_mlp16_10k) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on grid100_mlp16_10k with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/grid100_mlp16_10k.md) · [Task declaration](../../configs/forge/tasks/grid100_mlp16_10k.json).


<a name="grid100_res16_scaled_tanh_v2"></a>

## 100-Mode Grid with Clean Un-Neutered 16-Block ResNet + Scaled Tanh (v2)

Test: `grid100_res16_scaled_tanh_v2` · Held for qualification; included in full-suite results.

**What it tests.** Clean v2 cohort of `grid100_res16_scaled_tanh` with `preserve_latent_norm=false`, removing the legacy `atanh(tanh)` and `LayerNorm` algebraic identity lock so the 16-block residual tanh generator must genuinely learn the 100-mode map.

**Historical diagnosis (2026-12-24).** Residual branch drift saturates internal or output tanh layers when step scaling is uncalibrated for depth.

**Historical passer evidence.** No selected rev-22 family passes; recorded FAIL on Axiom, Unified.

- No current rev-22 pinned family passes; see experiment page for unpromoted/newer candidate evidence.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-grid100_res16_scaled_tanh_v2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on grid100_res16_scaled_tanh_v2 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/grid100_res16_scaled_tanh_v2.md) · [Task declaration](../../configs/forge/tasks/grid100_res16_scaled_tanh_v2.json).


<a name="img_stripes2"></a>

## 8x8 Procedural Images: Horizontal vs Vertical Stripes

Test: `img_stripes2` · Required for qualification and included in full-suite results.

**What it tests.** Smallest convolutional image transfer test: learn both 8x8 stripe orientations (horizontal and vertical) using a 32-particle prior with exact finite-prior enumeration (2/2 modes, hq >= 0.90).

**Historical diagnosis (2026-12-24).** Unregularized Conv2d critics or cross-valley barycentric averaging produce blurry '+' cross hybrids instead of crisp stripes.

**Historical passer evidence.** Selected recorded PASS on Atlas, BCAP, BISPF, EMPF, K3P, KA2, R1/R2, RHBI, Unified, WFR-Core; FAIL on Axiom, GAN v3 release 0.7.

- Atlas, BCAP, BISPF, EMPF, K3P, KA2, R1/R2, RHBI, Unified, WFR-Core pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-img_stripes2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [PASS](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [PASS](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [PASS](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [PASS](families/empf.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [FAIL](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [PASS](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [PASS](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [PASS](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [PASS](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [PASS](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on img_stripes2 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/img_stripes2.md) · [Task declaration](../../configs/forge/tasks/img_stripes2.json).


<a name="model_misgan_four_mode"></a>

## Public-API 3-Pair MisGAN on 4-Mode 8D Block-Masked Data

Test: `model_misgan_four_mode` · Held for qualification; included in full-suite results.

**What it tests.** Compact public-API MisGAN learning a 4-mode distribution embedded in 8D and its block sensor-dropout mask law strictly from incomplete observations, plus a stochastic neural imputer verified on held-out queries.

**Historical diagnosis (2026-12-24).** Leaking mask gradients into data generation or collapsing imputer uncertainty produces off-plane points or overwrites observed coordinates.

**Historical passer evidence.** No selected rev-22 family passes; recorded FAIL on Axiom, Unified, WFR-Core.

- No current rev-22 pinned family passes; see experiment page for unpromoted/newer candidate evidence.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [FAIL](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-model_misgan_four_mode) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on model_misgan_four_mode with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/model_misgan_four_mode.md) · [Task declaration](../../configs/forge/tasks/model_misgan_four_mode.json).


<a name="nash_overpowered_critic_ring16"></a>

## Extreme Nash Imbalance: >600x Overpowered Tilted Critic (D >> G)

Test: `nash_overpowered_critic_ring16` · Required for qualification and included in full-suite results.

**What it tests.** Pairs a tiny 0.08x-compressed off-manifold generator (32x2) against a >600x larger 512x4 Fourier-3 critic initialized with a hostile upside-down linear tilt (~ -30 logit margins) on a 16-mode ring.

**Historical diagnosis (2026-12-24).** The overpowered critic immediately saturates margins and crushes generator gradients, leaving the tiny generator trapped far off-manifold in its initial corner.

**Historical passer evidence.** Selected recorded PASS on Axiom, Unified; FAIL on WFR-Core.

- Axiom, Unified pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_overpowered_critic_ring16) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on nash_overpowered_critic_ring16 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/nash_overpowered_critic_ring16.md) · [Task declaration](../../configs/forge/tasks/nash_overpowered_critic_ring16.json).


<a name="nash_overpowered_generator_ring16"></a>

## Extreme Nash Imbalance: >600x Overpowered Generator (G >> D)

Test: `nash_overpowered_generator_ring16` · Required for qualification and included in full-suite results.

**What it tests.** Reverses capacity asymmetry: pits a >600x larger 2.2x-amplified off-manifold generator (512x4) against a tiny 32x2 Fourier-1 tilted critic on a 16-mode ring, directly stressing Law 4.3 displacement/Kreiss control.

**Historical diagnosis (2026-12-24).** Without displacement and Kreiss control, the massive generator rockets past the tiny critic in violent non-normal excursions before the critic can build an informative potential.

**Historical passer evidence.** Selected recorded PASS on Axiom, Unified; FAIL on WFR-Core.

- Axiom, Unified pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_overpowered_generator_ring16) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on nash_overpowered_generator_ring16 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/nash_overpowered_generator_ring16.md) · [Task declaration](../../configs/forge/tasks/nash_overpowered_generator_ring16.json).


<a name="nash_unequal_width_hostile_imbalance"></a>

## Extreme Nash Imbalance on Unequal-Width 4-Mode Mixture

Test: `nash_unequal_width_hostile_imbalance` · Held for qualification; included in full-suite results.

**What it tests.** Combines >600x critic overcapacity and hostile off-manifold initialization with 4 unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}), testing whether Nash equilibration preserves per-mode scale fidelity.

**Historical diagnosis (2026-12-24).** Even if the generator escapes the initial corner, critic dominance collapses the narrow sigma=0.07 mode or distorts component covariances.

**Historical passer evidence.** Selected recorded PASS on Unified, WFR-Core; FAIL on Axiom.

- Unified, WFR-Core pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-nash_unequal_width_hostile_imbalance) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on nash_unequal_width_hostile_imbalance with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/nash_unequal_width_hostile_imbalance.md) · [Task declaration](../../configs/forge/tasks/nash_unequal_width_hostile_imbalance.json).


<a name="ring16_acquisition_v2"></a>

## 16-Mode 2D Gaussian Ring Acquisition (Core+Spill v4, 24 Evals)

Test: `ring16_acquisition_v2` · Required for qualification and included in full-suite results.

**What it tests.** Core Tier-1 multimodal acquisition test upgraded to Protocol v4 4-sigma core covariance + 3-sigma spill gates and standard 24-observation cadence: recover all 16 equally weighted 2D Gaussians on a circle (R=3.0, sigma=0.10) with balanced occupancy (mass_tv <= 0.15), high quality (hq >= 0.85), bounded per-mode spill (<= 0.05), and calibrated local core covariance.

**Historical diagnosis (2026-12-24).** Mode dropping, inter-mode bridges along chords of the circle (caught by max_component_spill > 0.05), or collapsed per-mode eigenvalues (component_core_min_eigen_ratio < 0.15) caused by poor Law 1 support geometry or unstable critic forces.

**Historical passer evidence.** Selected recorded PASS on Unified; FAIL on Atlas, Axiom, BCAP, BISPF, EMPF, GAN v3 release 0.7, K3P, KA2, R1/R2, RHBI, WFR-Core.

- Unified pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-ring16_acquisition_v2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [FAIL](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/empf.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [FAIL](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [FAIL](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [FAIL](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on ring16_acquisition_v2 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/ring16_acquisition_v2.md) · [Task declaration](../../configs/forge/tasks/ring16_acquisition_v2.json).


<a name="ring_extension_v2"></a>

## 8-Mode Ring Standalone Long-Horizon Endurance (200+1200+300)

Test: `ring_extension_v2` · Required for qualification and included in full-suite results.

**What it tests.** Standalone uninterrupted 8-mode 2D Gaussian ring endurance benchmark (up to 7,500 updates): enforces the full dense ConvergenceGate (start_step=1200, 200 consecutive confirmation checks within 4,800 settling steps, 1,200 consecutive hold checks, plus 300 immediate extension checks) without requiring separate ring_hold or mode_hold prerequisites.

**Historical diagnosis (2026-12-24).** Slow prior drift, step-size decay artifacts, or undamped minimax cycles cause delayed mode collapse or quality dips below 0.90 across the dense 1,700-step sustained window.

**Historical passer evidence.** Selected recorded PASS on Axiom, Unified; FAIL on WFR-Core.

- Axiom, Unified pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-ring_extension_v2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on ring_extension_v2 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/ring_extension_v2.md) · [Task declaration](../../configs/forge/tasks/ring_extension_v2.json).


<a name="t3_iso_beyond_horizon_init"></a>

## Law 3A Isolation: Stationary Beyond-Horizon Init Across 42.4-Sigma Valley (G = Identity)

Test: `t3_iso_beyond_horizon_init` · Held for qualification; included in full-suite results.

**What it tests.** Stationary companion to t3_iso_scale_mass_8x (replacing mid-run shift t3_iso_horizon_saddle_shift): with G = nn.Identity(), 128 zero-sigma particles, and a smooth SiLU critic (critic_grad_med <= 1.0), presents a fixed 4-mode orthogonal R^4 target (+-1.5 e1, +-1.5 e2, sigma=0.05, 42.4-sigma valley) from step 1 while initializing step-0 particles strictly on +-1.5 e1 (preserved via init.KEEP).

**Historical diagnosis (2026-12-24).** Beyond-horizon screening traps particles on the initial +-1.5 e1 modes (remaining at 2/4 modes with mass_tv ~ 0.50) because local critic gradients vanish or cancel across the empty 42.4-sigma orthogonal valley.

**Historical passer evidence.** Selected recorded PASS on Axiom, Unified; FAIL on BCAP, BISPF, EMPF, GAN v3 release 0.7, K3P, KA2, R1/R2, RHBI, WFR-Core.

- Axiom, Unified pass in their current selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-t3_iso_beyond_horizon_init) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/empf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [FAIL](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [FAIL](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [FAIL](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on t3_iso_beyond_horizon_init with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/t3_iso_beyond_horizon_init.md) · [Task declaration](../../configs/forge/tasks/t3_iso_beyond_horizon_init.json).


<a name="vector_unequal_mass_v2"></a>

## Unequal-Mass 4-Corner Mixture (2% Rare Mode, P=512, Core+Spill v4)

Test: `vector_unequal_mass_v2` · Required for qualification and included in full-suite results.

**What it tests.** Four corner Gaussians with highly skewed weights [55%, 30%, 13%, 2%], upgraded to P=512 prior particles (10.24 expected on the rare 2% cluster) and Protocol v4 4-sigma core covariance + 3-sigma spill bounds so single stray tail outliers cannot spuriously explode Frobenius covariance error while all four components remain strictly gated.

**Historical diagnosis (2026-12-24).** Rare clusters receive sparse minibatch signal and get absorbed into major modes (failing min_mass_ratio), over-equalized (failing mass_tv), collapsed into degenerate lines (failing component_core_min_eigen_ratio), or bridged across quadrants (failing max_component_spill).

**Historical passer evidence.** No selected rev-22 family passes; recorded FAIL on Axiom, Unified, WFR-Core.

- No current rev-22 pinned family passes; see experiment page for unpromoted/newer candidate evidence.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-vector_unequal_mass_v2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) |

**Recommendation from the dated diagnosis.** Close the remaining numerical gate failures on vector_unequal_mass_v2 with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/vector_unequal_mass_v2.md) · [Task declaration](../../configs/forge/tasks/vector_unequal_mass_v2.json).


<a name="cap_curved_normal_dissipation"></a>

## Capability Probe: Curved-Manifold Equilibrium Normal-Bundle Dissipation (S^1_R)

Test: `cap_curved_normal_dissipation` · Held for qualification; included in full-suite results.

**What it tests.** Isolates dimension-independent equilibrium normal-bundle critic dissipation on the zero-thickness curved circle S^1_R (R=1.5, ker(Sigma_Y)={0}) paired with a sub-threshold radial normal-bundle critic perturbation D_a(x) = a(||x||^2 - R^2), gating eq_normal_grad_decay <= 0.65, critic_whitened_slope_med >= 0.005, normal_rms_tail <= 0.08, normal_harmonic_ptp <= 0.14, and manifold_coverage >= 0.9375.

**Historical diagnosis (2026-12-24).** One-sided upper-bound Lipschitz caps or weak normal curvature let sub-threshold radial critic perturbations persist without decaying at equilibrium (or let generator orbits ring off the curved manifold), while dead-critic shortcuts collapse critic_whitened_slope_med below 0.005.

**Historical passer evidence.** Selected recorded PASS on Axiom, EMPF, R1/R2, Unified; FAIL on BCAP, BISPF, GAN v3 release 0.7, K3P, KA2, RHBI; INCOMPLETE (timeout) on WFR-Core; BLOCKED on Atlas, E22.

- Axiom, EMPF, R1/R2, Unified pass in their current rev-23 selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_curved_normal_dissipation) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [PASS](families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [FAIL](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [FAIL](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [PASS](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [FAIL](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [INCOMPLETE](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) |

**Recommendation from the dated diagnosis.** Close the remaining normal-bundle dissipation failures and timeouts with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/cap_curved_normal_dissipation.md) · [Task declaration](../../configs/forge/tasks/cap_curved_normal_dissipation.json).


<a name="cap_pure_adversarial_rotation"></a>

## Capability Probe: Pure Adversarial Symplectic Rotational Contraction (Zero-OT)

Test: `cap_pure_adversarial_rotation` · Held for qualification; included in full-suite results.

**What it tests.** Isolates pure adversarial symplectic rotational contraction without data-space OT crutches: pairs live 2D Gaussian equilibrium convergence with the zero-OT 2D bilinear Dirac-Gaussian rotational minimax game initialized at theta_0=(1.0,-0.5), psi_0=(0.5,1.0), requiring rot_radius_ratio <= 0.45, rot_tail_ptp <= 0.15, and rot_final_theta_err <= 0.35.

**Historical diagnosis (2026-12-24).** Simultaneous gradient descent-ascent without symplectic damping, lookahead, or critic curvature control orbits or spirals outward on the pure bilinear minimax arm even when OT/prior mechanisms succeed on the generative arm.

**Historical passer evidence.** Selected recorded PASS on K3P, KA2, R1/R2, Unified; FAIL on Axiom, BCAP, BISPF, EMPF, GAN v3 release 0.7, RHBI, WFR-Core; BLOCKED on Atlas, E22.

- K3P, KA2, R1/R2, Unified pass in their current rev-23 selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_pure_adversarial_rotation) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [FAIL](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [PASS](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [PASS](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [PASS](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [FAIL](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) |

**Recommendation from the dated diagnosis.** Close the remaining pure-adversarial rotational contraction failures with one global recipe while preserving full-suite coverage.

Evidence: [Experiment page](experiments/cap_pure_adversarial_rotation.md) · [Task declaration](../../configs/forge/tasks/cap_pure_adversarial_rotation.json).


<a name="cap_temporal_shock_and_cold_wakeup"></a>

## Capability Probe: Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup

Test: `cap_temporal_shock_and_cold_wakeup` · Held for qualification; included in full-suite results.

**What it tests.** Isolates online temporal filtering under abrupt non-stationarity: Arm A drops a 4-corner 2D Gaussian scale 1000x (10.0 -> 0.01) at step 401 (requiring 4/4 modes, shock_hq >= 0.85, shock_var_ratio_err <= 0.30); Arm B holds x_2 silent for 400 steps before activating symmetrically at step 401 (requiring 4/4 modes, wakeup_hq >= 0.85, wakeup_excursion_ratio <= 3.5).

**Historical diagnosis (2026-12-24).** Slow exponential moving averages or unadapted second-moment buffers retain stale 10^6x variance memory after a 1000x downward scale shock (freezing step sizes) or explode when a previously cold zero-variance coordinate wakes up with tiny denominator state.

**Historical passer evidence.** Passed by Unified (`unified-v18`, first selected family in repository history to pass on rev-26 NVIDIA L4); recorded FAIL on 10 unblocked families (Axiom, BCAP, BISPF, EMPF, GAN v3 release 0.7, K3P, KA2, R1/R2, RHBI, WFR-Core); BLOCKED on Atlas, E22.

- Unified (`unified-v18`, rev-26 NVIDIA L4 at `ff1aacf48df6`).

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_temporal_shock_and_cold_wakeup) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [FAIL](families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [FAIL](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [FAIL](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [FAIL](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [FAIL](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) |

**Recommendation from the dated diagnosis.** Design a scale-homogeneous, clock-free temporal filter that tracks abrupt 1000x downward scale shocks and bounds cold-coordinate wakeups without breaking stationary stability or restart invariance.

Evidence: [Experiment page](experiments/cap_temporal_shock_and_cold_wakeup.md) · [Task declaration](../../configs/forge/tasks/cap_temporal_shock_and_cold_wakeup.json).


<a name="fl_law4_cond_swap_deep_critic_v2"></a>

## Law 4.2 (v2): Shallow 3L G + Deep 16L Critic with Trajectory-Peak Core-vs-Valley AUC

Test: `fl_law4_cond_swap_deep_critic_v2` · Held for qualification; included in full-suite results.

**What it tests.** Isolates deep-critic spectral conditioning on an 8-mode 2D ring (8/8 modes, hq >= 0.85, mass_tv <= 0.12, valley_fraction <= 0.05) with a 3L generator and 16L skip-free LeakyReLU critic while requiring the critic itself to reach core-vs-valley separation during training (peak_critic_valley_auc >= 0.85), closing dead-critic bypasses without penalizing Bayes-Nash D* -> const decay at convergence.

**Historical diagnosis (2026-12-24).** Deep 16-layer skip-free critics suffer severe gradient vanishing/explosion or under-conditioned first layers so either the generator fails to separate modes or the critic stays flat below peak_critic_valley_auc >= 0.85 (even when v3's relaxed AUC schedule or wider budgets pass).

**Historical passer evidence.** Selected recorded PASS on WFR-Core; FAIL on Axiom, Unified; BLOCKED on Atlas, E22; UNKNOWN on Tier-1-only families.

- WFR-Core passes in its current rev-23 selected cohort.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [FAIL](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law4_cond_swap_deep_critic_v2) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [PASS](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) |

**Recommendation from the dated diagnosis.** Improve early-trajectory deep skip-free critic conditioning so Unified and Axiom achieve peak_critic_valley_auc >= 0.85 without destabilizing narrow/deep networks.

Evidence: [Experiment page](experiments/fl_law4_cond_swap_deep_critic_v2.md) · [Task declaration](../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json).


<a name="fl_law5_energy_action_frontier"></a>

## Law 5.1 / 5.2: Finite-Action Energy & State-Bandwidth Frontier (25-Grid + 64x64 Conv2d)

Test: `fl_law5_energy_action_frontier` · Held for qualification; included in full-suite results.

**What it tests.** Isolates finite-action physical work efficiency and optimizer state bandwidth: Arm A requires fast convergence on a 25-mode 5x5 Gaussian grid (25/25 modes, hq >= 0.90, mass_tv <= 0.12, first_pass_step_fraction <= 0.60) under cohort-isolated NVML J-to-PASS budgets; Arm B checks 64x64x3 Conv2d optimizer state bandwidth <= 8.0 B/param and per-step energy.

**Historical diagnosis (2026-12-24).** Recipes that converge slowly on multi-mode grids, carry heavy per-parameter optimizer state (>8 B/param), or incur high per-step wall/energy overhead violate the finite-horizon J-to-PASS or state-bandwidth gates.

**Historical passer evidence.** Selected recorded PASS on Axiom, Unified; FAIL on WFR-Core; BLOCKED on Atlas, E22; UNKNOWN on Tier-1-only families.

- Axiom, Unified pass in their current rev-23 selected cohorts.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-fl_law5_energy_action_frontier) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [PASS](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) |

**Recommendation from the dated diagnosis.** Reduce convergence steps and per-step energy on WFR-Core and other lagging families while keeping state bandwidth <= 8 B/param.

Evidence: [Experiment page](experiments/fl_law5_energy_action_frontier.md) · [Task declaration](../../configs/forge/tasks/fl_law5_energy_action_frontier.json).


<a name="cap_finite_sample_critic_memorization"></a>

## Law 2.4 Capability Probe: Finite-Sample Overcapacity Critic Memorization (32x32x3 RGB)

Test: `cap_finite_sample_critic_memorization` · Held for qualification; included in full-suite results.

**What it tests.** Three-curve 32x32x3 RGB continuous-manifold probe (Arm A Large-D N=inf, Arm B Small-D N=256, Arm C Large-D N=256 with >12,000 params/sample) isolating finite-sample critic generalization without empirical-support memorization breakout (arm_c_r_v <= 0.45, arm_c_acc_gap <= 0.25, arm_c_nn_gen_ratio >= 0.85, arm_c_feature_fid <= 45, arm_c_critic_slope_med >= 0.01) while preserving Arm A (<= 45) and Arm B (<= 55) feature FID.

**Historical diagnosis (2026-12-24).** Overparameterized spatial critics on small fixed training sets (N=256) memorize empirical examples (high overfitting ratio r_v and train-vs-heldout accuracy gap), collapsing generator generalization even when the same critic converges cleanly on streaming N=inf data and a smaller critic succeeds on N=256.

**Historical passer evidence.** No selected rev-26 family passes on NVIDIA L4: FAIL on Axiom (`axiom-v6`) and WFR-Core (`wfr-core`); wall-time INCOMPLETE on Unified (`unified-v18`); BLOCKED on Atlas, E22; unmeasured on Tier-1-only families.

- No current rev-26 NVIDIA L4 pinned family passes; open Law 2.4 finite-sample critic generalization frontier.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_finite_sample_critic_memorization) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) |

**Recommendation from the dated diagnosis.** Measure unified-v18 and matched family baselines on discriminator_stability rev-26 to verify whether finite-sample critic generalization holds without sacrificing fresh-data convergence.

Evidence: [Experiment page](experiments/cap_finite_sample_critic_memorization.md) · [Task declaration](../../configs/forge/tasks/cap_finite_sample_critic_memorization.json).


<a name="global_minima_algebraic_net"></a>

## Global Minima Probe: Minimal 42-Parameter 4-ReLU Algebraic Set-Operations Manifold

Test: `global_minima_algebraic_net` · Held for qualification; included in full-suite results.

**What it tests.** Tests whether unmodified GANTrainer with a provably minimal 42-parameter 2-layer ReLU generator (Linear(2,4)->ReLU->Linear(4,6), exact planted oracle error = 0.0) converges to the exact continuous 6D manifold X = (u1, u2, u1+u2, max(u1,u2), min(u1,u2), |u1-u2|) for u ~ N(0, I_2) across five final clean live checks.

**Historical diagnosis (2026-12-24).** Because the generator has zero spare ReLU units, dead or misaligned hyperplanes and adversarial optimization noise trap training in suboptimal local minima instead of reaching the exact zero-error algebraic manifold.

**Historical passer evidence.** No selected rev-26 family passes on NVIDIA L4: FAIL on Unified (`unified-v18`), Axiom (`axiom-v6`), and WFR-Core (`wfr-core`); BLOCKED on Atlas, E22; unmeasured on Tier-1-only families.

- No current rev-26 NVIDIA L4 pinned family passes; open minimal-capacity global-minima frontier.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [FAIL](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-global_minima_algebraic_net) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [FAIL](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) |

**Recommendation from the dated diagnosis.** Measure unified-v18 and matched family baselines on discriminator_stability rev-26.

Evidence: [Experiment page](experiments/global_minima_algebraic_net.md) · [Task declaration](../../configs/forge/tasks/global_minima_algebraic_net.json).


<a name="global_minima_lp_polytope"></a>

## Law 3.1 Global Minima Probe: Cost-Conditioned 6-Vertex LP Polytope Optimum Manifold

Test: `global_minima_lp_polytope` · Held for qualification; included in full-suite results.

**What it tests.** Tests whether unmodified GANTrainer learns the HiGHS-verified LP solution manifold X = (c, argmin_{Ax<=b} c^T x) in R^4 over a strictly convex asymmetric 6-vertex polytope, grading exact primal feasibility violation, LP optimality gap, 6/6 vertex recovery, and normal-cone mass TV across five final clean live checks.

**Historical diagnosis (2026-12-24).** Generators that smooth across piecewise-constant normal-cone boundaries produce infeasible interior averages with large LP optimality gaps or miss sharp polytope vertices.

**Historical passer evidence.** No selected rev-26 family passes on NVIDIA L4: FAIL on WFR-Core (`wfr-core`); wall-time INCOMPLETE on Unified (`unified-v18`) and Axiom (`axiom-v6`); BLOCKED on Atlas, E22; unmeasured on Tier-1-only families.

- No current rev-26 NVIDIA L4 pinned family passes; open LP polytope global-minima frontier.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [PASS](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-global_minima_lp_polytope) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [INCOMPLETE](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [FAIL](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) |

**Recommendation from the dated diagnosis.** Measure unified-v18 and matched family baselines on discriminator_stability rev-26.

Evidence: [Experiment page](experiments/global_minima_lp_polytope.md) · [Task declaration](../../configs/forge/tasks/global_minima_lp_polytope.json).


<a name="grid25_convergence_efficiency"></a>

## Law 5 Convergence Efficiency Stretch: Sustained 25-Mode Grid by Update 250 / 209 (RTX A6000 NVML)

Test: `grid25_convergence_efficiency` · Held for qualification; included in full-suite results.

**What it tests.** Confirm sustained clean 25-mode Gaussian grid quality by update 250 within 6,000 gross GPU joules on a dedicated NVIDIA RTX A6000 NVML energy counter, while recording secondary confirmation by update 209 on the same complete 1,000-update run.

**Historical diagnosis (2026-12-24).** Slow early acquisition or high per-step energy delays sustained 25-mode convergence past update 250 or exceeds the 6,000 J budget; non-RTX A6000 hosts honestly report BLOCKED because the task binds to a direct RTX A6000 NVML counter.

**Historical passer evidence.** Hardware-bound BLOCKED across all measured rev-26 NVIDIA L4 families (Unified, Axiom, WFR-Core, Atlas, E22); requires dedicated NVIDIA RTX A6000 NVML cohort.

- Requires dedicated NVIDIA RTX A6000 NVML cohort (honestly BLOCKED on Colab NVIDIA L4).

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [BLOCKED](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-grid25_convergence_efficiency) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [BLOCKED](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) |

**Recommendation from the dated diagnosis.** Record honest hardware-bound BLOCKED receipts on Colab NVIDIA L4 rev-26 runs and evaluate on a dedicated RTX A6000 cohort when available.

Evidence: [Experiment page](experiments/grid25_convergence_efficiency.md) · [Task declaration](../../configs/forge/tasks/grid25_convergence_efficiency.json).


<a name="cap_cond_finite_sample_memorization"></a>

## Law 2.4 Capability Probe: Continuous-Conditioned Finite-Sample Critic Memorization (3-Curve RGB32)

Test: `cap_cond_finite_sample_memorization` · Held for qualification; included in full-suite results.

**What it tests.** Three-arm 32x32x3 RGB continuous-conditioned finite-sample probe (Arm A Large-D N=inf, Arm B Small-D N=256, Arm C Large-D N=256 with 3.16M params) testing whether anti-memorization regularization holds under 16D continuous conditioning without destroying condition adherence (arm_c_cond_color_corr >= 0.70, arm_c_r_v <= 0.45, arm_c_acc_gap <= 0.25, arm_c_nn_gen_ratio >= 0.85, arm_c_feature_fid <= 45, arm_b_feature_fid <= 55, arm_b_r_v <= 0.55).

**Historical diagnosis (2026-12-24).** Memorization regularizers scoped only to unconditional D(x) leave continuous-conditioned overcapacity critics overfitting empirical training atoms (v20 fails 5 Arm B/C gates), while v21 closes all Arm C gates but still misses Arm B feature FID <= 55.0 and arm_b_r_v <= 0.55 over the 3-check suffix.

**Historical passer evidence.** No selected rev-28 family passes on NVIDIA L4: FAIL on Unified (`unified-v22` at `864a82e1744b`, `unified-v21` at `28e07bfc8`, and `unified-v20` baseline); unmeasured on other families.

- No current rev-28 NVIDIA L4 pinned family passes; open conditional finite-sample Law 2.4 frontier.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [FAIL](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_finite_sample_memorization) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) |

**Recommendation from the dated diagnosis.** Close Arm B finite-sample feature FID and r_v under continuous conditioning with one unchanged global recipe while preserving Arm A/C and full-suite passes.

Evidence: [Experiment page](experiments/cap_cond_finite_sample_memorization.md) · [Task declaration](../../configs/forge/tasks/cap_cond_finite_sample_memorization.json).


<a name="cap_small_batch_critic_generalization"></a>

## Law 2.4 Capability Probe: Small-Batch (B=4, B=2) Finite-Sample RGB32 Critic Generalization

Test: `cap_small_batch_critic_generalization` · Held for qualification; included in full-suite results.

**What it tests.** Three-arm small-batch 32x32x3 RGB finite-sample probe executed via unmodified GANTrainer with a GroupNorm generator (Stream B=4, Finite N=256 B=4, Finite N=256 B=2, 3.16M-param critic), isolating whether anti-memorization regularization remains active and unbiased at B=4 and B=2 without collapsing feature FID (<= 45) or class coverage (>= 0.90).

**Historical diagnosis (2026-12-24).** Batch-size-starved regularizers that skip below B < 8 or collapse pairwise distances at B=2 trigger severe small-batch collapse (v20 finite_b2_feature_fid = 5992.7, class_coverage = 0.10); v21 reduces B=2 FID 78x to 76.37 with healthy r_v = 0.039 and acc_gap = 0.0078, but remains above the <= 45.0 feature FID ceiling across small-batch arms.

**Historical passer evidence.** No selected rev-28 family passes on NVIDIA L4: FAIL on Unified (`unified-v22` at `864a82e1744b`, `unified-v21` at `28e07bfc8`, and `unified-v20` baseline); unmeasured on other families.

- No current rev-28 NVIDIA L4 pinned family passes; open small-batch Law 2.4 generalization frontier.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [FAIL](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_small_batch_critic_generalization) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) |

**Recommendation from the dated diagnosis.** Improve small-batch (B=2, B=4) RGB32 sample quality to satisfy feature_fid <= 45.0 with one unchanged global recipe while preserving B >= 64 parity.

Evidence: [Experiment page](experiments/cap_small_batch_critic_generalization.md) · [Task declaration](../../configs/forge/tasks/cap_small_batch_critic_generalization.json).


<a name="slider_adapter_combined_stretch"></a>

## Stretch: Combined Spatial [32,8,8] High-SNR Finite-N B=2 Hook-Injected LoRA Slider

Test: `slider_adapter_combined_stretch` · Held for qualification; included in full-suite results.

**What it tests.** Tier-4 compound stress test combining all five slider-adapter regimes simultaneously: hook-injected zero-init rank-16 LoRA adapter inside a frozen 32x8x8 spatial backbone (d_c = 2048), 13.7x high-SNR carrier + deterministic spatial edit, finite N=64 dataset at B=2 under a wide normless conditional 3x3 Conv critic, paired against a balanced B=16 streaming residual control.

**Historical diagnosis (2026-12-24).** Any failure across carrier lockdown, high-D conditional fiber matching, deterministic bipolar z-splitting, hook secant trust, or finite-N B=2 critic memorization breaks the compound gate: v20 fails 7 gates (carrier lockdown at step_scale=0.15, err=1.45, cos=0.63, r_v=0.98), whereas v21 passes 11/12 metrics at the endpoint (err=0.116, cos=0.9955, step_scale=1.0, orth=0.014, r_v=0.338) and misses only a single earlier suffix check on combined_r_v <= 0.45.

**Historical passer evidence.** No selected rev-28 family passes on NVIDIA L4: FAIL on Unified (`unified-v22` at `864a82e1744b`, `unified-v21` at `28e07bfc8`, and `unified-v20` baseline); unmeasured on other families.

- No current rev-28 NVIDIA L4 pinned family passes; open Tier-4 compound slider-adapter stretch frontier.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [FAIL](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-slider_adapter_combined_stretch) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) |

**Recommendation from the dated diagnosis.** Tighten early-suffix finite-N B=2 critic generalization (combined_r_v <= 0.45 across all 5 terminal checks) without regressing any rev-28 required or stretch pass.

Evidence: [Experiment page](experiments/slider_adapter_combined_stretch.md) · [Task declaration](../../configs/forge/tasks/slider_adapter_combined_stretch.json).


<a name="cap_3d_discrete_cond_diversity"></a>

## Law 3.3 Capability Probe: Single-Draw High-Cardinality Discrete 3D [B,16,16] Conditional Diversity

Test: `cap_3d_discrete_cond_diversity` · Held for qualification; included in full-suite results.

**What it tests.** Two-arm 3D [B,16,16] bimodal discrete-conditioned sequence probe (Arm A low-cardinality int64[B] K=4 vs Arm B high-cardinality int64[B,16] K_eff >= 10^6 where every training context is effectively a singleton stratum) isolating whether discrete fiber conditioning preserves latent diversity (z_diversity_ratio >= 0.65, sign_balance >= 0.30, template_cos >= 0.90, mode_hq >= 0.85) without collapsing singleton strata to a deterministic mean.

**Historical diagnosis (2026-12-24).** unified-v21 collapses both low- and high-cardinality latent diversity (lc_cond_z_diversity_ratio = 0.238, hc_cond_z_diversity_ratio = 0.037, hc_cond_sign_balance = 0.008); unified-v22 closes the low-cardinality arm (lc_cond_z_diversity_ratio = 0.965, lc_cond_mode_hq = 0.854) and raises high-cardinality diversity 11x (0.426) and sign balance 19x (0.146), but remains below the >= 0.65 diversity, >= 0.30 sign-balance, >= 0.90 template-cosine (0.780), and >= 0.85 mode_hq (0.295) thresholds on single-draw high-cardinality contexts.

**Historical passer evidence.** No selected rev-28 family passes on NVIDIA L4: FAIL on Unified (`unified-v22` at `864a82e1744b` and `unified-v21` baseline); unmeasured on other families.

- No current rev-28 NVIDIA L4 pinned family passes; open high-cardinality discrete Law 3.3 frontier.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [FAIL](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_3d_discrete_cond_diversity) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) |

**Recommendation from the dated diagnosis.** Close single-draw high-cardinality discrete 3D bimodal diversity and template alignment with one unchanged global recipe while preserving all 17 Tier-1 required passes.

Evidence: [Experiment page](experiments/cap_3d_discrete_cond_diversity.md) · [Task declaration](../../configs/forge/tasks/cap_3d_discrete_cond_diversity.json).


<a name="cap_3d_sparse_critic_revival"></a>

## Law 2.2 Capability Probe: Sparse High-D 3D [B,16,32] Transformer Critic Revival

Test: `cap_3d_sparse_critic_revival` · Held for qualification; included in full-suite results.

**What it tests.** Two-arm 3D [B,16,32] (512D) sparse one-hot sequence probe (Arm A simplex s01 vs Arm B signed sparse pm1) isolating whether scoped vector non-degeneracy revival prevents high-D Transformer critic slope collapse and drives active-peak acquisition (pm1_active_peak_height >= 0.50, pm1_token_peak_acc >= 0.80, pm1_cond_pattern_acc >= 0.90).

**Historical diagnosis (2026-12-24).** Both unified-v22 and unified-v21 sweep Arm A (s01_token_peak_acc = 1.0, s01_active_peak_height = 0.995) and Arm B pattern adherence (pm1_cond_pattern_acc = 1.0), and unified-v22 lifts the sparse pm1 whitened critic slope 2.5x (0.046 vs 0.019), but unified-v22 still finishes just short on pm1_token_peak_acc (0.792 vs >= 0.80) and pm1_active_peak_height (0.367 vs >= 0.50).

**Historical passer evidence.** No selected rev-28 family passes on NVIDIA L4: FAIL on Unified (`unified-v22` at `864a82e1744b` and `unified-v21` baseline); unmeasured on other families.

- No current rev-28 NVIDIA L4 pinned family passes; open sparse high-D Law 2.2 revival frontier.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [FAIL](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_3d_sparse_critic_revival) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) |

**Recommendation from the dated diagnosis.** Lift sparse pm1 whitened critic slope and active-peak amplitude above >= 0.50 / >= 0.80 accuracy without harming high-D non-sparse 2D/4D critics.

Evidence: [Experiment page](experiments/cap_3d_sparse_critic_revival.md) · [Task declaration](../../configs/forge/tasks/cap_3d_sparse_critic_revival.json).


<a name="cap_3d_discrete_thermal_settling"></a>

## Law 1/3 Capability Probe: 3D Discrete-Conditioned Equilibrium & Thermal Settling

Test: `cap_3d_discrete_thermal_settling` · Held for qualification; included in full-suite results.

**What it tests.** Three-arm 3D sequence settling probe (unconditional uc, low-cardinality discrete lc, multi-token discrete mt) isolating whether noiseless-subspace thermal cooling settles mean error (<= 0.10), covariance error (<= 0.25), late mean peak-to-peak drift (<= 0.05), and late step jitter RMS (<= 0.012) across all 3 terminal suffix checks.

**Historical diagnosis (2026-12-24).** unified-v21 fails 9 thresholds across all three arms (mt_cov_err = 0.981, mt_late_mean_ptp = 0.130, lc_late_mean_ptp = 0.149); unified-v22 passes every single metric at the final step 1200 (final_min_margin = +0.077, uc_mean_err = 0.023, lc_mean_err = 0.044, mt_mean_err = 0.043, mt_cov_err = 0.134, mt_late_mean_ptp = 0.046, mt_late_step_jitter_rms = 0.0036) and at step 1050, missing only a transient mid-suffix excursion at step 1125 on the multi-token arm.

**Historical passer evidence.** No selected rev-28 family passes on NVIDIA L4: FAIL on Unified (`unified-v22` at `864a82e1744b` and `unified-v21` baseline); unmeasured on other families.

- No current rev-28 NVIDIA L4 pinned family passes; open 3D discrete thermal settling frontier.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [FAIL](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_3d_discrete_thermal_settling) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) |

**Recommendation from the dated diagnosis.** Eliminate the transient mid-suffix excursion on the multi-token discrete arm so all 3 terminal suffix checks pass with positive margin.

Evidence: [Experiment page](experiments/cap_3d_discrete_thermal_settling.md) · [Task declaration](../../configs/forge/tasks/cap_3d_discrete_thermal_settling.json).


<a name="seq3d_bytegan_transformer_stretch"></a>

## Stretch: Combined Mini-ParticleLLM 3D [B,32,16] Zero-Norm 1D-RoPE Transformer ByteGAN

Test: `seq3d_bytegan_transformer_stretch` · Held for qualification; included in full-suite results.

**What it tests.** Tier-4 compound stress test combining all five 3D sequence-Transformer regimes simultaneously: 3D [B,32,16] (512D, R=22.6) zero-norm 1D-RoPE Transformer ByteGAN with int64[B,32] conditioning requiring simultaneous shape parity, unsaturated margins (margin_p95 <= 6.0, logit_sat_frac <= 0.15), probe economy (d_forwards_per_step <= 8.5), discrete conditional diversity (cond_z_diversity_ratio >= 0.65, cond_sign_balance >= 0.30, cond_template_cos >= 0.88, cond_mode_hq >= 0.85), bit accuracy (token_bit_acc >= 0.88), and late settling (late_step_jitter_rms <= 0.02).

**Historical diagnosis (2026-12-24).** unified-v21 saturates logits (margin_p95 = 9.65, logit_sat_frac = 0.5625, whitened slope = 20.97) and blows probe cost (19.82 D-forwards/step); unified-v22 cleanly resolves margin saturation (margin_p95 = 1.09, logit_sat_frac = 0.0, slope = 2.50) and cuts probe cost 2.5x to 7.97 D-forwards/step (<= 8.5), but remains below the compound discrete diversity, template cosine (0.714), bit accuracy (0.689), and late jitter (0.036) targets.

**Historical passer evidence.** No selected rev-28 family passes on NVIDIA L4: FAIL on Unified (`unified-v22` at `864a82e1744b` and `unified-v21` baseline); unmeasured on other families.

- No current rev-28 NVIDIA L4 pinned family passes; open Tier-4 compound 3D sequence-Transformer stretch frontier.

**Selected recipes' recorded results:**

| Selected recipe | Result |
| --- | --- |
| [Unified](families/unified.md#cohort-cuda-9d2bdbde1716) | [FAIL](families/unified.md#cohort-cuda-9d2bdbde1716-experiment-seq3d_bytegan_transformer_stretch) |
| [Atlas](families/atlas.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/atlas.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) |
| [Axiom](families/axiom.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/axiom.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) |
| [BCAP](families/bcap-pure.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) |
| [BISPF](families/bispf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/bispf.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) |
| [E22](families/e22.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/e22.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) |
| [EMPF](families/empf.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/empf.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) |
| [GAN v3 release 0.7](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) |
| [K3P](families/k3p.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/k3p.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) |
| [KA2](families/ka2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/ka2.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) |
| [R1/R2](families/r1r2.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) |
| [RHBI](families/rhbi.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) |
| [WFR-Core](families/wfr_core.md#cohort-cuda-09ccd56831f0) | [NOT MEASURED](families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) |

**Recommendation from the dated diagnosis.** Close single-draw high-cardinality discrete diversity, bit accuracy, and late settling jointly inside the 512D RoPE Transformer host without regressing margin stability or probe economy.

Evidence: [Experiment page](experiments/seq3d_bytegan_transformer_stretch.md) · [Task declaration](../../configs/forge/tasks/seq3d_bytegan_transformer_stretch.json).
