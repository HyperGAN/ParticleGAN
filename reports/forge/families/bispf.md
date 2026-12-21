<!-- Generated Forge family report -->

# BISPF

[← Family leaderboard](../technique-inventory.md) · [Capabilities by question](../capabilities/README.md) · [Capability Matrix](../technique-inventory.md#capability-matrix) · [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Experiment Catalog](../experiments/README.md) · [Unresolved Problems](../problems.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/) · [HF Space](https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard)

## Executive summary

| Field | Value |
| --- | --- |
| Selected candidate | `bispf-optimized-quintic-v1` |
| Distinct full-suite outcomes | **6 PASS** · **9 FAIL** · 71 not measured (of 86 distinct tests; fixed list `technique-inventory-full-suite-2026-12-21`) |
| Counted view requirements | Tier 1: 15/34 (6 not run) · Tier 2: 0/72 (72 not run) · Tier 3: 0/7 (7 not run) · Tier 4: 0/0 · Total: 15/113 (85 not run) |
| DCGAN r256 speed | [341.38 ms/step](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/bispf-dcgan_performance_r256-e57db770fedc1f01.json) |
| Screening status | Measured (9 fails) |
| Tags | [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [capped-input-gradients](../technique-inventory.md#tag-capped-input-gradients) · [constant-learning-rate](../technique-inventory.md#tag-constant-learning-rate) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) · [selectable-loss](../technique-inventory.md#tag-selectable-loss) |

### Quickstart

Public preset: `bispf_optimized`

```python
import torch
from torch import nn
from particlegan import BatchDistanceDiscriminator, GANTrainer, get_recipe, init

recipe = get_recipe('bispf_optimized', total_steps=1000)
G = init.deterministic_orthogonal_(nn.Sequential(
    nn.Linear(recipe.z_dim, 64), nn.LeakyReLU(0.2), nn.Linear(64, 2)), seed=0)
D = init.deterministic_orthogonal_(BatchDistanceDiscriminator(), seed=1)
prior = init.deterministic_orthogonal_(recipe.make_prior())
trainer = GANTrainer(recipe, G, D, prior=prior, seed=0)
stats = trainer.step(torch.randn(recipe.batch_size, 2))
```

**Tags:** [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [capped-input-gradients](../technique-inventory.md#tag-capped-input-gradients) · [constant-learning-rate](../technique-inventory.md#tag-constant-learning-rate) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) · [selectable-loss](../technique-inventory.md#tag-selectable-loss)

## Technique overview

Born-Infeld Sinkhorn Particle Flow (BISPF) is a constant-learning-rate ParticleGAN formulation with no EMA critic copy. It couples real and generated samples via scale-free entropic Optimal Transport (Sinkhorn-Knopp), regularizes critic gradients along real endpoints, fake endpoints, and Sinkhorn transport chords using a two-regime Elastic Born-Infeld potential with a zero-mean logit gauge, regularizes the particle prior with a degree-of-freedom-aware Stratified Blue-Noise Particle (SBNP) tether/repulsion law, and applies scale-free Harmonic Mode Capture thermal cooling once all modes are captured.

<a name="how-it-addresses-laws"></a>

## How BISPF addresses the current laws

> *"We test explanations for unstable GAN training and compare the energy recipes need to reach and sustain quality."*

This law taxonomy is a living scientific framework derived from current mathematical and empirical audits. Individual laws may be refined, split, merged, or replaced as new counterexamples and evidence emerge. [Experiments, capabilities and working theory](../LAWS_HUB.md) · [Working theory of adversarial learning](../../../docs/theory-laws.md).

These mechanisms describe the recipe's design. Check the test results to see where it worked.

| Law | Mechanism coverage | Primary mechanism |
| --- | --- | --- |
| [Law 1: Representational & Chart Economy](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy) | Partial mechanism | Degree-of-freedom-aware Stratified Blue-Noise Particle (SBNP) prior regularizer |
| [Law 2: Potential Force & Dissipation Geometry](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) | Mechanism described | Elastic Born-Infeld Transport-Chord Regularizer (EBI-TCR) + harmonic floor + zero-mean gauge (RoR) |
| [Law 3: Observation, Metric & Fiber Identifiability](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability) | Partial mechanism | Median-normalized global Sinkhorn coupling for transport chords and optional SRpGAN pairing |
| [Law 4: Realizable, Conditioned, Contractive Dynamics](../../../docs/theory-laws.md#13-traceability-crosswalk-to-active-registry-configsforgelawsjson-and-legacy-taxonomies) | Partial mechanism | Zero-momentum DualNorm (batched SVD + quintic conv) + Harmonic Mode Capture cooling + direction_blend |

<a name="mechanism-law1"></a>

### Law 1 — Representational & Chart Economy (Partial mechanism)

*Can the system represent the target probability measure across smooth and disconnected supports with minimal chart action and faithful local metric conservation?*

**Check the evidence**

- [Can the generator cover every cluster in the right proportions?](../capabilities/represent_disconnected_multimodal_support.md#family-bispf)
- [Can the generator learn the shape and tilt of each cluster?](../capabilities/recover_anisotropic_local_covariance.md#family-bispf)
- [Does each cluster keep its spread in all 32 dimensions?](../capabilities/preserve_highd_full_rank_covariance.md#family-bispf)
- [Does the path between two samples follow the curve?](../capabilities/interpolate_smooth_curved_manifold.md#family-bispf)
- [Can every byte get its own distinct code?](../capabilities/recover_exact_discrete_codebook.md#family-bispf)
- [Can the model recover rare symbols from noisy examples?](../capabilities/resolve_noisy_discrete_atomic_support.md#family-bispf)
- [Which symbols survive when the same codebook gets noisier?](../capabilities/preserve_codebook_recovery_across_noise_scales.md#family-bispf)

**Recipe details**

- **Mechanism:** Degree-of-freedom-aware Stratified Blue-Noise Particle (SBNP) prior regularizer
- **How it works:** Preserves initial latent mean/covariance and prevents local particle clumping via scale-free k-NN log-repulsion when table capacity exceeds `2*k_nn + d_z`, while leaving tiny discrete codebooks unperturbed.
- **Known limits:** Does not construct an adaptive multimodal prototype chart or generator pullback isometry; separated, anisotropic, unequal-mass, and discrete image targets still exhibit mode bridging and mass-share errors.

<a name="mechanism-law2"></a>

### Law 2 — Potential Force & Dissipation Geometry (Mechanism described)

*Does the critic potential communicate scale-equivariant, informative, unbiased forces with dimension-independent normal dissipation?*

**Check the evidence**

- [Can the critic give useful feedback without extreme scores?](../capabilities/bound_critic_slope_and_logit_gauge.md#family-bispf)
- [Does changing units alter the critic’s feedback?](../capabilities/maintain_scale_equivariant_critic_slope.md#family-bispf)
- [Can the critic stay active and escape a background-mean trap on sparse sequences?](../capabilities/prevent_sparse_highd_critic_collapse.md#family-bispf)
- [Can the critic stop pushing samples off the target curve?](../capabilities/sustain_manifold_normal_dissipation.md#family-bispf)
- [Does the critic’s slope penalty give a gradient of the right size and direction?](../capabilities/preserve_mixed_derivative_faithfulness.md#family-bispf)
- [Can the critic generalize beyond its training examples?](../capabilities/resist_finite_sample_critic_memorization.md#family-bispf)

**Recipe details**

- **Mechanism:** Elastic Born-Infeld Transport-Chord Regularizer (EBI-TCR) + harmonic floor + zero-mean gauge (RoR)
- **How it works:** Evaluates a smooth Elastic Born-Infeld wall (`kappa=1`) with a harmonic floor (`lambda_floor=0.0005`) and zero-mean logit gauge (`gamma_gauge=0.0005`) on real endpoints, fake endpoints, and Sinkhorn transport chords via exact RoR without an EMA critic copy.
- **Known limits:** Exact RoR double-backward adds high-resolution convolutional overhead, and the small harmonic floor (`0.0005`) provides weak equilibrium damping on difficult tasks.

<a name="mechanism-law3"></a>

### Law 3 — Observation, Metric & Fiber Identifiability (Partial mechanism)

*Is the target probability measure identifiable from finite batches through the observation channel, intrinsic metric, and conditional/bidirectional fibers?*

**Check the evidence**

- [Can the generator learn the whole pattern from incomplete data?](../capabilities/recover_partially_observed_distribution.md#family-bispf)
- [Does each generated solution minimize its own cost?](../capabilities/recover_cost_conditioned_optima.md#family-bispf)
- [Can the model recover both the width and frequency of each cluster?](../capabilities/resolve_multiscale_and_intrinsic_subspace_metric.md#family-bispf)
- [Can particles reach clusters across a wide empty gap?](../capabilities/transport_across_beyond_horizon_valleys.md#family-bispf)
- [Does each condition get the right range of outputs?](../capabilities/deconfound_conditional_fiber_and_tails.md#family-bispf)
- [Does each unique or small-stratum discrete prompt keep genuine multimodal diversity and dispersion?](../capabilities/preserve_high_cardinality_discrete_conditional_diversity.md#family-bispf)
- [Can the encoder tell which hidden code likely produced a sample?](../capabilities/invert_bidirectional_encoder_fibers.md#family-bispf)

**Recipe details**

- **Mechanism:** Median-normalized global Sinkhorn coupling for transport chords and optional SRpGAN pairing
- **How it works:** Computes a doubly-stochastic Sinkhorn coupling on median-normalized batch distances to align critic transport chords and estimate bidirectional 95th-percentile transport capture.
- **Known limits:** Global median distance normalization fails heteroscedastic unequal-width/unequal-mass mixtures and beyond-horizon shifts, and lacks conditional fiber drift-variance deconfounding (failing DDGAN chains).

<a name="mechanism-law4"></a>

### Law 4 — Realizable, Conditioned, Contractive Dynamics (Partial mechanism)

*Can the discrete parameter updates realize width-calibrated, spectrally conditioned, scale-homogeneous, and game-contractive functional motion?*

**Check the evidence**

- [Can a small update cause a large jump in the output?](../capabilities/control_functional_trust_and_kreiss_transients.md#family-bispf)
- [Do equivalent layers learn the same way?](../capabilities/preserve_operator_and_norm_realization_parity.md#family-bispf)
- [Can a deep critic recover directions it barely responds to?](../capabilities/recover_deep_spectral_conditioning.md#family-bispf)
- [Can one recipe learn the same pattern at vastly different scales?](../capabilities/preserve_multi_decade_scale_homogeneity.md#family-bispf)
- [Can training adapt when the signal suddenly changes?](../capabilities/filter_nonstationary_shocks_and_cold_wakeups.md#family-bispf)
- [Does the training path depend on the clock or a restart?](../capabilities/preserve_clockfree_restart_invariance.md#family-bispf)
- [Can a model learn with four-bit or eight-bit numbers?](../capabilities/tolerate_low_precision_quantization_noise.md#family-bispf)
- [Does late-stage chatter cool down on discrete-conditioned sequences just as on unconditional runs?](../capabilities/sustain_conditioned_equilibrium_settling.md#family-bispf)
- [Do the generator and critic settle or keep circling?](../capabilities/contract_pure_adversarial_rotation.md#family-bispf)
- [Do both players still influence the game when one is much larger?](../capabilities/maintain_two_player_timescale_balance.md#family-bispf)
- [Can one update improve two nearly opposing objectives?](../capabilities/resolve_multi_objective_pareto_conflict.md#family-bispf)

**Recipe details**

- **Mechanism:** Zero-momentum DualNorm (batched SVD + quintic conv) + Harmonic Mode Capture cooling + direction_blend
- **How it works:** Pairs DualNorm matrix polar updates (with quintic per-offset convolution rule on wide CUDA kernels) and `direction_blend` conflict projection with Harmonic Mode Capture thermal cooling under constant learning rates and 1:1 alternation.
- **Known limits:** Lacks realized generator pushforward secant trust for severe Kreiss imbalance, lacks dynamic-1e-38 rail rescaling, and fails 11/29 measured full-suite tasks including heteroscedastic vectors, discrete images, and DDGAN chains.

## Update loop diagram

```mermaid
flowchart TD
    Batch["Real x & Prior z ~ P"] --> Gen["Generator y = G(z)"]
    Batch --> Sinkhorn["Law 3A: Median-Normalized Sinkhorn Coupling Pi"]
    Gen --> Sinkhorn
    Sinkhorn --> EBI["Law 2: EBI-TCR Endpoints + Chords + Gauge (RoR)"]
    EBI --> StepD["Law 4: DualNorm (Quintic Conv, beta1=0) D Step"]
    StepD --> ReGen["Resample z ~ P, Recompute y = G(z)"]
    ReGen --> SBNP["Law 1: SBNP Prior Tether + k-NN Repulsion"]
    SBNP --> Cool["Law 4.4: Harmonic Mode Capture Thermal Cooling"]
    Cool --> StepG["Law 4: direction_blend + DualNorm G, P, E Step"]
    StepG --> Batch
```

## Mathematical formulation

$G$ is the generator, $D$ the raw-score critic, $P$ the task prior with $N$ locations in $\mathbb R^{d_z}$, $x$ a real batch, $z\sim P$ a latent batch and $y=G(z)$ the generated batch. $\Pi$ is the doubly-stochastic Sinkhorn coupling computed from median-normalized squared Euclidean distances $`C_{ij}=\lVert x_i-y_j\rVert_2^2/\bar d^2`$. $`x_{\mathrm{chord}}=(1-u)y+u x_{\pi}`$ is a stratified Sinkhorn transport chord. $g_r=\nabla_x D(x)$, $g_f=\nabla_y D(y)$, and $`g_c=\nabla_{x_{\mathrm{chord}}} D(x_{\mathrm{chord}})`$ are input gradients; $d$ counts critic-input coordinates, $\kappa$ is the cap threshold, $`\lambda_{\mathrm{floor}}`$ the harmonic floor weight, $`\lambda_{\mathrm{cap}}`$ the elastic cap weight, and $`\gamma_{\mathrm{gauge}}`$ the zero-mean logit gauge weight.

**Elastic Born-Infeld Transport-Chord Regularizer and Zero-Mean Gauge**

$$
R_{\mathrm{BISPF}}=\frac{\lambda_{\mathrm{floor}}}{6d}\mathbb E\left[\lVert g_r\rVert_2^2+\lVert g_f\rVert_2^2+\lVert g_c\rVert_2^2\right]+\frac{\lambda_{\mathrm{cap}}}{2}\mathbb E\left[\phi_\beta(\lVert g_r\rVert_2-\kappa)^2+(1-\alpha_c)\phi_\beta(\lVert g_f\rVert_2-\kappa)^2+\alpha_c\phi_\beta(\lVert g_c\rVert_2-\kappa)^2\right]+\frac{\gamma_{\mathrm{gauge}}}{2}\bar D^2
$$

Here $`\phi_\beta(u)=\beta^{-1}\log(1+e^{\beta u})`$ is the smooth Born-Infeld elastic wall, $`g_c=\nabla_x D((1-u)y+u x_\pi)`$ is the critic gradient along Sinkhorn transport chords, and $\bar D=\frac{1}{2}(\mathbb E[D(x)]+\mathbb E[D(y)])$ pins the translational logit gauge without an EMA critic network copy.

**Stratified Blue-Noise Particle (SBNP) Prior Regularizer**

$$
R_{\mathrm{SBNP}}(P)=\lambda_P\left(\mathcal T_{\mathrm{moment}}(P)+w_{\mathrm{repel}}\thinspace\mathbb I(N>2k_{\mathrm{nn}}+d_z)\thinspace\frac{1}{N k_{\mathrm{nn}}}\sum_{i=1}^N\sum_{m=1}^{k_{\mathrm{nn}}}\log\left(1+\frac{\bar r_{\mathrm{knn}}^2}{\lVert z_i-z_{\mathcal N_m(i)}\rVert_2^2+\epsilon}\right)\right)
$$

Preserves the initial latent mean and (when $`N>2k_{\mathrm{nn}}+d_z`$) initial covariance while preventing local particle clumping via scale-free $`k`$-NN log-repulsion.

## Simplified pseudocode

```text
Choose an adversarial loss, optimizer and constant learning rates.
For each task-owned training update:
  Sample real x and latent z from the task prior P; compute y=G(z).
  Compute scale-free Sinkhorn coupling Pi between x and stop_gradient(y).
  Sample stratified Sinkhorn transport chords x_chord = (1 - u) stop_gradient(y) + u x_pi.
  Evaluate EBI potential on input-gradient norms at x, stop_gradient(y) and x_chord plus zero-mean logit gauge.
  Apply Harmonic Mode Capture thermal cooling when bidirectional 95th-percentile nearest-neighbor transport distance is inside the capture basin.
  Backpropagate critic adversarial loss + BISPF penalty and step D.
  With D fixed, recompute differentiable fake samples y=G(z) and evaluate generator adversarial loss + SBNP prior regularizer.
  Step G, trainable prior P and encoder E when present using constant learning rates.
```

## Training details

| Characteristic | Behavior |
| --- | --- |
| Adversarial loss | Selectable non-saturating logistic (selected DualNorm configuration), paired relativistic logistic, Sinkhorn relativistic logistic (SRpGAN), hinge, Wasserstein or least squares. Joint encoder/generator hosts train both critic streams. |
| Optimizer | Supports DualNorm (selected configuration: zero momentum, smoothing 0.001, per-offset convolution) as well as native Adam and formulation-owned BISPF optimizers without an EMA critic network copy. |
| Learning rates and annealing | Strictly constant: selected global LR $0.012$, critic multiplier $1.5$ and prior multiplier $2.5$, with network and prior LR floors fixed at $1.0$ (zero LR annealing). |
| Parameter-gradient clipping | None. Critic spike guard is disabled; gradient bounding acts smoothly through the Elastic Born-Infeld critic potential. |
| Critic penalties and anchors | Two-regime Elastic Born-Infeld Transport-Chord Regularizer (EBI-TCR) evaluated on real, fake and Sinkhorn transport-chord inputs ($\kappa=1$, sharpness $\beta=30$, harmonic floor $`\lambda_{\mathrm{floor}}=0.0005`$, chord blend $0.02$) plus a zero-mean logit gauge ($`\gamma_{\mathrm{gauge}}=0.0005`$). No EMA critic anchor. |
| Damping and update guards | Scale-free Harmonic Mode Capture thermal cooling damps post-convergence Poisson mini-batch fluctuations below DualNorm's smoothing floor when the bidirectional 95th-percentile nearest-neighbor distance enters the harmonic capture basin. |
| Training and sampling noise | No scheduled additive critic-input or generator-output training noise in the selected benchmark configuration ($0.0$). Task-declared MoG intrinsic sigma is preserved. |
| Parameter averaging and serving | Generator EMA decay=$`0`$ and serve_average=$`0`$; all evaluations score live unaveraged weights. |

## Configuration differences

- BISPF combines the Elastic Born-Infeld Transport-Chord Regularizer (EBI-TCR), zero-mean logit gauge, Stratified Blue-Noise Particle (SBNP) prior regularizer, and Harmonic Mode Capture thermal cooling under constant learning rates.
- The SBNP prior regularizer automatically adapts to prior table capacity: when $`N \le 2 k_{\mathrm{nn}} + d_z`$ (such as the 5-row discrete word codebook), covariance tethering and $`k`$-NN repulsion are disabled so discrete codebooks are unperturbed; for continuous particle clouds ($`N > 2 k_{\mathrm{nn}} + d_z`$), both the initial-moment tether and scale-free $`k`$-NN log-repulsion are active.
- One global trainer configuration supplies every displayed result across Tier 1, Tier 2 and Tier 3; task-owned architectures, priors, initializations, budgets and gates remain fixed.
- The opt-in throughput recipe combines optimizer_svd_backend="batched" with training_precision="bf16_channels_last". See the [source-bound throughput and quality study](../bispf-throughput/README.md) for workload-specific measurements, unchanged failures and separate current-policy versus endurance-diagnostic results. It does not change the selected recipe or public default.

<details>
<summary>Implementation and recipe sources</summary>

These links support the explanation. Recorded results below remain bound to their own executed source.

- [particlegan/bispf.py](../../../particlegan/bispf.py)
- [particlegan/recipes.py](../../../particlegan/recipes.py)
- [particlegan/training.py](../../../particlegan/training.py)
- [configs/forge/ideas/bispf-v1.json](../../../configs/forge/ideas/bispf-v1.json)
- [configs/forge/ideas/bispf-v2.json](../../../configs/forge/ideas/bispf-v2.json)
- [configs/forge/studies/bispf-v1-study.json](../../../configs/forge/studies/bispf-v1-study.json)
- [configs/forge/studies/bispf-v2-study.json](../../../configs/forge/studies/bispf-v2-study.json)
- [reports/forge/bispf/README.md](../bispf/README.md)

</details>

Generated from one selected configuration per runtime. Recorded verdicts retain their original scientific contracts; grouping them under current views grants no new qualification.

## Performance

DCGAN on deterministic mock RGB data measures finite-update speed and memory. These separate performance-source receipts confer no image-quality, scientific qualification or default-promotion credit. Standard BatchNorm is retained in generator and critic; critic input gradients therefore include batch coupling. The shared critic uses a flattened 4×4 Linear scalar head for policy feature extraction; its module layout is fixed across recipes.

Synchronized wall time for one public trainer update, including its critic/generator/prior work; warmup, construction, mock-data generation, evaluation, GIFs and checkpoint writes are excluded.

Every cell is one run; timings are never pooled across devices or contention states. Compare only rows with the same task and matched key (source, runtime/dtype, physical device, initialization and batch streams). Unknown or contended observations are unpaired. Resolution progression changes the task, while each candidate keeps one global recipe. Images/s is B divided by full update time (one D and one G/prior update with separate real batches). Three warmup and ten measured updates give short-window median/p95 measurements; long-horizon policy costs and component phase times remain unknown.

[Compact performance evidence index](../scaling-performance.json) · [Protocol and bounded reproduction](../../../docs/forge-scaling-performance.md)

This registration covers 11 complete recipes. Historical alternatives outside its registered family roster add no missing benchmark cells. A changed selected recipe within a registered family remains unknown until measured.

### NVIDIA RTX A6000 · GPU-548116b7-9dbe-de58-b3d9-a6e27b0f74ce

Performance source `243b8746446b` (commit `d438ade7020f07a8d8518ade2babeffc8dc5d2b3`); runtime `8be0f1612c1a`; torch.float32; PyTorch 2.15.0+cu132; 48592.125 MiB device memory.

Task prior: particle_cloud, sigma 0.0, 256 initial locations. The common finite-table performance exception retains each recipe's prior update policy and regularizer. Exact prior and resource specifications remain part of every task key.

| Family / recipe | Task (RGB size, batch, width) | Execution | Median / p95 update ms | Images/s | GPU peak allocated / reserved MiB | Contention | Matched key / evidence |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| BISPF · `bispf-optimized-quintic-v1` | dcgan_performance_r32: 32², B16, W64 | COMPLETE | 28.73 / 28.85 | 557.53 | 213.14 / 278.00 | clear | `b23130f46ae9` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/bispf-dcgan_performance_r32-36b388c6707d04ea.json) |
| BISPF · `bispf-optimized-quintic-v1` | dcgan_performance_r64: 64², B16, W64 | COMPLETE | 50.35 / 51.48 | 316.77 | 263.26 / 406.00 | clear | `8224f2b29e8f` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/bispf-dcgan_performance_r64-1b8c21dc6de9c405.json) |
| BISPF · `bispf-optimized-quintic-v1` | dcgan_performance_w128: 64², B16, W128 | COMPLETE | 108.19 / 109.57 | 147.78 | 674.18 / 890.00 | clear | `dea8c1563dc2` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/bispf-dcgan_performance_w128-cc2e9f10bf557c7e.json) |
| BISPF · `bispf-optimized-quintic-v1` | dcgan_performance_b64: 64², B64, W64 | COMPLETE | 90.10 / 90.54 | 711.23 | 526.86 / 758.00 | clear | `29a528c7ad6b` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/bispf-dcgan_performance_b64-1a381994dbe0de29.json) |
| BISPF · `bispf-optimized-quintic-v1` | dcgan_performance_r128: 128², B16, W64 | COMPLETE | 121.01 / 121.79 | 132.32 | 598.24 / 808.00 | clear | `fb14c59178bb` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/bispf-dcgan_performance_r128-22b261064b805f1c.json) |
| BISPF · `bispf-optimized-quintic-v1` | dcgan_performance_r256: 256², B16, W64 | COMPLETE | 341.38 / 341.97 | 46.89 | 2,087.28 / 2,272.00 | clear | `5b379f921afb` · [receipt](../scaling-receipts/dcgan-performance-cloud-e132cf1f36af/bispf-dcgan_performance_r256-e57db770fedc1f01.json) |

<a name="cohort-cuda-09ccd56831f0"></a>

## Current benchmark

Runtime: **cuda**. Selected configuration: [bispf-optimized-quintic-v1](../../../configs/forge/ideas/bispf-optimized-quintic-v1.json).

Recorded qualification: **tier 0**, discriminator_stability revision 26. Other view rows below are navigation over recorded task evidence, not recomputed qualification. Their counts follow the declared view revisions (clockfree_continuous 6, discriminator_stability 28, formulation_comparison 4, host_profile_transfer 7, quality_coverage 5); the recorded qualification keeps discriminator_stability revision 26 until new ordinary evidence is registered.

<details>
<summary>Configuration, source and runtime provenance</summary>

Source digest: `bf6cb960e5101bce729b233e81a143124418b1401b4beef9f723e5d27c95d1f8`. Candidate revision: `11c437fcd8e69370b232f884b579fc3be0e5fa111b01e257bbad770e33c53a4e`. Runtime cohort: `f142cb7ddc618e10b22d7c0d466779a077635d87e16467ae65797880af7cf6cc`.

[Frozen numerical evidence](../technique-evidence/c4000402c6e0bd3b3f983a08429a0f69a604588ec03dd49049fb49b058843f43.json) · [Complete recipe, prior, initialization and sampling bindings](../technique-inventory.json)

Selection: recorded_source_measurement. Recorded source-bound original measurement retained; stale against current task contracts. No current measurement, qualification reuse or comparable live ranking. Original selection: Retain the previously selected configuration in its verified new-policy source cohort; no outcome-based recipe reselection, qualification transfer or default adoption.

</details>

| View | Tier 1 tests | Tier 2 tests | Tier 3 tests | Tier 4 tests | Total distinct tests | Held (measured, not counted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous) | [3/5](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) | [0/11 (11 not run)](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) | [0/2 (2 not run)](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3) | [0/0](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-4) | [3/18 (13 not run)](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous) | — |
| [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability) | [6/17 (6 not run)](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | [0/28 (28 not run)](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | [0/3 (3 not run)](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) | [0/0](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | [6/48 (37 not run)](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability) | [0/38 (34 not run)](bispf.md#cohort-cuda-09ccd56831f0-held) |
| [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison) | [2/4](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) | [0/11 (11 not run)](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) | [0/1 (1 not run)](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-3) | [0/0](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-4) | [2/16 (12 not run)](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison) | — |
| [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer) | [2/4](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) | [0/11 (11 not run)](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) | [0/1 (1 not run)](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3) | [0/0](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-4) | [2/16 (12 not run)](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer) | — |
| [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage) | [2/4](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | [0/11 (11 not run)](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | [0/0](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-3) | [0/0](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-4) | [2/15 (11 not run)](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage) | — |

Separate cohort coverage (excluded from family totals):

| View | Tier 1 tests | Tier 2 tests | Tier 3 tests | Tier 4 tests | Total distinct tests |
| --- | ---: | ---: | ---: | ---: | ---: |
| [bispf_throughput_small](bispf.md#cohort-cuda-09ccd56831f0-bispf_throughput_small) | [0/0](bispf.md#cohort-cuda-09ccd56831f0-bispf_throughput_small-tier-1) | [0/0](bispf.md#cohort-cuda-09ccd56831f0-bispf_throughput_small-tier-2) | [0/0](bispf.md#cohort-cuda-09ccd56831f0-bispf_throughput_small-tier-3) | [0/0](bispf.md#cohort-cuda-09ccd56831f0-bispf_throughput_small-tier-4) | [0/0](bispf.md#cohort-cuda-09ccd56831f0-bispf_throughput_small) |

With run-attempt coverage, not run means no attempt; incompatible means a constructor refusal; blocked means a missing required artifact; diagnostic attempts retain separate-runtime outcomes. Other cohorts retain their recorded missing/preflight counts. All remain in the required denominator. PASS and FAIL both count as executed. Attempted errors retain their status and cause; changes to today's test definition are shown separately from execution coverage.

<a name="cohort-cuda-09ccd56831f0-tier-1"></a>

### Tier 1 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_3d_discrete_cond_diversity](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_3d_tensor_reshape_and_op_parity](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_3d_transformer_margin_saturation](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_carrier_lockdown](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |
| [clockfree_audit_measurement_v1](bispf.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | FAIL | matches recorded run |
| [img_stripes2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | PASS | matches recorded run |
| [interp_sparse_arc](bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [model_ae_gan_multimodal](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [model_ae_reconstruction](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_ae_reconstruction) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_vae_categorical](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [model_vae_hard](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | PASS | matches recorded run |
| [ring16_acquisition_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | FAIL | matches recorded run |
| [t3_iso_scale_mass_8x](bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [zero_tanh_smoke](bispf.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1), [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) | PASS | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_curved_normal_dissipation](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [cap_pure_adversarial_rotation](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [cap_temporal_shock_and_cold_wakeup](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |
| [t3_iso_beyond_horizon_init](bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-tier-2"></a>

### Tier 2 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_gaussian_chain_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [bn_dcgan_rgb32_b256_diagnostic](bispf.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [bytegan_hypercube8](bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [ddgan_bimodal_chain_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [ddgan_gaussian_chain_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [five_word_joint_smoke_1800s](bispf.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law2_pure_adversarial_codim1](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law42_swap_deep_critic_16l](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law44_two_scale_stationary](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law5a_masked_obs_recovery](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law5b_intrinsic_subspace_d64](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [grid100](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [img_bars4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [img_blobs4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [img_intensity2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [interp_img_patch_shift](bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [interp_saddle_barycentric](bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [nash_overpowered_critic_ring16](bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [nash_overpowered_generator_ring16](bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [rotated100](bispf.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [staggered100](bispf.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [vector_anisotropic](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [vector_overlap](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [vector_spiral](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | DIAG_PASS | matches recorded run |
| [vector_unequal_mass_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |
| [vector_unequal_width](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2), [quality_coverage](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) | UNKNOWN | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_bimodal_chain_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [cap_3d_discrete_thermal_settling](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_3d_mixed_cond_stratum_scaling](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_3d_seq_probe_efficiency](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_3d_small_strata_dispersion](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_3d_sparse_critic_revival](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_finite_sample_critic_memorization](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [cap_highd_cond_fiber_bank](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law2_deriv_smooth_vit](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law4_cond_swap_deep_critic_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [fl_law5_energy_action_frontier](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [global_minima_algebraic_net](bispf.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [global_minima_lp_polytope](bispf.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [grid25_convergence_efficiency](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [precision_gaussian_mxfp8](bispf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](bispf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-tier-3"></a>

### Tier 3 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [five_word_joint_hold_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) | UNKNOWN | matches recorded run |
| [grid100_14k](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) | UNKNOWN | matches recorded run |
| [ring_extension_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | [clockfree_continuous](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3), [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3), [formulation_comparison](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-3), [host_profile_transfer](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3) | UNKNOWN | matches recorded run |

<a name="cohort-cuda-09ccd56831f0-tier-4"></a>

### Tier 4 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_bigan_dictionary](bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [cgan_overlapping_classes](bispf.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [fl_law3_highd_orphan_d32_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [grid100_mlp16_10k](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [grid100_res16_scaled_tanh_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [img_bars4_residual16_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [model_misgan_four_mode](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [nash_unequal_width_hostile_imbalance](bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [ring16_bigan_continuous](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [seq3d_bytegan_transformer_stretch](bispf.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](bispf.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | [discriminator_stability](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-09ccd56831f0-held"></a>

### Held tests (still measured)

These tests keep running and keep this recipe's recorded result, but they do not count toward its totals or qualification. Each counts again once its re-entry rule is met.

| Experiment | Held in | Recorded result | Reason | Summary | Re-entry rule |
| --- | --- | --- | --- | --- | --- |
| [cap_curved_normal_dissipation](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Curved S^1_R circle manifold (ker(Sigma_Y)={0}) paired with an equilibrium normal-bundle critic arm isolating sustain_manifold_normal_dissipation (Law 2.2 / potential-force). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_pure_adversarial_rotation](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Live 2D Gaussian GANTrainer paired with a zero-OT bilinear rotational arm isolating contract_pure_adversarial_rotation (Law 4.3 / symplectic-game). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_temporal_shock_and_cold_wakeup](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Explicit non-stationary paired 2D probe (1000x downward scale shock 10.0->0.01 + 400-step dormant coordinate wakeup at step 401) isolating filter_nonstationary_shocks_and_cold_wakeups (Law 4.2 / temporal-filtering). | Promote to Tier 1 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [t3_iso_beyond_horizon_init](bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) | FAIL | stretch: frontier stretch benchmark beyond the required suite | Stationary Law 3B beyond-horizon initialization probe: 128-particle zero-sigma cloud initialized on +-1.5 e_1 (init.KEEP, G=Identity, smooth SiLU critic) must acquire all 4 modes (+-1.5 e_1, +-1.5 e_2) in R^4 from step 1. | — |
| [ae_ddgan_bimodal_chain_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Oracle-free 2-mode AE + 4-step reverse diffusion chain (47 bounds, min_stable=1, 900s cap); stretch until baselined by one global recipe. | Promote to Tier 2 Required once one unchanged global recipe confirms oracle-free passability alongside all counted tiers. |
| [cap_3d_discrete_thermal_settling](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm 3D [B,16,8] (128D > 64) equilibrium-settling probe comparing 4-class discrete, multi-token int64[B,8] discrete, and unconditional arms to isolate sustain_conditioned_equilibrium_settling (Law 4.2). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_3d_mixed_cond_stratum_scaling](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired mixed continuous + discrete 3D [B,3,4] probe (K=256 vs identical-FLOP K=2 at B=128) with deterministic ATen dispatch-scaling ratios isolating minimize_per_step_compute_and_memory_overhead (Law 5.1). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_3d_seq_probe_efficiency](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired below-vs-above-1024D 1D-RoPE Sequence Transformer probe ([B=64,48,8] 384D vs [B=64,48,24] 1152D) with batch-normalized critic forward accounting and stateless exact-RoR fidelity isolating minimize_per_step_compute_and_memory_overhead. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_3d_small_strata_dispersion](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Small-stratum (dim <= 64, K=16, B=64, mean n_c=4) 3D [B,4,6] discrete conditional bimodal dispersion probe isolating preserve_high_cardinality_discrete_conditional_diversity against diagonal-leakage repulsion collapse (Law 3.3a). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_3d_sparse_critic_revival](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired sparse high-D discrete-conditioned one-hot revival probe (3D [B,36,128] 4608D {0,1} and flat [B,1152] {-1,+1} exceeding transport dim caps) isolating prevent_sparse_highd_critic_collapse (Law 2.1). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_cond_finite_sample_memorization](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm conditional 32x32x3 RGB finite-sample memorization probe (Large-D N=inf, Small-D N=256, Large-D N=256 with 16D conditioning) isolating resist_finite_sample_critic_memorization under paired conditional inputs. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_finite_sample_critic_memorization](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-curve 32x32x3 RGB continuous-manifold probe (Arm A Large-D N=inf, Arm B Small-D N=256, Arm C Large-D N=256 >12K params/sample) isolating resist_finite_sample_critic_memorization (Law 2.4 / empirical-generalization). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_highd_cond_fiber_bank](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Paired high-dimensional conditional fiber bank probe (d_c=64, d_x=512 and d_c=8, d_x=512; isometric 4D signal subspace in R^512) isolating deconfound_conditional_fiber_and_tails when conditioning dimension exceeds naive quadratic Gram caps (Law 3.3a). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [cap_small_batch_critic_generalization](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Three-arm small-batch 32x32x3 RGB generalization probe (Stream B=4, Finite B=4, Finite B=2 on N=256 under unmodified GANTrainer with GroupNorm G and Large 3.16M critic) isolating resist_finite_sample_critic_memorization at B in {2, 4}. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law1_highd_rank_d32_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 full-rank Gaussian covariance (P=512) testing Law 1A anisotropic sketching. | — |
| [fl_law2_deriv_smooth_vit](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 2.3 smooth ViT critic probe (600 steps) isolating preserve_mixed_derivative_faithfulness (Law 2.3 / potential-force). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law42_deep_resbn_and_conv1x1_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 64-mode R^128 8-block ResBN paired with 4D Conv1x1 isomorphic twin checking absolute SW1 parity <= 0.015. | — |
| [fl_law4_cond_swap_deep_critic_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 4.2 16-layer skip-free deep critic probe with peak trajectory valley ROC-AUC (800 steps) isolating recover_deep_spectral_conditioning (Law 4.2 / pullback-geometry). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [fl_law5_energy_action_frontier](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Aligned Law 5 energy-to-quality and per-step overhead frontier probe (1000 steps) isolating minimize_per_step_compute_and_memory_overhead and minimize_finite_horizon_energy_to_quality (Law 5 / energy-action). | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_algebraic_net](bispf.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Provably minimal 42-parameter 4-ReLU generator (planted exact oracle error = 0.0) on continuous 6D addition & set-operations manifold X = (u1, u2, u1+u2, max, min, \|u1-u2\|) under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [global_minima_lp_polytope](bispf.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | HiGHS-verified computable-optimum 6-vertex LP solution manifold X = (c, argmin_{Ax<=b} c^T x) in R^4 grading exact primal feasibility violation, LP optimality gap, and 6/6 normal-cone vertex recovery under unmodified GANTrainer. | Promote to Tier 2 Required once one unchanged global recipe confirms passability alongside all counted tiers. |
| [grid25_convergence_efficiency](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | Confirm sustained clean 25-mode quality by update 250 within 6,000 gross GPU J on an RTX A6000. Record confirmation by 209 as the secondary target on the same complete 1,000-update run. | — |
| [precision_gaussian_mxfp8](bispf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format MXFP8 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [precision_gaussian_nvfp4](bispf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format NVFP4 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [bytegan_bigan_dictionary](bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | Can a joint BiGAN (G, E, D) with 256 zero-sigma ParticlePrior codes learn a bidirectional 1-to-1 byte dictionary over {-1, +1}^8 with exact generation, byte reconstruction, and particle indexing? | Consider counted status only after independent calibration and one global recipe that passes bidirectional 256-byte dictionary lookup while retaining every counted pass. |
| [cgan_overlapping_classes](bispf.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) | [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Mirza-Osindero concat vs Miyato-Koyama projection cGAN on 4 overlapping annular rings testing class separability. | — |
| [fl_law1_aniso_unequal_modes](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8-mode 10:1 rotated anisotropic ellipses with 4:1 mass skew and batch size 16 testing Law 1A local metric. | — |
| [fl_law2_groupnorm_and_vit_sprites_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 32x32x3 RGB 4-class sprites with ResNet+GroupNorm generator and ViT SDPA critic over 1,600 steps. | — |
| [fl_law3_highd_orphan_d32_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 target with 8% distant orphan isolating Law 3A high-dimensional transport. | — |
| [grid100_mlp16_10k](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Calibrated 10,000-step 16-layer skip-free unnormalized MLP generator on the 100-mode grid100 target. | — |
| [grid100_res16_scaled_tanh_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Clean un-neutered 1/sqrt(14) branch-scaled 16-layer ResNet with LayerNorm and exact-autograd TanhRailGuard on grid100. | — |
| [grid100_res16_tanh](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Unscaled identity-skip 16-layer residual MLP with bounded 5.25*tanh output on the 100-mode grid100 target. | — |
| [img_bars4_residual16_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 4-bar 8x8 Conv2d image task with nearest-upsample residual16 architecture transfer sentinel. | — |
| [model_misgan_four_mode](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8D 4-mode incomplete-data MisGAN with stochastic neural imputer and zero ppost fallback (Law 5). | — |
| [nash_unequal_width_hostile_imbalance](bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | Can one global recipe recover all 4 heteroscedastic unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}) and core covariances under >600x critic overcapacity and hostile initialization? | Consider counted status only after independent calibration and one global recipe that passes unequal-width hostile-imbalance recovery while retaining every counted pass. |
| [ring16_bigan_continuous](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) | [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Stationary 16-mode continuous MoGParticlePrior joint BiGAN (G, E, D) testing continuous generation and reconstruction. | — |
| [seq3d_bytegan_transformer_stretch](bispf.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) | [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Tier-4 compound mini-ParticleLLM 3D [B,32,16] (512D, R=22.6) zero-norm 1D-RoPE Transformer ByteGAN with int64[B,32] conditioning combining shape parity, discrete diversity, unsaturated margins, sparse revival, settling, and probe economy. | Consider counted status only after independent calibration and one unchanged global recipe passes all five interacting 3D sequence-Transformer regimes alongside every counted tier. |
| [slider_adapter_combined_stretch](bispf.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Tier-4 compound slider-adapter stress test combining 32x8x8 spatial carrier conditioning (d_c=2,048), hook LoRA adapter on a frozen backbone, finite N=64 at B=2, normless 3x3 Conv critic, and deterministic edit with residual control. | Consider counted status only after independent calibration and one unchanged global recipe passes all five interacting slider-adapter regimes alongside every counted tier. |

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v3"></a>

## aligned-laws-v3

**aligned-laws-v3 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v3.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v3 diagnostic suite pairs 14 aligned public-API falsification probes (2 retained Law 1.1 probes + 7 P1 probe repairs + 5 P2 new probes covering 100% of Schema v2 Laws 1-5 and all 13 non-overlapping sub-laws) with 8 key Forge anchors and 2 smoke prerequisites. Supplies cohort-isolated research diagnostic and NVML energy-action telemetry only; preserves four-laws-adherence-v1, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (24 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](bispf.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [grid100](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_hypercube8](bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_highd_rank_d32_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bispf.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law2_dissip_codim1_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | matches recorded run |
| [model_misgan_four_mode](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law3_obs_indep_mask_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_fiber_cond_and_bigan](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_fiber_cond_and_bigan) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](bispf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law4_realize_width_trust_kreiss](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_realize_width_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law4_cond_resbn_conv1x1_v3](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bispf.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v4"></a>

## aligned-laws-v4

**aligned-laws-v4 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v4.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v4 calibrated diagnostic suite pairs 17 non-overlapping public-API falsification probes (covering 100% of Schema v2 Laws 1-5 and all 16 decoupled sub-laws, with zero defective probes and zero cross-contaminating paired arms) with 8 key Forge anchors and 2 smoke prerequisites. Supplies cohort-isolated research diagnostic and post-NVML energy-action telemetry only; preserves aligned-laws-v3, four-laws-adherence-v1, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (27 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](bispf.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [grid100](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_hypercube8](bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_highd_rank_d32_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bispf.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law2_dissip_codim1_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | matches recorded run |
| [ddgan_gaussian_chain_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | matches recorded run |
| [model_misgan_four_mode](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law3_obs_indep_mask_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](bispf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law4_narrow_trust_kreiss](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law4_cond_resbn_conv1x1_v3](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bispf.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v5"></a>

## aligned-laws-v5

**aligned-laws-v5 — revision 1**. [View declaration](../../../configs/forge/views/aligned-laws-v5.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Aligned Laws v5 calibrated diagnostic suite updates two defective v4 items while preserving aligned-laws-v4, aligned-laws-v3, four-laws-adherence-v2, discriminator_stability, and all historical receipts byte-for-byte: (1) replaces fl_law4_cond_swap_deep_critic_v2 with fl_law4_cond_swap_deep_critic_v3 (adding a standalone critic-only 16L angular-valley arm to eliminate Law-1 valley starvation), and (2) replaces model_misgan_four_mode with model_misgan_four_mode_v2 (removing Forge's legacy prior_lr_mult=0.02 host clamp so each candidate executes its own declared prior_lr_mult). Supplies cohort-isolated research diagnostic telemetry only.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (27 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](bispf.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [grid100](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_hypercube8](bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_highd_rank_d32_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_chart_smooth_and_atomic](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic) | diagnostic | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](bispf.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law2_dissip_codim1_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_gn_vit_sprites_v3](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_gn_vit_sprites_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_deriv_smooth_vit](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | diagnostic | UNKNOWN | matches recorded run |
| [ddgan_gaussian_chain_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | matches recorded run |
| [model_misgan_four_mode_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_obs_indep_mask_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_intrinsic_d64_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_metric_orphan_d32_v3](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_orphan_d32_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_cond_fiber_tail](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_bigan_continuous_inv](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](bispf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law4_narrow_trust_kreiss](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_narrow_trust_kreiss) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_bn_conv_stability](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_swap_deep_critic_v3](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_resbn_conv1x1_v3](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law4_cond_scale_shock_and_nvfp4](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4) | diagnostic | UNKNOWN | recorded definition unavailable |
| [dcgan_performance_r256](bispf.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law5_energy_action_frontier](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bcap_convolution_images"></a>

## bcap_convolution_images

**bcap_convolution_images — revision 1**. [View declaration](../../../configs/forge/views/bcap_convolution_images.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Four source-bound image diagnostics do not qualify a new source or adopt public defaults.

<a name="cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [img_stripes2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [img_bars4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | UNKNOWN | matches recorded run |
| [img_blobs4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | diagnostic | UNKNOWN | matches recorded run |
| [img_intensity2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bispf_throughput_small"></a>

## bispf_throughput_small

**bispf_throughput_small — revision 2**. [View declaration](../../../configs/forge/views/bispf_throughput_small.json).

Separately scoped cohort. This ordinary lane retains its own required gates and execution policy; its measurements are excluded from family totals and give no parent-cohort credit.

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **0 / 0 / 0 / 0**.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-bispf_throughput_small-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [img_stripes2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [img_bars4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-bispf_throughput_small-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bispf_throughput_small-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bispf_throughput_small-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bn_dcgan_b256_diagnostic"></a>

## bn_dcgan_b256_diagnostic

**bn_dcgan_b256_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/bn_dcgan_b256_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-bn_dcgan_b256_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bn_dcgan_rgb32_b256_diagnostic](bispf.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-bn_dcgan_b256_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bn_dcgan_b256_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bn_dcgan_b256_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bytegan_stretch"></a>

## bytegan_stretch

**bytegan_stretch — revision 1**. [View declaration](../../../configs/forge/views/bytegan_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two zero-sigma 256-byte codebook stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-09ccd56831f0-bytegan_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_hypercube8](bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_bigan_dictionary](bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-bytegan_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bytegan_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-bytegan_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous"></a>

## clockfree_continuous

**clockfree_continuous — revision 6**. [View declaration](../../../configs/forge/views/clockfree_continuous.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **5 / 11 / 2 / 0**.

Calibration: **provisional**. Phase D historical calibration remains required

Additional eligibility requirements:

- Capability: named_rng
- Capability: checkpoint
- Claim learning: clockfree
- Claim shared_settings: True

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (5 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](bispf.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | required | PASS | matches recorded run |
| [ring16_acquisition_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](bispf.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | UNKNOWN | matches recorded run |
| [vector_anisotropic](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | UNKNOWN | matches recorded run |
| [vector_overlap](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | UNKNOWN | matches recorded run |
| [vector_unequal_mass_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | UNKNOWN | matches recorded run |
| [vector_spiral](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | DIAG_PASS | matches recorded run |
| [img_bars4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | UNKNOWN | matches recorded run |
| [img_intensity2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | UNKNOWN | matches recorded run |
| [img_blobs4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | UNKNOWN | matches recorded run |
| [grid100](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | UNKNOWN | matches recorded run |
| [rotated100](bispf.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | UNKNOWN | matches recorded run |
| [staggered100](bispf.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | UNKNOWN | matches recorded run |
| [grid100_14k](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-clockfree_continuous-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-coupled_player_balance"></a>

## coupled_player_balance

**coupled_player_balance — revision 1**. [View declaration](../../../configs/forge/views/coupled_player_balance.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two fixed hostile architectures and an early training horizon. Threshold calibration and cross-task transfer remain open.

<a name="cohort-cuda-09ccd56831f0-coupled_player_balance-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [two_player_balance_windows](bispf.md#cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-coupled_player_balance-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-coupled_player_balance-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-coupled_player_balance-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-cpu_step_resources"></a>

## cpu_step_resources

**cpu_step_resources — revision 1**. [View declaration](../../../configs/forge/views/cpu_step_resources.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-cpu_step_resources-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cpu_update_overhead](bispf.md#cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-cpu_step_resources-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-cpu_step_resources-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-cpu_step_resources-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-dcgan_performance"></a>

## dcgan_performance

**dcgan_performance — revision 2**. [View declaration](../../../configs/forge/views/dcgan_performance.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-dcgan_performance-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [dcgan_performance_r64](bispf.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_r256](bispf.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_b64](bispf.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_b64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_w128](bispf.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_w128) | diagnostic | DIAG_PASS | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-dcgan_performance-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-dcgan_performance-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-dcgan_performance-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-discriminator_stability"></a>

## discriminator_stability

**discriminator_stability — revision 28**. [View declaration](../../../configs/forge/views/discriminator_stability.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **17 / 28 / 3 / 0**. Held counts (measured and shown, not counted): **4 / 20 / 0 / 14**.

Calibration: **provisional**. Revision9 recipe-owned prior comparisons are provisional and require bounded calibration before scientific default adoption. Archived task declarations and gates retain their original identities.

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (21 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](bispf.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | required | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | required | FAIL | matches recorded run |
| [model_ae_gan_multimodal](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal) | required | FAIL | matches recorded run |
| [model_vae_categorical](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) | required | PASS | matches recorded run |
| [interp_sparse_arc](bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | required | FAIL | matches recorded run |
| [ring16_acquisition_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [model_vae_hard](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) | required | PASS | matches recorded run |
| [model_ae_reconstruction](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_ae_reconstruction) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](bispf.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [cap_curved_normal_dissipation](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [cap_temporal_shock_and_cold_wakeup](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [cap_pure_adversarial_rotation](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation) | stretch: frontier stretch benchmark beyond the required suite | FAIL | matches recorded run |
| [cap_cond_carrier_lockdown](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown) | required | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | required | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal) | required | UNKNOWN | recorded definition unavailable |
| [cap_3d_tensor_reshape_and_op_parity](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity) | required | UNKNOWN | recorded definition unavailable |
| [cap_3d_discrete_cond_diversity](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) | required | UNKNOWN | recorded definition unavailable |
| [cap_3d_transformer_margin_saturation](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (49 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | UNKNOWN | matches recorded run |
| [vector_anisotropic](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | UNKNOWN | matches recorded run |
| [vector_overlap](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | UNKNOWN | matches recorded run |
| [vector_unequal_mass_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | UNKNOWN | matches recorded run |
| [vector_spiral](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | DIAG_PASS | matches recorded run |
| [img_bars4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | UNKNOWN | matches recorded run |
| [img_intensity2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | UNKNOWN | matches recorded run |
| [img_blobs4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | UNKNOWN | matches recorded run |
| [grid100](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | UNKNOWN | matches recorded run |
| [rotated100](bispf.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | UNKNOWN | matches recorded run |
| [staggered100](bispf.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | UNKNOWN | matches recorded run |
| [nash_overpowered_generator_ring16](bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | required | UNKNOWN | matches recorded run |
| [nash_overpowered_critic_ring16](bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | required | UNKNOWN | matches recorded run |
| [fl_law2_pure_adversarial_codim1](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | required | UNKNOWN | matches recorded run |
| [bytegan_hypercube8](bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | required | UNKNOWN | matches recorded run |
| [interp_img_patch_shift](bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | required | UNKNOWN | matches recorded run |
| [interp_saddle_barycentric](bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | required | UNKNOWN | matches recorded run |
| [bn_dcgan_rgb32_b256_diagnostic](bispf.md#cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic) | required | UNKNOWN | matches recorded run |
| [five_word_joint_smoke_1800s](bispf.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | required | UNKNOWN | matches recorded run |
| [ddgan_gaussian_chain_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | required | UNKNOWN | matches recorded run |
| [ddgan_bimodal_chain_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2) | required | UNKNOWN | matches recorded run |
| [ae_ddgan_gaussian_chain_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | required | UNKNOWN | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | required | UNKNOWN | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | required | UNKNOWN | matches recorded run |
| [fl_law42_swap_deep_critic_16l](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | required | UNKNOWN | matches recorded run |
| [fl_law44_two_scale_stationary](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | required | UNKNOWN | matches recorded run |
| [fl_law5a_masked_obs_recovery](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery) | required | UNKNOWN | matches recorded run |
| [fl_law5b_intrinsic_subspace_d64](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64) | required | UNKNOWN | matches recorded run |
| [ae_ddgan_bimodal_chain_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [fl_law1_highd_rank_d32_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [precision_gaussian_mxfp8](bispf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | matches recorded run |
| [precision_gaussian_nvfp4](bispf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | UNKNOWN | matches recorded run |
| [fl_law2_deriv_smooth_vit](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [fl_law4_cond_swap_deep_critic_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [fl_law5_energy_action_frontier](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [cap_finite_sample_critic_memorization](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [global_minima_algebraic_net](bispf.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [global_minima_lp_polytope](bispf.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [precision_gaussian_fp32](bispf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_fp32) | diagnostic | UNKNOWN | matches recorded run |
| [grid25_convergence_efficiency](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency) | [stretch: frontier stretch benchmark beyond the required suite](../../convergence-efficiency-2026-12-05.md#grid25-stretch-targets) | UNKNOWN | matches recorded run |
| [cap_highd_cond_fiber_bank](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_3d_sparse_critic_revival](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_3d_discrete_thermal_settling](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_3d_seq_probe_efficiency](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_3d_small_strata_dispersion](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cap_3d_mixed_cond_stratum_scaling](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | UNKNOWN | matches recorded run |
| [five_word_joint_hold_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2) | required | UNKNOWN | matches recorded run |
| [grid100_14k](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_14k) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-discriminator_stability-tier-4"></a>

### Tier 4

<details>
<summary>Tier 4 assignments (14 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [fl_law3_highd_orphan_d32_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [nash_unequal_width_hostile_imbalance](bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | UNKNOWN | matches recorded run |
| [bytegan_bigan_dictionary](bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | UNKNOWN | matches recorded run |
| [grid100_mlp16_10k](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [grid100_res16_scaled_tanh_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [img_bars4_residual16_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [cgan_overlapping_classes](bispf.md#cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | matches recorded run |
| [model_misgan_four_mode](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | matches recorded run |
| [ring16_bigan_continuous](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | matches recorded run |
| [slider_adapter_combined_stretch](bispf.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [seq3d_bytegan_transformer_stretch](bispf.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-encoder_posterior_odds"></a>

## encoder_posterior_odds

**encoder_posterior_odds — revision 1**. [View declaration](../../../configs/forge/views/encoder_posterior_odds.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-encoder_posterior_odds-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_encoder_posterior_odds](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-encoder_posterior_odds-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-encoder_posterior_odds-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-encoder_posterior_odds-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-formulation_comparison"></a>

## formulation_comparison

**formulation_comparison — revision 4**. [View declaration](../../../configs/forge/views/formulation_comparison.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 1 / 0**.

Calibration: **provisional**. Host-profile transfer and full current-cohort positive/negative reference calibration remain required; no archived pass is imported.

<a name="cohort-cuda-09ccd56831f0-formulation_comparison-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](bispf.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-formulation_comparison-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | UNKNOWN | matches recorded run |
| [vector_anisotropic](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | UNKNOWN | matches recorded run |
| [vector_overlap](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | UNKNOWN | matches recorded run |
| [vector_unequal_mass_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | UNKNOWN | matches recorded run |
| [vector_spiral](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | DIAG_PASS | matches recorded run |
| [img_bars4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | UNKNOWN | matches recorded run |
| [img_intensity2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | UNKNOWN | matches recorded run |
| [img_blobs4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | UNKNOWN | matches recorded run |
| [grid100](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | UNKNOWN | matches recorded run |
| [rotated100](bispf.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | UNKNOWN | matches recorded run |
| [staggered100](bispf.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | UNKNOWN | matches recorded run |
| [img_bars4_residual16_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-formulation_comparison-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-formulation_comparison-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-four-laws-adherence-v2"></a>

## four-laws-adherence-v2

**four-laws-adherence-v2 — revision 2**. [View declaration](../../../configs/forge/views/four-laws-adherence-v2.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Four Laws Adherence v2 diagnostic suite combines 17 stationary Forge anchors (upgrading ae_ddgan_gaussian_chain_v2, grid100_mlp16_10k, ring_extension_v2, and stationary t3_iso_beyond_horizon_init, plus 2 prerequisite smoke dependencies) with 10 clean stationary public-API dynamical falsification probes targeting Laws 1-4 (replacing mid-run fl_law44_scale_shock with stationary two-scale fl_law44_two_scale_stationary). Supplies research diagnostic telemetry only; preserves four-laws-adherence-v1 and all historical v1 receipts untouched.

<a name="cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (29 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](bispf.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [grid100](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [staggered100](bispf.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_hypercube8](bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8) | diagnostic | UNKNOWN | matches recorded run |
| [bytegan_bigan_dictionary](bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | matches recorded run |
| [interp_sparse_arc](bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | diagnostic | FAIL | matches recorded run |
| [interp_saddle_barycentric](bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_aniso_unequal_modes](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_noisy_atomic_codebook_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law1_highd_rank_d32_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | UNKNOWN | matches recorded run |
| [img_bars4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | UNKNOWN | matches recorded run |
| [img_stripes2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | matches recorded run |
| [dcgan_performance_r256](bispf.md#cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law2_groupnorm_and_vit_sprites_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | diagnostic | UNKNOWN | matches recorded run |
| [t3_iso_scale_mass_8x](bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | diagnostic | FAIL | matches recorded run |
| [t3_iso_beyond_horizon_init](bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | diagnostic | FAIL | matches recorded run |
| [ring_extension_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | diagnostic | UNKNOWN | matches recorded run |
| [ae_ddgan_gaussian_chain_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law3_highd_orphan_d32_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_mlp16_10k](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | matches recorded run |
| [clockfree_audit_measurement_v1](bispf.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | matches recorded run |
| [fl_law41_trust_rare1pct_tanh](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law42_swap_deep_critic_16l](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | diagnostic | UNKNOWN | matches recorded run |
| [fl_law44_two_scale_stationary](bispf.md#cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-functional_trust_diagnostic"></a>

## functional_trust_diagnostic

**functional_trust_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/functional_trust_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-functional_trust_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [functional_trust_trajectory](bispf.md#cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-functional_trust_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-functional_trust_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-functional_trust_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-global_minima_stretch"></a>

## global_minima_stretch

**global_minima_stretch — revision 1**. [View declaration](../../../configs/forge/views/global_minima_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two global-minima stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-09ccd56831f0-global_minima_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [global_minima_algebraic_net](bispf.md#cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net) | diagnostic | UNKNOWN | matches recorded run |
| [global_minima_lp_polytope](bispf.md#cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-global_minima_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-global_minima_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-global_minima_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-grid25_energy_diagnostic"></a>

## grid25_energy_diagnostic

**grid25_energy_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/grid25_energy_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-grid25_energy_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [grid25_energy_to_quality](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-grid25_energy_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-grid25_energy_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-grid25_energy_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer"></a>

## host_profile_transfer

**host_profile_transfer — revision 7**. [View declaration](../../../configs/forge/views/host_profile_transfer.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 1 / 0**.

Calibration: **provisional**. Host-profile transfer and full current-cohort positive/negative reference calibration remain required; no archived pass is imported.

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](bispf.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | UNKNOWN | matches recorded run |
| [vector_anisotropic](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | UNKNOWN | matches recorded run |
| [vector_overlap](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | UNKNOWN | matches recorded run |
| [vector_unequal_mass_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | UNKNOWN | matches recorded run |
| [vector_spiral](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | DIAG_PASS | matches recorded run |
| [img_bars4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | UNKNOWN | matches recorded run |
| [img_intensity2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | UNKNOWN | matches recorded run |
| [img_blobs4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | UNKNOWN | matches recorded run |
| [grid100](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | UNKNOWN | matches recorded run |
| [rotated100](bispf.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | UNKNOWN | matches recorded run |
| [staggered100](bispf.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | UNKNOWN | matches recorded run |
| [img_bars4_residual16_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring_extension_v2) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-host_profile_transfer-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-matched_codebook_noise_diagnostic"></a>

## matched_codebook_noise_diagnostic

**matched_codebook_noise_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/matched_codebook_noise_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two matched observation-noise endpoints supply diagnostic evidence for this geometry, recipe and budget.

<a name="cohort-cuda-09ccd56831f0-matched_codebook_noise_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [matched_hex_codebook_noise](bispf.md#cohort-cuda-09ccd56831f0-experiment-matched_hex_codebook_noise) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-matched_codebook_noise_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-matched_codebook_noise_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-matched_codebook_noise_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-misgan-bispf-research-v1"></a>

## misgan-bispf-research-v1

**misgan-bispf-research-v1 — revision 2**. [View declaration](../../../configs/forge/views/misgan-bispf-research-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Scoped research diagnostic; no ordinary qualification or default adoption.

<a name="cohort-cuda-09ccd56831f0-misgan-bispf-research-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [model_misgan_four_mode](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-misgan-bispf-research-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-misgan-bispf-research-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-misgan-bispf-research-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-mixed_derivative_fidelity"></a>

## mixed_derivative_fidelity

**mixed_derivative_fidelity — revision 1**. [View declaration](../../../configs/forge/views/mixed_derivative_fidelity.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-mixed_derivative_fidelity-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [mixed_derivative_r1r2](bispf.md#cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-mixed_derivative_fidelity-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-mixed_derivative_fidelity-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-mixed_derivative_fidelity-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-operator_realization_diagnostic"></a>

## operator_realization_diagnostic

**operator_realization_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/operator_realization_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-operator_realization_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [operator_parity_residual_rmsnorm_v1](bispf.md#cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-operator_realization_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-operator_realization_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-operator_realization_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-paired_arc_diagnostic"></a>

## paired_arc_diagnostic

**paired_arc_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/paired_arc_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. The paired arc study measures one geometry and budget; adoption requires independent references and calibration.

<a name="cohort-cuda-09ccd56831f0-paired_arc_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [interp_paired_arc](bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_paired_arc) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-paired_arc_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-paired_arc_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-paired_arc_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-paired_scale_critic"></a>

## paired_scale_critic

**paired_scale_critic — revision 1**. [View declaration](../../../configs/forge/views/paired_scale_critic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-paired_scale_critic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_paired_scale_critic](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-paired_scale_critic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-paired_scale_critic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-paired_scale_critic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-pareto_conflict"></a>

## pareto_conflict

**pareto_conflict — revision 1**. [View declaration](../../../configs/forge/views/pareto_conflict.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-pareto_conflict-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_pareto_conflict](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_pareto_conflict) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-pareto_conflict-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-pareto_conflict-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-pareto_conflict-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-particle_interpolation_stretch"></a>

## particle_interpolation_stretch

**particle_interpolation_stretch — revision 1**. [View declaration](../../../configs/forge/views/particle_interpolation_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Three zero-sigma particle interpolation stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [interp_sparse_arc](bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc) | diagnostic | FAIL | matches recorded run |
| [interp_img_patch_shift](bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift) | diagnostic | UNKNOWN | matches recorded run |
| [interp_saddle_barycentric](bispf.md#cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-quality_coverage"></a>

## quality_coverage

**quality_coverage — revision 5**. [View declaration](../../../configs/forge/views/quality_coverage.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 0 / 0**.

Calibration: **provisional**. Phase D historical calibration remains required

<a name="cohort-cuda-09ccd56831f0-quality_coverage-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | required | FAIL | matches recorded run |
| [img_stripes2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | required | FAIL | matches recorded run |
| [zero_tanh_smoke](bispf.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-quality_coverage-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | required | UNKNOWN | matches recorded run |
| [vector_anisotropic](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_anisotropic) | required | UNKNOWN | matches recorded run |
| [vector_overlap](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_overlap) | required | UNKNOWN | matches recorded run |
| [vector_unequal_mass_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | required | UNKNOWN | matches recorded run |
| [vector_spiral](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_spiral) | required | DIAG_PASS | matches recorded run |
| [img_bars4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | required | UNKNOWN | matches recorded run |
| [img_intensity2](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_intensity2) | required | UNKNOWN | matches recorded run |
| [img_blobs4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_blobs4) | required | UNKNOWN | matches recorded run |
| [grid100](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100) | required | UNKNOWN | matches recorded run |
| [rotated100](bispf.md#cohort-cuda-09ccd56831f0-experiment-rotated100) | required | UNKNOWN | matches recorded run |
| [staggered100](bispf.md#cohort-cuda-09ccd56831f0-experiment-staggered100) | required | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-quality_coverage-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-quality_coverage-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-r4-occam-ablation-v1"></a>

## r4-occam-ablation-v1

**r4-occam-ablation-v1 — revision 2**. [View declaration](../../../configs/forge/views/r4-occam-ablation-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Fourteen surgical probes plus two prerequisite smoke tasks form a bounded single-factor knockout diagnostic view isolating irreducible Laws 1-4 mechanisms vs redundant epicycles; supplies no ordinary qualification or default-adoption credit.

<a name="cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (14 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [gaussian1d_smoke_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2) | diagnostic | FAIL | matches recorded run |
| [zero_tanh_smoke](bispf.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [ring16_acquisition_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2) | diagnostic | FAIL | matches recorded run |
| [vector_unequal_width](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_width) | diagnostic | UNKNOWN | matches recorded run |
| [vector_unequal_mass_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2) | diagnostic | UNKNOWN | matches recorded run |
| [img_bars4](bispf.md#cohort-cuda-09ccd56831f0-experiment-img_bars4) | diagnostic | UNKNOWN | matches recorded run |
| [grid100](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [ddgan_gaussian_chain_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | matches recorded run |
| [five_word_joint_smoke_1800s](bispf.md#cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_mlp16_10k](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [nash_overpowered_critic_ring16](bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | matches recorded run |
| [nash_overpowered_generator_ring16](bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | matches recorded run |
| [t3_iso_scale_mass_8x](bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | diagnostic | FAIL | matches recorded run |
| [t3_iso_beyond_horizon_init](bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | diagnostic | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-rotated_critic_diagnostic"></a>

## rotated_critic_diagnostic

**rotated_critic_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/rotated_critic_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. The experiment addresses one intervention, layer and training budget. Independent calibration and transfer are open.

<a name="cohort-cuda-09ccd56831f0-rotated_critic_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [rotated_critic_mode_recovery](bispf.md#cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-rotated_critic_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-rotated_critic_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-rotated_critic_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-sequence_3d_coverage_rev28"></a>

## sequence_3d_coverage_rev28

**sequence_3d_coverage_rev28 — revision 1**. [View declaration](../../../configs/forge/views/sequence_3d_coverage_rev28.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Focused 9-task 3D-sequence diagnostic view does not replace whole-suite discriminator_stability qualification.

<a name="cohort-cuda-09ccd56831f0-sequence_3d_coverage_rev28-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (9 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_3d_tensor_reshape_and_op_parity](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_discrete_cond_diversity](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_transformer_margin_saturation](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_sparse_critic_revival](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_discrete_thermal_settling](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_seq_probe_efficiency](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_small_strata_dispersion](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_3d_mixed_cond_stratum_scaling](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling) | diagnostic | UNKNOWN | recorded definition unavailable |
| [seq3d_bytegan_transformer_stretch](bispf.md#cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-sequence_3d_coverage_rev28-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-sequence_3d_coverage_rev28-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-sequence_3d_coverage_rev28-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-slider_coverage_rev27"></a>

## slider_coverage_rev27

**slider_coverage_rev27 — revision 1**. [View declaration](../../../configs/forge/views/slider_coverage_rev27.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Focused 7-task slider-coverage diagnostic view does not replace whole-suite discriminator_stability qualification.

<a name="cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (7 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [cap_cond_carrier_lockdown](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_fiber_bipolar_det](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_secant_and_thermal](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_highd_cond_fiber_bank](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_cond_finite_sample_memorization](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization) | diagnostic | UNKNOWN | recorded definition unavailable |
| [cap_small_batch_critic_generalization](bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization) | diagnostic | UNKNOWN | recorded definition unavailable |
| [slider_adapter_combined_stretch](bispf.md#cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch"></a>

## t3_causal_isolation_stretch

**t3_causal_isolation_stretch — revision 2**. [View declaration](../../../configs/forge/views/t3_causal_isolation_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two Theory-1-free, Theory-2-verified causal isolation stretch probes do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [t3_iso_scale_mass_8x](bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x) | diagnostic | FAIL | matches recorded run |
| [t3_iso_beyond_horizon_init](bispf.md#cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init) | diagnostic | FAIL | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t4-strange-architectures-v1"></a>

## t4-strange-architectures-v1

**t4-strange-architectures-v1 — revision 2**. [View declaration](../../../configs/forge/views/t4-strange-architectures-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (6 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](bispf.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | matches recorded run |
| [zero_tanh_smoke](bispf.md#cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [grid100](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_mlp16_10k](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_res16_tanh](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_res16_scaled_tanh_v2](bispf.md#cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch"></a>

## t4_imbalance_nash_stretch

**t4_imbalance_nash_stretch — revision 1**. [View declaration](../../../configs/forge/views/t4_imbalance_nash_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Three severe G/D capacity-imbalance and hostile non-complementary initialization stretch tasks do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [nash_overpowered_critic_ring16](bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16) | diagnostic | UNKNOWN | matches recorded run |
| [nash_overpowered_generator_ring16](bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16) | diagnostic | UNKNOWN | matches recorded run |
| [nash_unequal_width_hostile_imbalance](bispf.md#cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance) | diagnostic | UNKNOWN | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-vaegan_coverage"></a>

## vaegan_coverage

**vaegan_coverage — revision 1**. [View declaration](../../../configs/forge/views/vaegan_coverage.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two toy gates do not establish screen calibration or whole-suite adoption.

<a name="cohort-cuda-09ccd56831f0-vaegan_coverage-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [model_vae_hard](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_vae_hard) | diagnostic | PASS | matches recorded run |
| [model_vae_categorical](bispf.md#cohort-cuda-09ccd56831f0-experiment-model_vae_categorical) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-09ccd56831f0-vaegan_coverage-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-vaegan_coverage-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-vaegan_coverage-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-09ccd56831f0-experiments"></a>

## Experiment metrics and pass criteria

One evidence entry per experiment is shared by its view rows. Test-definition changes describe differences from the recorded run, independently of whether it was executed. Earlier verdicts are preserved.

<a name="cohort-cuda-09ccd56831f0-experiment-ae_ddgan_bimodal_chain_v2"></a>

### ae_ddgan_bimodal_chain_v2

**ae_ddgan_bimodal_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| final_projection_cdf | <= 0.32 |
| final_normalized_mean | <= 0.25 |
| final_covariance_eigen_min | >= 0.3 |
| final_covariance_eigen_max | <= 2.6 |
| t1_q0_projection_cdf | <= 0.75 |
| t1_q0_normalized_mean | <= 1.5 |
| t1_q0_covariance_eigen_min | >= 0.4 |
| t1_q0_covariance_eigen_max | <= 4.5 |
| t1_q1_projection_cdf | <= 0.75 |
| t1_q1_normalized_mean | <= 1.5 |
| t1_q1_covariance_eigen_min | >= 0.4 |
| t1_q1_covariance_eigen_max | <= 4.5 |
| t2_q0_projection_cdf | <= 0.28 |
| t2_q0_normalized_mean | <= 0.7 |
| t2_q0_covariance_eigen_min | >= 0.6 |
| t2_q0_covariance_eigen_max | <= 1.4 |
| t2_q1_projection_cdf | <= 0.28 |
| t2_q1_normalized_mean | <= 0.7 |
| t2_q1_covariance_eigen_min | >= 0.6 |
| t2_q1_covariance_eigen_max | <= 1.4 |
| t3_q0_projection_cdf | <= 0.22 |
| t3_q0_normalized_mean | <= 0.5 |
| t3_q0_covariance_eigen_min | >= 0.65 |
| t3_q0_covariance_eigen_max | <= 1.4 |
| t3_q1_projection_cdf | <= 0.22 |
| t3_q1_normalized_mean | <= 0.5 |
| t3_q1_covariance_eigen_min | >= 0.65 |
| t3_q1_covariance_eigen_max | <= 1.4 |
| t4_q0_projection_cdf | <= 0.12 |
| t4_q0_normalized_mean | <= 0.25 |
| t4_q0_covariance_eigen_min | >= 0.65 |
| t4_q0_covariance_eigen_max | <= 1.4 |
| t4_q1_projection_cdf | <= 0.12 |
| t4_q1_normalized_mean | <= 0.25 |
| t4_q1_covariance_eigen_min | >= 0.65 |
| t4_q1_covariance_eigen_max | <= 1.4 |
| panel_count | == 8 |
| samples_per_panel | >= 2048 |
| final_hq | >= 0.9 |
| final_mode_mass_tv | <= 0.1 |
| final_local_mean_sigma | <= 1.5 |
| final_local_covariance_min | >= 0.3 |
| final_local_covariance_max | <= 2.05 |
| paired_nmse | <= 0.1 |
| paired_worst_axis_nrmse | <= 0.25 |
| paired_shuffled_gain | >= 3 |
| paired_reverse_steps | == 4 |

At least 1 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, encoder, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 5000 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

Dependencies: ae_ddgan_gaussian_chain_v2 (gate).

[Explanation and existing training artifacts](../../axiom/axiom-v4-failure-analysis.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-ae_ddgan_gaussian_chain_v2"></a>

### ae_ddgan_gaussian_chain_v2

**ae_ddgan_gaussian_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| final_projection_cdf | <= 0.2 |
| final_normalized_mean | <= 0.45 |
| final_covariance_eigen_min | >= 0.65 |
| final_covariance_eigen_max | <= 1.4 |
| t1_q0_projection_cdf | <= 0.26 |
| t1_q0_normalized_mean | <= 0.65 |
| t1_q0_covariance_eigen_min | >= 0.4 |
| t1_q0_covariance_eigen_max | <= 1.8 |
| t1_q1_projection_cdf | <= 0.26 |
| t1_q1_normalized_mean | <= 0.65 |
| t1_q1_covariance_eigen_min | >= 0.4 |
| t1_q1_covariance_eigen_max | <= 1.8 |
| t2_q0_projection_cdf | <= 0.2 |
| t2_q0_normalized_mean | <= 0.35 |
| t2_q0_covariance_eigen_min | >= 0.6 |
| t2_q0_covariance_eigen_max | <= 1.4 |
| t2_q1_projection_cdf | <= 0.2 |
| t2_q1_normalized_mean | <= 0.35 |
| t2_q1_covariance_eigen_min | >= 0.6 |
| t2_q1_covariance_eigen_max | <= 1.4 |
| t3_q0_projection_cdf | <= 0.12 |
| t3_q0_normalized_mean | <= 0.25 |
| t3_q0_covariance_eigen_min | >= 0.65 |
| t3_q0_covariance_eigen_max | <= 1.4 |
| t3_q1_projection_cdf | <= 0.12 |
| t3_q1_normalized_mean | <= 0.25 |
| t3_q1_covariance_eigen_min | >= 0.65 |
| t3_q1_covariance_eigen_max | <= 1.4 |
| t4_q0_projection_cdf | <= 0.12 |
| t4_q0_normalized_mean | <= 0.25 |
| t4_q0_covariance_eigen_min | >= 0.65 |
| t4_q0_covariance_eigen_max | <= 1.4 |
| t4_q1_projection_cdf | <= 0.12 |
| t4_q1_normalized_mean | <= 0.25 |
| t4_q1_covariance_eigen_min | >= 0.65 |
| t4_q1_covariance_eigen_max | <= 1.4 |
| panel_count | == 8 |
| samples_per_panel | >= 2048 |
| paired_nmse | <= 0.1 |
| paired_worst_axis_nrmse | <= 0.25 |
| paired_shuffled_gain | >= 3 |
| paired_reverse_steps | == 4 |

At least 1 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, encoder, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 2500 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../../axiom/axiom-v4-failure-analysis.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-bn_dcgan_rgb32_b256_diagnostic"></a>

### bn_dcgan_rgb32_b256_diagnostic

**bn_dcgan_rgb32_b256_diagnostic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/bn_dcgan_rgb32_b256_diagnostic.json) · [Experiment page](../experiments/bn_dcgan_rgb32_b256_diagnostic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [bn_dcgan_b256_diagnostic / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-bn_dcgan_b256_diagnostic-tier-1) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| feature_fid | <= 55 |
| pixel_diversity_ratio | >= 0.7 |
| pixel_diversity_ratio | <= 1.3 |
| class_coverage | >= 0.9 |
| class_mass_tv | <= 0.25 |
| spectral_l1 | <= 0.04 |

At least 3 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary"></a>

### bytegan_bigan_dictionary

**bytegan_bigan_dictionary: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_bigan_dictionary.json) · [Experiment page](../experiments/bytegan_bigan_dictionary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [bytegan_stretch / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-bytegan_stretch-tier-1) · [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| valid_particle_fraction | == 1 |
| valid_unique_bytes | == 256 |
| rms_bit_error | <= 0.12 |
| recon_valid_exact_bytes | == 256 |
| recon_rms_bit_error | <= 0.12 |
| encoder_particle_bijection_bytes | == 256 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, encoder, prior, discriminator; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 6000 updates; timeout 900 seconds.

Current measurement: particle_cloud prior (sigma 0); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../bytegan-stretch/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8"></a>

### bytegan_hypercube8

**bytegan_hypercube8: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_hypercube8.json) · [Experiment page](../experiments/bytegan_hypercube8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [bytegan_stretch / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-bytegan_stretch-tier-1) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| valid_particle_fraction | == 1 |
| valid_unique_bytes | == 256 |
| rms_bit_error | <= 0.12 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 4000 updates; timeout 600 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../bytegan-stretch/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_cond_diversity"></a>

### cap_3d_discrete_cond_diversity

**cap_3d_discrete_cond_diversity: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_discrete_cond_diversity.json) · [Experiment page](../experiments/cap_3d_discrete_cond_diversity.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [sequence_3d_coverage_rev28 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| hc_cond_template_cos | >= 0.9 |
| hc_cond_mode_hq | >= 0.85 |
| hc_cond_z_diversity_ratio | >= 0.65 |
| hc_cond_sign_balance | >= 0.3 |
| hc_critic_slope_med | >= 0.01 |
| lc_cond_mode_hq | >= 0.85 |
| lc_cond_z_diversity_ratio | >= 0.65 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1200 updates; timeout 1200 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_3d_discrete_thermal_settling"></a>

### cap_3d_discrete_thermal_settling

**cap_3d_discrete_thermal_settling: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_discrete_thermal_settling.json) · [Experiment page](../experiments/cap_3d_discrete_thermal_settling.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [sequence_3d_coverage_rev28 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| lc_mean_err | <= 0.1 |
| lc_cov_err | <= 0.25 |
| lc_late_mean_ptp | <= 0.05 |
| lc_late_step_jitter_rms | <= 0.012 |
| mt_mean_err | <= 0.1 |
| mt_cov_err | <= 0.25 |
| mt_late_mean_ptp | <= 0.05 |
| mt_late_step_jitter_rms | <= 0.012 |
| uc_mean_err | <= 0.1 |
| uc_cov_err | <= 0.25 |
| uc_late_mean_ptp | <= 0.05 |
| uc_late_step_jitter_rms | <= 0.012 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.4); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling"></a>

### cap_3d_mixed_cond_stratum_scaling

**cap_3d_mixed_cond_stratum_scaling: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_mixed_cond_stratum_scaling.json) · [Experiment page](../experiments/cap_3d_mixed_cond_stratum_scaling.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [sequence_3d_coverage_rev28 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| high_k_cont_r2 | >= 0.75 |
| high_k_disc_cos | >= 0.85 |
| high_k_amp_ratio | >= 0.75 |
| high_k_amp_ratio | <= 1.25 |
| low_k_cont_r2 | >= 0.75 |
| low_k_disc_cos | >= 0.85 |
| high_k_late_to_early_op_ratio | <= 1.5 |
| high_k_over_low_k_op_ratio | <= 1.75 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 280 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency"></a>

### cap_3d_seq_probe_efficiency

**cap_3d_seq_probe_efficiency: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_seq_probe_efficiency.json) · [Experiment page](../experiments/cap_3d_seq_probe_efficiency.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [sequence_3d_coverage_rev28 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| a_modes | == 4 |
| a_seq_hq | >= 0.85 |
| a_mass_tv | <= 0.15 |
| b_modes | == 4 |
| b_seq_hq | >= 0.85 |
| a_penalty_grad_cos_ror | >= 0.88 |
| a_penalty_grad_norm_ratio | >= 0.5 |
| a_penalty_grad_norm_ratio | <= 2 |
| a_d_forwards_per_step | <= 8.5 |
| cliff_d_forward_ratio | <= 1.25 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 800 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_3d_small_strata_dispersion"></a>

### cap_3d_small_strata_dispersion

**cap_3d_small_strata_dispersion: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_small_strata_dispersion.json) · [Experiment page](../experiments/cap_3d_small_strata_dispersion.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [sequence_3d_coverage_rev28 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| cond_mean_cos | >= 0.9 |
| cond_amp_ratio | >= 0.8 |
| cond_amp_ratio | <= 1.2 |
| cond_z_diversity_ratio | >= 0.7 |
| cond_pairwise_div_ratio | >= 0.75 |
| cond_pairwise_div_ratio | <= 1.25 |
| cond_sign_balance | >= 0.3 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 800 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_3d_sparse_critic_revival"></a>

### cap_3d_sparse_critic_revival

**cap_3d_sparse_critic_revival: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_sparse_critic_revival.json) · [Experiment page](../experiments/cap_3d_sparse_critic_revival.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [sequence_3d_coverage_rev28 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| s01_token_peak_acc | >= 0.8 |
| s01_active_peak_height | >= 0.65 |
| s01_cond_pattern_acc | >= 0.85 |
| s01_critic_whitened_slope_med | >= 0.01 |
| pm1_token_peak_acc | >= 0.8 |
| pm1_active_peak_height | >= 0.5 |
| pm1_cond_pattern_acc | >= 0.85 |
| pm1_critic_whitened_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1400 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.2); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_3d_tensor_reshape_and_op_parity"></a>

### cap_3d_tensor_reshape_and_op_parity

**cap_3d_tensor_reshape_and_op_parity: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_tensor_reshape_and_op_parity.json) · [Experiment page](../experiments/cap_3d_tensor_reshape_and_op_parity.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [sequence_3d_coverage_rev28 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| seq3d_modes | == 16 |
| seq3d_hq | >= 0.85 |
| seq3d_sw1 | <= 0.12 |
| flat2d_modes | == 16 |
| flat2d_hq | >= 0.85 |
| flat2d_sw1 | <= 0.12 |
| sw1_abs_diff | <= 0.025 |
| critic_slope_parity_log2 | <= 0.5 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_3d_transformer_margin_saturation"></a>

### cap_3d_transformer_margin_saturation

**cap_3d_transformer_margin_saturation: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_3d_transformer_margin_saturation.json) · [Experiment page](../experiments/cap_3d_transformer_margin_saturation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [sequence_3d_coverage_rev28 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| hr_modes | == 16 |
| hr_seq_hq | >= 0.85 |
| hr_mass_tv | <= 0.15 |
| hr_margin_p95 | <= 6 |
| hr_logit_sat_frac | <= 0.15 |
| hr_whitened_slope_med | >= 0.05 |
| hr_whitened_slope_p95 | <= 8 |
| hr_logit_gauge_abs | <= 1.5 |
| ur_modes | == 16 |
| ur_seq_hq | >= 0.85 |
| ur_whitened_slope_med | >= 0.05 |
| scale_pair_margin_ratio | <= 3 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1200 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.15); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown"></a>

### cap_cond_carrier_lockdown

**cap_cond_carrier_lockdown: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_carrier_lockdown.json) · [Experiment page](../experiments/cap_cond_carrier_lockdown.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| direct_rel_delta_l2_err | <= 0.2 |
| direct_delta_cos | >= 0.96 |
| direct_min_step_scale_while_err_ge_0_50 | >= 0.5 |
| direct_critic_slope_med | >= 0.01 |
| residual_rel_delta_l2_err | <= 0.2 |
| residual_delta_cos | >= 0.96 |
| residual_critic_slope_med | >= 0.01 |

At least 5 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_cond_fiber_bipolar_det"></a>

### cap_cond_fiber_bipolar_det

**cap_cond_fiber_bipolar_det: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_fiber_bipolar_det.json) · [Experiment page](../experiments/cap_cond_fiber_bipolar_det.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| const_spurious_z_spread_ratio | <= 0.1 |
| const_orth_z_spread_ratio | <= 0.08 |
| const_rel_delta_l2_err | <= 0.25 |
| const_critic_slope_med | >= 0.01 |
| nl_spurious_z_spread_ratio | <= 0.1 |
| nl_orth_z_spread_ratio | <= 0.08 |
| nl_rel_delta_l2_err | <= 0.25 |
| nl_critic_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization"></a>

### cap_cond_finite_sample_memorization

**cap_cond_finite_sample_memorization: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_finite_sample_memorization.json) · [Experiment page](../experiments/cap_cond_finite_sample_memorization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| arm_a_feature_fid | <= 45 |
| arm_a_class_coverage | >= 0.9 |
| arm_a_nn_gen_ratio | >= 0.85 |
| arm_a_cond_color_corr | >= 0.7 |
| arm_a_critic_slope_med | >= 0.01 |
| arm_b_feature_fid | <= 55 |
| arm_b_class_coverage | >= 0.9 |
| arm_b_nn_gen_ratio | >= 0.85 |
| arm_b_r_v | <= 0.55 |
| arm_b_cond_color_corr | >= 0.65 |
| arm_b_critic_slope_med | >= 0.01 |
| arm_c_feature_fid | <= 45 |
| arm_c_pixel_diversity_ratio | >= 0.75 |
| arm_c_pixel_diversity_ratio | <= 1.25 |
| arm_c_class_coverage | >= 0.9 |
| arm_c_nn_gen_ratio | >= 0.85 |
| arm_c_r_v | <= 0.45 |
| arm_c_acc_gap | <= 0.25 |
| arm_c_cond_color_corr | >= 0.7 |
| arm_c_critic_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1600 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_cond_secant_and_thermal"></a>

### cap_cond_secant_and_thermal

**cap_cond_secant_and_thermal: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_cond_secant_and_thermal.json) · [Experiment page](../experiments/cap_cond_secant_and_thermal.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [slider_coverage_rev27 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| cond_mode_coverage_frac | == 1 |
| cond_hq_fraction | >= 0.85 |
| cond_mass_tv | <= 0.15 |
| cond_sw1 | <= 0.15 |
| cond_overshoot_frac | <= 0.05 |
| cond_max_delta_rel | <= 2 |
| cond_critic_slope_med | >= 0.01 |
| hook_mode_coverage_frac | == 1 |
| hook_hq_fraction | >= 0.8 |
| hook_mass_tv | <= 0.15 |
| hook_sw1 | <= 0.22 |
| hook_overshoot_frac | <= 0.05 |
| hook_max_delta_rel | <= 2 |
| hook_critic_slope_med | >= 0.01 |
| thermal_mean_err | <= 0.08 |
| thermal_cov_err | <= 0.2 |
| thermal_late_mean_ptp | <= 0.05 |
| thermal_late_step_jitter_rms | <= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_curved_normal_dissipation"></a>

### cap_curved_normal_dissipation

**cap_curved_normal_dissipation: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/cap_curved_normal_dissipation.json) · [Experiment page](../experiments/cap_curved_normal_dissipation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · failed cap_curved_normal_dissipation thresholds: normal_rms_tail <= 0.08, normal_harmonic_ptp <= 0.14

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_logit_gauge_abs | 0.03127 |
| critic_normal_grad_med | 0.141908 |
| critic_whitened_slope_med | 0.16295 |
| critic_whitened_slope_p99 | 0.911222 |
| eq_normal_grad_decay | 0.0682411 |
| final_min_margin | -0.00156154 |
| finite_fraction | 1 |
| manifold_coverage | 1 |
| min_margin | -0.0904227 |
| normal_harmonic_ptp | 0.140219 |
| normal_rms_tail | 0.0787682 |
| step | 1000 |
| suffix_min_margin | -0.0904227 |

[Compact metrics and receipt provenance](../technique-receipts/43aed5ebc49f4b5b9c5f08217039664c.json)

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| normal_rms_tail | <= 0.08 |
| normal_harmonic_ptp | <= 0.14 |
| manifold_coverage | >= 0.9375 |
| critic_whitened_slope_med | >= 0.005 |
| critic_whitened_slope_p99 | <= 12 |
| critic_logit_gauge_abs | <= 1.5 |
| eq_normal_grad_decay | <= 0.65 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_encoder_posterior_odds"></a>

### cap_encoder_posterior_odds

**cap_encoder_posterior_odds: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_encoder_posterior_odds.json) · [Experiment page](../experiments/cap_encoder_posterior_odds.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [encoder_posterior_odds / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-encoder_posterior_odds-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| different_rows_mean_tv | <= 0.1 |
| same_row_mean_tv | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; rng isolation = True; optimizer roles = encoder, generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); paired_latent_candidates_with_decoder_likelihood_and_encoder_routing; weights live; output noise clean.

[Explanation and existing training artifacts](../encoder-posterior-odds/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization"></a>

### cap_finite_sample_critic_memorization

**cap_finite_sample_critic_memorization: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_finite_sample_critic_memorization.json) · [Experiment page](../experiments/cap_finite_sample_critic_memorization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| arm_a_feature_fid | <= 45 |
| arm_a_class_coverage | >= 0.9 |
| arm_a_nn_gen_ratio | >= 0.85 |
| arm_b_feature_fid | <= 55 |
| arm_b_class_coverage | >= 0.9 |
| arm_b_nn_gen_ratio | >= 0.85 |
| arm_b_r_v | <= 0.55 |
| arm_c_feature_fid | <= 45 |
| arm_c_pixel_diversity_ratio | >= 0.75 |
| arm_c_pixel_diversity_ratio | <= 1.25 |
| arm_c_class_coverage | >= 0.9 |
| arm_c_nn_gen_ratio | >= 0.85 |
| arm_c_r_v | <= 0.45 |
| arm_c_acc_gap | <= 0.25 |
| arm_c_critic_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_highd_cond_fiber_bank"></a>

### cap_highd_cond_fiber_bank

**cap_highd_cond_fiber_bank: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_highd_cond_fiber_bank.json) · [Experiment page](../experiments/cap_highd_cond_fiber_bank.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| hiboth_cond_mean_nmse | <= 0.15 |
| hiboth_fiber_std_ratio_err | <= 0.25 |
| hiboth_tail_cov_eig_max | <= 1.45 |
| hiboth_tail_cov_eig_min | >= 0.55 |
| hiboth_critic_slope_med | >= 0.01 |
| hidx_cond_mean_nmse | <= 0.15 |
| hidx_fiber_std_ratio_err | <= 0.25 |
| hidx_tail_cov_eig_max | <= 1.45 |
| hidx_tail_cov_eig_min | >= 0.55 |
| hidx_critic_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_paired_scale_critic"></a>

### cap_paired_scale_critic

**cap_paired_scale_critic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_paired_scale_critic.json) · [Experiment page](../experiments/cap_paired_scale_critic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [paired_scale_critic / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-paired_scale_critic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| min_arm_median_scaled_slope | >= 0.05 |
| max_arm_p99_scaled_slope | <= 4 |
| p90_paired_log2_slope_error | <= 1 |
| max_abs_mean_logit | <= 0.5 |
| paired_mean_logit_gap | <= 0.25 |

At least 3 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 96 updates; timeout 120 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../paired-scale-critic/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_pareto_conflict"></a>

### cap_pareto_conflict

**cap_pareto_conflict: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_pareto_conflict.json) · [Experiment page](../experiments/cap_pareto_conflict.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [pareto_conflict / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-pareto_conflict-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| min_margin_fraction | >= 0.5 |
| min_finite_progress | >= 0.0001 |

At least 8 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator; exact optimizer updates = True; rng isolation = True.

Declared budget: 8 updates; timeout 60 seconds.

Current measurement: mog prior (sigma 0.025); learned_parameter_measurement; weights live; output noise not_applied_to_measurement.

[Explanation and existing training artifacts](../pareto-conflict/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation"></a>

### cap_pure_adversarial_rotation

**cap_pure_adversarial_rotation: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/cap_pure_adversarial_rotation.json) · [Experiment page](../experiments/cap_pure_adversarial_rotation.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · failed cap_pure_adversarial_rotation thresholds: live_mean_err <= 0.15, live_std_ratio_err <= 0.3

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| critic_logit_gauge_abs | 0.0107614 |
| final_min_margin | -1.55201 |
| finite_fraction | 1 |
| live_mean_err | 0.382802 |
| live_std_ratio_err | 0.05749 |
| min_margin | -1.57474 |
| rot_final_theta_err | 0.0852306 |
| rot_radius_ratio | 0.0502006 |
| rot_tail_ptp | 0.0719494 |
| step | 800 |
| suffix_min_margin | -1.57474 |

[Compact metrics and receipt provenance](../technique-receipts/73e18891e76040cbb2dace5ec3f84bc5.json)

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| live_mean_err | <= 0.15 |
| live_std_ratio_err | <= 0.3 |
| critic_logit_gauge_abs | <= 1.5 |
| rot_radius_ratio | <= 0.45 |
| rot_tail_ptp | <= 0.15 |
| rot_final_theta_err | <= 0.35 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization"></a>

### cap_small_batch_critic_generalization

**cap_small_batch_critic_generalization: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cap_small_batch_critic_generalization.json) · [Experiment page](../experiments/cap_small_batch_critic_generalization.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [slider_coverage_rev27 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| stream_b4_feature_fid | <= 45 |
| stream_b4_class_coverage | >= 0.9 |
| stream_b4_nn_gen_ratio | >= 0.85 |
| stream_b4_critic_slope_med | >= 0.01 |
| finite_b4_feature_fid | <= 45 |
| finite_b4_pixel_diversity_ratio | >= 0.75 |
| finite_b4_pixel_diversity_ratio | <= 1.25 |
| finite_b4_class_coverage | >= 0.9 |
| finite_b4_nn_gen_ratio | >= 0.85 |
| finite_b4_r_v | <= 0.45 |
| finite_b4_acc_gap | <= 0.25 |
| finite_b4_critic_slope_med | >= 0.01 |
| finite_b2_feature_fid | <= 45 |
| finite_b2_pixel_diversity_ratio | >= 0.75 |
| finite_b2_pixel_diversity_ratio | <= 1.25 |
| finite_b2_class_coverage | >= 0.9 |
| finite_b2_nn_gen_ratio | >= 0.85 |
| finite_b2_r_v | <= 0.45 |
| finite_b2_acc_gap | <= 0.25 |
| finite_b2_critic_slope_med | >= 0.01 |

At least 3 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 3200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup"></a>

### cap_temporal_shock_and_cold_wakeup

**cap_temporal_shock_and_cold_wakeup: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/cap_temporal_shock_and_cold_wakeup.json) · [Experiment page](../experiments/cap_temporal_shock_and_cold_wakeup.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · failed cap_temporal_shock_and_cold_wakeup thresholds: shock_modes == 4, shock_hq >= 0.85, shock_var_ratio_err <= 0.3, wakeup_hq >= 0.85

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| final_min_margin | -76.5018 |
| finite_fraction | 1 |
| min_margin | -87.9743 |
| shock_hq | 0.00390625 |
| shock_modes | 0 |
| shock_var_ratio_err | 23.2505 |
| step | 1000 |
| suffix_min_margin | -87.9743 |
| wakeup_excursion_ratio | 0.962411 |
| wakeup_hq | 0.743164 |
| wakeup_modes | 4 |

[Compact metrics and receipt provenance](../technique-receipts/f67496f314aa490a953b12bd3da74293.json)

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| shock_modes | == 4 |
| shock_hq | >= 0.85 |
| shock_var_ratio_err | <= 0.3 |
| wakeup_modes | == 4 |
| wakeup_hq | >= 0.85 |
| wakeup_excursion_ratio | <= 3.5 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cgan_overlapping_classes"></a>

### cgan_overlapping_classes

**cgan_overlapping_classes: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cgan_overlapping_classes.json) · [Experiment page](../experiments/cgan_overlapping_classes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| classes_covered | == 4 |
| class_mass_tv | <= 0.08 |
| mean_center_err | <= 0.12 |
| min_cov_eig_ratio | >= 0.6 |
| max_cov_eig_ratio | <= 1.5 |
| overlap_density_ratio | >= 0.55 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 3000 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1"></a>

### clockfree_audit_measurement_v1

**clockfree_audit_measurement_v1: PASS**. [Current experiment declaration](../../../configs/forge/tasks/clockfree_audit_measurement_v1.json) · [Experiment page](../experiments/clockfree_audit_measurement_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

**Recorded outcome** · declared state/horizon/cadence/restart comparisons agree; source audit bound

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| parity_comparisons | 4 |

[Compact metrics and receipt provenance](../technique-receipts/d2afdd10c0bf47aebe472a2622ab392d.json)

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

Exact state/output parity for: step_label, horizon, evaluation_cadence, restart; bound source audit required.

Declared budget: 24 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-cpu_update_overhead"></a>

### cpu_update_overhead

**cpu_update_overhead: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/cpu_update_overhead.json) · [Experiment page](../experiments/cpu_update_overhead.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [cpu_step_resources / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-cpu_step_resources-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| optimizer_cpu_ratio | <= 1 |
| dense_mm_ratio | <= 1 |
| peak_extra_bytes_per_param | <= 8.1 |
| optimizer_state_bytes_per_param | <= 8.1 |

At least 3 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator; exact optimizer updates = True.

Declared budget: 28 updates; timeout 120 seconds.

Current measurement: mog prior (sigma 0.025); learned_parameter_measurement; weights live; output noise not_applied_to_measurement.

[Explanation and existing training artifacts](../cpu-update-overhead/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-dcgan_performance_b64"></a>

### dcgan_performance_b64

**dcgan_performance_b64: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_b64.json) · [Experiment page](../experiments/dcgan_performance_b64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-f7a1657c1890cbb69c8d89f4](../records/readout-f7a1657c1890cbb69c8d89f4.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r256"></a>

### dcgan_performance_r256

**dcgan_performance_r256: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r256.json) · [Experiment page](../experiments/dcgan_performance_r256.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-f7a1657c1890cbb69c8d89f4](../records/readout-f7a1657c1890cbb69c8d89f4.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [dcgan_performance / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-dcgan_performance_r64"></a>

### dcgan_performance_r64

**dcgan_performance_r64: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r64.json) · [Experiment page](../experiments/dcgan_performance_r64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-f7a1657c1890cbb69c8d89f4](../records/readout-f7a1657c1890cbb69c8d89f4.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-dcgan_performance_w128"></a>

### dcgan_performance_w128

**dcgan_performance_w128: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_w128.json) · [Experiment page](../experiments/dcgan_performance_w128.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-f7a1657c1890cbb69c8d89f4](../records/readout-f7a1657c1890cbb69c8d89f4.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-ddgan_bimodal_chain_v2"></a>

### ddgan_bimodal_chain_v2

**ddgan_bimodal_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| final_projection_cdf | <= 0.32 |
| final_normalized_mean | <= 0.25 |
| final_covariance_eigen_min | >= 0.3 |
| final_covariance_eigen_max | <= 2.6 |
| t1_q0_projection_cdf | <= 0.75 |
| t1_q0_normalized_mean | <= 1.5 |
| t1_q0_covariance_eigen_min | >= 0.4 |
| t1_q0_covariance_eigen_max | <= 4.5 |
| t1_q1_projection_cdf | <= 0.75 |
| t1_q1_normalized_mean | <= 1.5 |
| t1_q1_covariance_eigen_min | >= 0.4 |
| t1_q1_covariance_eigen_max | <= 4.5 |
| t2_q0_projection_cdf | <= 0.28 |
| t2_q0_normalized_mean | <= 0.7 |
| t2_q0_covariance_eigen_min | >= 0.6 |
| t2_q0_covariance_eigen_max | <= 1.4 |
| t2_q1_projection_cdf | <= 0.28 |
| t2_q1_normalized_mean | <= 0.7 |
| t2_q1_covariance_eigen_min | >= 0.6 |
| t2_q1_covariance_eigen_max | <= 1.4 |
| t3_q0_projection_cdf | <= 0.22 |
| t3_q0_normalized_mean | <= 0.5 |
| t3_q0_covariance_eigen_min | >= 0.65 |
| t3_q0_covariance_eigen_max | <= 1.4 |
| t3_q1_projection_cdf | <= 0.22 |
| t3_q1_normalized_mean | <= 0.5 |
| t3_q1_covariance_eigen_min | >= 0.65 |
| t3_q1_covariance_eigen_max | <= 1.4 |
| t4_q0_projection_cdf | <= 0.12 |
| t4_q0_normalized_mean | <= 0.25 |
| t4_q0_covariance_eigen_min | >= 0.65 |
| t4_q0_covariance_eigen_max | <= 1.4 |
| t4_q1_projection_cdf | <= 0.12 |
| t4_q1_normalized_mean | <= 0.25 |
| t4_q1_covariance_eigen_min | >= 0.65 |
| t4_q1_covariance_eigen_max | <= 1.4 |
| panel_count | == 8 |
| samples_per_panel | >= 2048 |
| final_hq | >= 0.9 |
| final_mode_mass_tv | <= 0.1 |
| final_local_mean_sigma | <= 1.5 |
| final_local_covariance_min | >= 0.3 |
| final_local_covariance_max | <= 2.05 |

At least 1 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 5000 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

Dependencies: ddgan_gaussian_chain_v2 (gate).

[Explanation and existing training artifacts](../../axiom/axiom-v4-failure-analysis.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-ddgan_gaussian_chain_v2"></a>

### ddgan_gaussian_chain_v2

**ddgan_gaussian_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded conditions: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| final_projection_cdf | <= 0.12 |
| final_normalized_mean | <= 0.25 |
| final_covariance_eigen_min | >= 0.65 |
| final_covariance_eigen_max | <= 1.4 |
| t1_q0_projection_cdf | <= 0.26 |
| t1_q0_normalized_mean | <= 0.45 |
| t1_q0_covariance_eigen_min | >= 0.4 |
| t1_q0_covariance_eigen_max | <= 1.4 |
| t1_q1_projection_cdf | <= 0.26 |
| t1_q1_normalized_mean | <= 0.45 |
| t1_q1_covariance_eigen_min | >= 0.4 |
| t1_q1_covariance_eigen_max | <= 1.4 |
| t2_q0_projection_cdf | <= 0.2 |
| t2_q0_normalized_mean | <= 0.35 |
| t2_q0_covariance_eigen_min | >= 0.6 |
| t2_q0_covariance_eigen_max | <= 1.4 |
| t2_q1_projection_cdf | <= 0.2 |
| t2_q1_normalized_mean | <= 0.35 |
| t2_q1_covariance_eigen_min | >= 0.6 |
| t2_q1_covariance_eigen_max | <= 1.4 |
| t3_q0_projection_cdf | <= 0.12 |
| t3_q0_normalized_mean | <= 0.25 |
| t3_q0_covariance_eigen_min | >= 0.65 |
| t3_q0_covariance_eigen_max | <= 1.4 |
| t3_q1_projection_cdf | <= 0.12 |
| t3_q1_normalized_mean | <= 0.25 |
| t3_q1_covariance_eigen_min | >= 0.65 |
| t3_q1_covariance_eigen_max | <= 1.4 |
| t4_q0_projection_cdf | <= 0.12 |
| t4_q0_normalized_mean | <= 0.25 |
| t4_q0_covariance_eigen_min | >= 0.65 |
| t4_q0_covariance_eigen_max | <= 1.4 |
| t4_q1_projection_cdf | <= 0.12 |
| t4_q1_normalized_mean | <= 0.25 |
| t4_q1_covariance_eigen_min | >= 0.65 |
| t4_q1_covariance_eigen_max | <= 1.4 |
| panel_count | == 8 |
| samples_per_panel | >= 2048 |

At least 1 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 2500 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.25); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../../axiom/axiom-v4-failure-analysis.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-five_word_joint_hold_v2"></a>

### five_word_joint_hold_v2

**five_word_joint_hold_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_hold_v2.json) · [Experiment page](../experiments/five_word_joint_hold_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 3](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3).

Recorded conditions: particle_cloud prior (sigma 0); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 1024 |
| quality_fraction | >= 0.95 |
| modes | == 5 |
| mass_tv | <= 0.1 |
| reconstruction_exact | == 1 |
| minimum_reconstruction_token_probability | >= 0.9 |

Execution guards: finite state = True; optimizer roles = generator, encoder, prior, discriminator; mechanism exercised = True; rng isolation = True; exact optimizer updates = False.

Declared budget: 4000 updates; timeout 600 seconds.

Current measurement: particle_cloud prior (sigma 0); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

Dependencies: five_word_joint_smoke_1800s (checkpoint).

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-five_word_joint_smoke_1800s"></a>

### five_word_joint_smoke_1800s

**five_word_joint_smoke_1800s: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_smoke_1800s.json) · [Experiment page](../experiments/five_word_joint_smoke_1800s.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 1024 |
| quality_fraction | >= 0.95 |
| modes | == 5 |
| mass_tv | <= 0.1 |
| reconstruction_exact | == 1 |
| minimum_reconstruction_token_probability | >= 0.9 |

Execution guards: finite state = True; optimizer roles = generator, encoder, prior, discriminator; mechanism exercised = True; rng isolation = True; exact optimizer updates = True.

Declared budget: 20001 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../../axiom/axiom-v4-failure-analysis.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law1_aniso_unequal_modes"></a>

### fl_law1_aniso_unequal_modes

**fl_law1_aniso_unequal_modes: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_aniso_unequal_modes.json) · [Experiment page](../experiments/fl_law1_aniso_unequal_modes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| mode_recall | >= 1 |
| precision | >= 0.85 |
| mass_tv | <= 0.14 |
| min_cov_eig_ratio | >= 0.35 |
| max_cov_eig_ratio | <= 2.2 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1500 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law1_chart_smooth_and_atomic"></a>

### fl_law1_chart_smooth_and_atomic

**fl_law1_chart_smooth_and_atomic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_chart_smooth_and_atomic.json) · [Experiment page](../experiments/fl_law1_chart_smooth_and_atomic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| endpoint_hq | >= 0.85 |
| interp_hq | >= 0.8 |
| interp_arc_bins | >= 22 |
| midpoint_novelty | >= 0.2 |
| saddle_bary_hq | >= 0.72 |
| noisy_atom_recall | >= 0.94 |
| noisy_mass_tv | <= 0.14 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 900 updates; timeout 600 seconds.

Current measurement: particle_cloud prior (sigma 0); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law1_highd_rank_d32_v2"></a>

### fl_law1_highd_rank_d32_v2

**fl_law1_highd_rank_d32_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_highd_rank_d32_v2.json) · [Experiment page](../experiments/fl_law1_highd_rank_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 5 |
| core_eig_min | >= 0.25 |
| precision | >= 0.85 |
| mass_tv | <= 0.14 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1400 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law1_noisy_atomic_codebook_v2"></a>

### fl_law1_noisy_atomic_codebook_v2

**fl_law1_noisy_atomic_codebook_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_noisy_atomic_codebook_v2.json) · [Experiment page](../experiments/fl_law1_noisy_atomic_codebook_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.01); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| atom_recall | >= 0.96 |
| mass_tv | <= 0.15 |
| rms_nearest_dist | <= 0.08 |
| outlier_rate | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.01); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_gn_vit_sprites_v3"></a>

### fl_law2_deriv_gn_vit_sprites_v3

**fl_law2_deriv_gn_vit_sprites_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_deriv_gn_vit_sprites_v3.json) · [Experiment page](../experiments/fl_law2_deriv_gn_vit_sprites_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| critic_grad_finite | == 1 |
| critic_whitened_slope_p99 | <= 4 |
| critic_whitened_slope_med | >= 0.001 |
| critic_logit_gauge_abs | <= 1 |
| mode_coverage | >= 1 |
| sprite_hq | >= 0.85 |
| template_rmse | <= 0.12 |
| mass_tv | <= 0.14 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law2_deriv_smooth_vit"></a>

### fl_law2_deriv_smooth_vit

**fl_law2_deriv_smooth_vit: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_deriv_smooth_vit.json) · [Experiment page](../experiments/fl_law2_deriv_smooth_vit.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| critic_grad_finite | == 1 |
| critic_whitened_slope_p99 | <= 4 |
| critic_whitened_slope_med | >= 0.001 |
| critic_logit_gauge_abs | <= 1 |
| penalty_grad_cos_ror | >= 0.9 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 600 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law2_dissip_codim1_v2"></a>

### fl_law2_dissip_codim1_v2

**fl_law2_dissip_codim1_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_dissip_codim1_v2.json) · [Experiment page](../experiments/fl_law2_dissip_codim1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| normal_rms_tail | <= 0.06 |
| normal_harmonic_ptp | <= 0.1 |
| critic_whitened_slope_p99 | <= 4 |
| critic_whitened_slope_med | >= 0.001 |
| critic_logit_gauge_abs | <= 1 |
| manifold_mae | <= 0.06 |
| manifold_coverage | >= 0.9375 |
| angular_tv | <= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law2_groupnorm_and_vit_sprites_v2"></a>

### fl_law2_groupnorm_and_vit_sprites_v2

**fl_law2_groupnorm_and_vit_sprites_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_groupnorm_and_vit_sprites_v2.json) · [Experiment page](../experiments/fl_law2_groupnorm_and_vit_sprites_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| critic_grad_finite | == 1 |
| mode_coverage | >= 1 |
| sprite_hq | >= 0.85 |
| template_rmse | <= 0.12 |
| mass_tv | <= 0.14 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 1500 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law2_pure_adversarial_codim1"></a>

### fl_law2_pure_adversarial_codim1

**fl_law2_pure_adversarial_codim1: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_pure_adversarial_codim1.json) · [Experiment page](../experiments/fl_law2_pure_adversarial_codim1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| normal_orbit_r_tail | <= 0.06 |
| normal_orbit_ptp | <= 0.12 |
| manifold_mae | <= 0.06 |
| manifold_coverage | >= 0.9375 |
| angular_tv | <= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law3_bigan_continuous_inv"></a>

### fl_law3_bigan_continuous_inv

**fl_law3_bigan_continuous_inv: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_bigan_continuous_inv.json) · [Experiment page](../experiments/fl_law3_bigan_continuous_inv.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| bigan_modes | == 4 |
| bigan_hq | >= 0.88 |
| bigan_recon_rmse | <= 0.12 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law3_cond_fiber_tail"></a>

### fl_law3_cond_fiber_tail

**fl_law3_cond_fiber_tail: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_cond_fiber_tail.json) · [Experiment page](../experiments/fl_law3_cond_fiber_tail.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| cond_tail_mean_err | <= 0.45 |
| cond_tail_eig_min | >= 0.55 |
| cond_tail_eig_max | <= 1.55 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law3_fiber_cond_and_bigan"></a>

### fl_law3_fiber_cond_and_bigan

**fl_law3_fiber_cond_and_bigan: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_fiber_cond_and_bigan.json) · [Experiment page](../experiments/fl_law3_fiber_cond_and_bigan.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| cond_tail_mean_err | <= 0.45 |
| cond_tail_eig_min | >= 0.55 |
| cond_tail_eig_max | <= 1.55 |
| bigan_modes | == 4 |
| bigan_hq | >= 0.88 |
| bigan_recon_rmse | <= 0.12 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law3_highd_orphan_d32_v2"></a>

### fl_law3_highd_orphan_d32_v2

**fl_law3_highd_orphan_d32_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_highd_orphan_d32_v2.json) · [Experiment page](../experiments/fl_law3_highd_orphan_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 5 |
| orphan_recall | >= 0.5 |
| precision | >= 0.85 |
| mass_tv | <= 0.14 |
| canon_plane_eig_min | >= 0.25 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_intrinsic_d64_v2"></a>

### fl_law3_metric_intrinsic_d64_v2

**fl_law3_metric_intrinsic_d64_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_metric_intrinsic_d64_v2.json) · [Experiment page](../experiments/fl_law3_metric_intrinsic_d64_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 5 |
| orphan_recall | >= 0.5 |
| intrinsic_hq | >= 0.85 |
| intrinsic_core_eig_min | >= 0.3 |
| mass_tv | <= 0.14 |
| nuisance_rms_ratio | >= 0.6 |
| nuisance_rms_ratio | <= 1.5 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law3_metric_orphan_d32_v3"></a>

### fl_law3_metric_orphan_d32_v3

**fl_law3_metric_orphan_d32_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_metric_orphan_d32_v3.json) · [Experiment page](../experiments/fl_law3_metric_orphan_d32_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 5 |
| orphan_recall | >= 0.5 |
| precision | >= 0.85 |
| mass_tv | <= 0.14 |
| core_scale_ratio_err | <= 0.45 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law3_obs_indep_mask_v2"></a>

### fl_law3_obs_indep_mask_v2

**fl_law3_obs_indep_mask_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_obs_indep_mask_v2.json) · [Experiment page](../experiments/fl_law3_obs_indep_mask_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 4 |
| hq | >= 0.85 |
| mass_tv | <= 0.14 |
| off_plane_rms | <= 0.08 |
| var_ratio_err | <= 0.2 |
| center_shrinkage_err | <= 0.12 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law41_trust_rare1pct_tanh"></a>

### fl_law41_trust_rare1pct_tanh

**fl_law41_trust_rare1pct_tanh: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law41_trust_rare1pct_tanh.json) · [Experiment page](../experiments/fl_law41_trust_rare1pct_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 5 |
| rare_mode_recall | >= 0.45 |
| precision | >= 0.85 |
| mass_tv | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law42_deep_resbn_and_conv1x1_v2"></a>

### fl_law42_deep_resbn_and_conv1x1_v2

**fl_law42_deep_resbn_and_conv1x1_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_deep_resbn_and_conv1x1_v2.json) · [Experiment page](../experiments/fl_law42_deep_resbn_and_conv1x1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| sw1 | <= 0.1 |
| var_ratio_err | <= 0.25 |
| conv1x1_sw1 | <= 0.1 |
| conv1x1_sw1_abs_diff | <= 0.015 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 500 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law42_swap_deep_critic_16l"></a>

### fl_law42_swap_deep_critic_16l

**fl_law42_swap_deep_critic_16l: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_swap_deep_critic_16l.json) · [Experiment page](../experiments/fl_law42_swap_deep_critic_16l.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 8 |
| hq | >= 0.85 |
| mass_tv | <= 0.12 |
| valley_fraction | <= 0.05 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law44_two_scale_stationary"></a>

### fl_law44_two_scale_stationary

**fl_law44_two_scale_stationary: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law44_two_scale_stationary.json) · [Experiment page](../experiments/fl_law44_two_scale_stationary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1).

Recorded conditions: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| low_modes | == 4 |
| low_hq | >= 0.85 |
| low_sw1 | <= 0.25 |
| low_mass_tv | <= 0.15 |
| high_modes | == 4 |
| high_hq | >= 0.85 |
| high_sw1 | <= 0.25 |
| high_mass_tv | <= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law4_bn_conv_stability"></a>

### fl_law4_bn_conv_stability

**fl_law4_bn_conv_stability: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_bn_conv_stability.json) · [Experiment page](../experiments/fl_law4_bn_conv_stability.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| bn_conv_modes | == 4 |
| bn_conv_hq | >= 0.85 |
| bn_conv_mass_tv | <= 0.14 |
| bn_conv_margin_in_band | == 1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_resbn_conv1x1_v3"></a>

### fl_law4_cond_resbn_conv1x1_v3

**fl_law4_cond_resbn_conv1x1_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_resbn_conv1x1_v3.json) · [Experiment page](../experiments/fl_law4_cond_resbn_conv1x1_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| sw1 | <= 0.1 |
| var_ratio_err | <= 0.25 |
| conv1x1_sw1 | <= 0.1 |
| conv1x1_sw1_abs_diff | <= 0.015 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 500 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_scale_shock_and_nvfp4"></a>

### fl_law4_cond_scale_shock_and_nvfp4

**fl_law4_cond_scale_shock_and_nvfp4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_scale_shock_and_nvfp4.json) · [Experiment page](../experiments/fl_law4_cond_scale_shock_and_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| low_scale_modes | == 4 |
| low_scale_hq | >= 0.85 |
| high_scale_modes | == 4 |
| high_scale_hq | >= 0.85 |
| scale_sw1_parity | <= 0.08 |
| nvfp4_ks | <= 0.08 |
| nvfp4_std_ratio | >= 0.85 |
| nvfp4_std_ratio | <= 1.2 |
| nvfp4_mean_err | <= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v2"></a>

### fl_law4_cond_swap_deep_critic_v2

**fl_law4_cond_swap_deep_critic_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v2.json) · [Experiment page](../experiments/fl_law4_cond_swap_deep_critic_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 8 |
| hq | >= 0.85 |
| mass_tv | <= 0.12 |
| valley_fraction | <= 0.05 |
| peak_critic_valley_auc | >= 0.85 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law4_cond_swap_deep_critic_v3"></a>

### fl_law4_cond_swap_deep_critic_v3

**fl_law4_cond_swap_deep_critic_v3: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_cond_swap_deep_critic_v3.json) · [Experiment page](../experiments/fl_law4_cond_swap_deep_critic_v3.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 8 |
| hq | >= 0.9 |
| mass_tv | <= 0.12 |
| valley_fraction | <= 0.05 |
| valley_arm_critic_auc | >= 0.85 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law4_narrow_trust_kreiss"></a>

### fl_law4_narrow_trust_kreiss

**fl_law4_narrow_trust_kreiss: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_narrow_trust_kreiss.json) · [Experiment page](../experiments/fl_law4_narrow_trust_kreiss.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| narrow_modes | == 5 |
| narrow_rare_recall | >= 0.45 |
| narrow_mass_tv | <= 0.12 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law4_realize_width_trust_kreiss"></a>

### fl_law4_realize_width_trust_kreiss

**fl_law4_realize_width_trust_kreiss: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law4_realize_width_trust_kreiss.json) · [Experiment page](../experiments/fl_law4_realize_width_trust_kreiss.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| narrow_modes | == 5 |
| narrow_rare_recall | >= 0.45 |
| narrow_mass_tv | <= 0.12 |
| bn_conv_modes | == 4 |
| bn_conv_hq | >= 0.85 |
| bn_conv_mass_tv | <= 0.14 |
| bn_conv_margin_in_band | == 1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law5_energy_action_frontier"></a>

### fl_law5_energy_action_frontier

**fl_law5_energy_action_frontier: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5_energy_action_frontier.json) · [Experiment page](../experiments/fl_law5_energy_action_frontier.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 25 |
| hq | >= 0.9 |
| mass_tv | <= 0.12 |
| first_pass_step_fraction | <= 0.6 |
| conv_opt_state_bytes_per_param | <= 8 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law5a_masked_obs_recovery"></a>

### fl_law5a_masked_obs_recovery

**fl_law5a_masked_obs_recovery: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5a_masked_obs_recovery.json) · [Experiment page](../experiments/fl_law5a_masked_obs_recovery.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 4 |
| hq | >= 0.85 |
| mass_tv | <= 0.14 |
| off_plane_rms | <= 0.08 |
| var_ratio_err | <= 0.25 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1200 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-fl_law5b_intrinsic_subspace_d64"></a>

### fl_law5b_intrinsic_subspace_d64

**fl_law5b_intrinsic_subspace_d64: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law5b_intrinsic_subspace_d64.json) · [Experiment page](../experiments/fl_law5b_intrinsic_subspace_d64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 4 |
| intrinsic_hq | >= 0.85 |
| mass_tv | <= 0.14 |
| intrinsic_sw1 | <= 0.2 |
| nuisance_rms_ratio | >= 0.5 |
| nuisance_rms_ratio | <= 1.6 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-functional_trust_trajectory"></a>

### functional_trust_trajectory

**functional_trust_trajectory: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/functional_trust_trajectory.json) · [Experiment page](../experiments/functional_trust_trajectory.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [functional_trust_diagnostic / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-functional_trust_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| peak_impulse_gain | <= 2 |
| horizon_impulse_gain | <= 1.5 |
| peak_realized_rms | <= 0.5 |
| peak_realized_over_jvp | <= 2 |
| min_player_peak_motion | >= 1e-06 |

At least 1 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 10 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.08); fixed_initial_prior_and_target_feature_panels; weights live; output noise clean.

[Explanation and existing training artifacts](../functional-trust/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-gaussian1d_smoke_v2"></a>

### gaussian1d_smoke_v2

**gaussian1d_smoke_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/gaussian1d_smoke_v2.json) · [Experiment page](../experiments/gaussian1d_smoke_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · recomputed complete live curve and terminal suffix

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.13709 | <= 0.05 | FAIL |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.165675 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 0.808989 | <= 1.2 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/ccd9817757364b389bbc134c5cc8a6ca.json)

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 4096 |
| finite_fraction | == 1 |
| mean_error_sigma | <= 0.2 |
| std_ratio | >= 0.8 |
| std_ratio | <= 1.2 |
| cdf_ks | <= 0.05 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; mechanism exercised = True; exact optimizer updates = True; optimizer roles = generator, discriminator, prior.

Declared budget: 1000 updates; timeout 180 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-global_minima_algebraic_net"></a>

### global_minima_algebraic_net

**global_minima_algebraic_net: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/global_minima_algebraic_net.json) · [Experiment page](../experiments/global_minima_algebraic_net.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-global_minima_stretch-tier-1).

Recorded conditions: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| algebraic_rms_err | <= 0.06 |
| algebraic_p99_err | <= 0.18 |
| input_mean_err | <= 0.12 |
| input_cov_err | <= 0.25 |
| input_sw1 | <= 0.12 |
| quadrant_mass_tv | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 3000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-global_minima_lp_polytope"></a>

### global_minima_lp_polytope

**global_minima_lp_polytope: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/global_minima_lp_polytope.json) · [Experiment page](../experiments/global_minima_lp_polytope.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [global_minima_stretch / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-global_minima_stretch-tier-1).

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| cost_norm_rms_err | <= 0.08 |
| cost_angle_ks | <= 0.08 |
| lp_feas_violation_mean | <= 0.04 |
| lp_feas_violation_p95 | <= 0.12 |
| lp_abs_opt_gap_mean | <= 0.06 |
| lp_vertex_rms_err | <= 0.15 |
| vertices_covered | == 6 |
| vertex_mass_tv | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 3000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-grid100"></a>

### grid100

**grid100: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100.json) · [Experiment page](../experiments/grid100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 7000 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-grid100_14k"></a>

### grid100_14k

**grid100_14k: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_14k.json) · [Experiment page](../experiments/grid100_14k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 14000 updates; timeout 7200 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Dependencies: grid100 (checkpoint), clockfree_audit_measurement_v1 (gate).

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-grid100_mlp16_10k"></a>

### grid100_mlp16_10k

**grid100_mlp16_10k: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_mlp16_10k.json) · [Experiment page](../experiments/grid100_mlp16_10k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 10000 updates; timeout 5400 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Dependencies: grid100 (gate).

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-grid100_res16_scaled_tanh_v2"></a>

### grid100_res16_scaled_tanh_v2

**grid100_res16_scaled_tanh_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_scaled_tanh_v2.json) · [Experiment page](../experiments/grid100_res16_scaled_tanh_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [t4-strange-architectures-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 7000 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Dependencies: grid100 (gate).

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-grid100_res16_tanh"></a>

### grid100_res16_tanh

**grid100_res16_tanh: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_tanh.json) · [Experiment page](../experiments/grid100_res16_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 7000 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Dependencies: grid100 (gate).

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-grid25_convergence_efficiency"></a>

### grid25_convergence_efficiency

**grid25_convergence_efficiency: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid25_convergence_efficiency.json) · [Experiment page](../experiments/grid25_convergence_efficiency.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sustained_quality | == 1 |
| gross_joules_to_quality | <= 6000 |
| confirmation_step | <= 250 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 240 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-grid25_energy_to_quality"></a>

### grid25_energy_to_quality

**grid25_energy_to_quality: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid25_energy_to_quality.json) · [Experiment page](../experiments/grid25_energy_to_quality.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [grid25_energy_diagnostic / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-grid25_energy_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sustained_quality | == 1 |
| gross_joules_to_quality | <= 6000 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 240 seconds.

Current measurement: mog prior (sigma 0.05); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../grid25-energy/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-img_bars4"></a>

### img_bars4

**img_bars4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4.json) · [Experiment page](../experiments/img_bars4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [bispf_throughput_small / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-bispf_throughput_small-tier-1) · [clockfree_continuous / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 4 |
| hq | >= 0.9 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 600 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-img_bars4_residual16_v2"></a>

### img_bars4_residual16_v2

**img_bars4_residual16_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4_residual16_v2.json) · [Experiment page](../experiments/img_bars4_residual16_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [formulation_comparison / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 4 |
| hq | >= 0.9 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 600 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-img_blobs4"></a>

### img_blobs4

**img_blobs4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_blobs4.json) · [Experiment page](../experiments/img_blobs4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 4 |
| hq | >= 0.9 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 600 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-img_intensity2"></a>

### img_intensity2

**img_intensity2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_intensity2.json) · [Experiment page](../experiments/img_intensity2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [bcap_convolution_images / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 2 |
| hq | >= 0.9 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 600 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-img_stripes2"></a>

### img_stripes2

**img_stripes2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_stripes2.json) · [Experiment page](../experiments/img_stripes2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

**Recorded outcome** · recomputed complete live curve and terminal suffix

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-bcap_convolution_images-tier-1) · [bispf_throughput_small / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-bispf_throughput_small-tier-1) · [clockfree_continuous / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 2 | >= 2 | PASS |

Recorded terminal passing observations: **6**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/1e3a38a107e0494095333fae436bb7d3.json)

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 2 |
| hq | >= 0.9 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 600 updates; timeout 1800 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-interp_img_patch_shift"></a>

### interp_img_patch_shift

**interp_img_patch_shift: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/interp_img_patch_shift.json) · [Experiment page](../experiments/interp_img_patch_shift.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [particle_interpolation_stretch / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| endpoint_rmse | <= 0.09 |
| interp_rmse | <= 0.1 |
| interp_peak | >= 0.78 |
| quadrant_coverage | == 4 |
| midpoint_novelty | >= 0.18 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../particle-interpolation-stretch/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-interp_paired_arc"></a>

### interp_paired_arc

**interp_paired_arc: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/interp_paired_arc.json) · [Experiment page](../experiments/interp_paired_arc.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [paired_arc_diagnostic / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-paired_arc_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| endpoint_hq | >= 0.85 |
| endpoint_bins | >= 10 |
| wide_pair_count | >= 24 |
| max_paired_position_error | <= 0.16 |
| max_paired_step_error | <= 0.16 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 900 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_and_paired_latent_paths_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../paired-arc/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-interp_saddle_barycentric"></a>

### interp_saddle_barycentric

**interp_saddle_barycentric: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/interp_saddle_barycentric.json) · [Experiment page](../experiments/interp_saddle_barycentric.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1).

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| endpoint_surface_mae | <= 0.08 |
| barycenter_surface_mae | <= 0.09 |
| barycenter_hq | >= 0.72 |
| xy_bins_covered | >= 12 |
| barycenter_novelty | >= 0.18 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../particle-interpolation-stretch/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-interp_sparse_arc"></a>

### interp_sparse_arc

**interp_sparse_arc: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/interp_sparse_arc.json) · [Experiment page](../experiments/interp_sparse_arc.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · failed interp_sparse_arc thresholds: endpoint_hq >= 0.85, interp_hq >= 0.8, interp_arc_bins >= 22

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| all_pairs_interp_hq | 0.383333 |
| edge_count | 31 |
| endpoint_arc_bins | 11 |
| endpoint_hq | 0.6875 |
| final_min_margin | -0.556452 |
| finite_fraction | 1 |
| interp_arc_bins | 24 |
| interp_hq | 0.354839 |
| interp_mean_dist | 0.198141 |
| midpoint_novelty | 0.518173 |
| min_margin | -0.677419 |
| output_knn_interp_hq | 0.481481 |
| step | 900 |
| suffix_min_margin | -0.677419 |

[Compact metrics and receipt provenance](../technique-receipts/973c6c2a16214b3089e4ab301c4b93a4.json)

Recorded conditions: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| endpoint_hq | >= 0.85 |
| interp_hq | >= 0.8 |
| interp_arc_bins | >= 22 |
| midpoint_novelty | >= 0.2 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 900 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); enumerated_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../particle-interpolation-stretch/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-matched_hex_codebook_noise"></a>

### matched_hex_codebook_noise

**matched_hex_codebook_noise: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/matched_hex_codebook_noise.json) · [Experiment page](../experiments/matched_hex_codebook_noise.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [matched_codebook_noise_diagnostic / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-matched_codebook_noise_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| min_finite_fraction | == 1 |
| shared_atom_recall | >= 0.96 |
| max_mass_tv | <= 0.15 |
| cross_endpoint_mass_tv | <= 0.1 |
| max_rms_nearest_dist | <= 0.08 |
| max_outlier_rate | <= 0.1 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 1200 seconds.

Current measurement: mog prior (sigma 0.01); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../matched-codebook-noise/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-mixed_derivative_r1r2"></a>

### mixed_derivative_r1r2

**mixed_derivative_r1r2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/mixed_derivative_r1r2.json) · [Experiment page](../experiments/mixed_derivative_r1r2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [mixed_derivative_fidelity / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-mixed_derivative_fidelity-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| gradient_cosine | >= 0.999 |
| gradient_norm_ratio | >= 0.99 |
| gradient_norm_ratio | <= 1.01 |
| relative_gradient_error | <= 0.005 |

At least 3 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 32 updates; timeout 180 seconds.

Current measurement: mog prior (sigma 0.05); training_update_measurement; weights live; output noise not_applied_to_measurement.

[Explanation and existing training artifacts](../mixed-derivative-fidelity/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-model_ae_gan_multimodal"></a>

### model_ae_gan_multimodal

**model_ae_gan_multimodal: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/model_ae_gan_multimodal.json) · [Experiment page](../experiments/model_ae_gan_multimodal.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · recomputed complete live curve and terminal suffix

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_center_rms_sigma | 0.91461 | <= 1 | PASS |
| component_max_eigen_ratio | 1.48508 | <= 4 | PASS |
| component_min_eigen_ratio | 0.132902 | >= 0.1 | PASS |
| mass_tv | 0.0842285 | <= 0.15 | PASS |
| modes | 4 | >= 4 | PASS |
| precision | 0.946289 | >= 0.9 | PASS |
| reconstruction_mode_agreement | 0.999023 | >= 0.98 | PASS |
| reconstruction_mse | 0.00847977 | <= 0.025 | PASS |

Recorded terminal passing observations: **1**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/d7efccc787d74199843a47c62a84635d.json)

Recorded conditions: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| reconstruction_mse | <= 0.025 |
| reconstruction_mode_agreement | >= 0.98 |
| modes | >= 4 |
| precision | >= 0.9 |
| mass_tv | <= 0.15 |
| component_min_eigen_ratio | >= 0.1 |
| component_max_eigen_ratio | <= 4 |
| component_center_rms_sigma | <= 1 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, encoder, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../api-model-toys/ae.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-model_ae_reconstruction"></a>

### model_ae_reconstruction

**model_ae_reconstruction: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_ae_reconstruction.json) · [Experiment page](../experiments/model_ae_reconstruction.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

**Recorded outcome** · recomputed complete live curve and terminal suffix

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| reconstruction_mode_agreement | 1 | >= 0.98 | PASS |
| reconstruction_mse | 0.00577558 | <= 0.025 | PASS |

Recorded terminal passing observations: **24**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/be0fc84bc78443a98e32c58e17dad206.json)

Recorded conditions: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| reconstruction_mse | <= 0.025 |
| reconstruction_mode_agreement | >= 0.98 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, encoder, prior; exact optimizer updates = True; mechanism exercised = False.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../api-model-toys/ae.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode"></a>

### model_misgan_four_mode

**model_misgan_four_mode: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_misgan_four_mode.json) · [Experiment page](../experiments/model_misgan_four_mode.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [misgan-bispf-research-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-misgan-bispf-research-v1-tier-1).

Recorded conditions: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 4 |
| hq | >= 0.9 |
| mass_tv | <= 0.1 |
| off_plane | <= 0.04 |
| mask_tv | <= 0.05 |
| imputer_observed_error | <= 1e-06 |
| imputer_accuracy | >= 0.94 |
| ambiguous_hq | >= 0.9 |
| ambiguous_mass_tv | <= 0.12 |
| ambiguous_query_coverage | >= 0.9 |
| ambiguous_std_ratio | >= 0.7 |
| ambiguous_std_ratio | <= 1.3 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../misgan-bispf/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-model_misgan_four_mode_v2"></a>

### model_misgan_four_mode_v2

**model_misgan_four_mode_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_misgan_four_mode_v2.json) · [Experiment page](../experiments/model_misgan_four_mode_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 4 |
| hq | >= 0.9 |
| mass_tv | <= 0.1 |
| off_plane | <= 0.04 |
| mask_tv | <= 0.05 |
| imputer_observed_error | <= 1e-06 |
| imputer_accuracy | >= 0.94 |
| ambiguous_hq | >= 0.9 |
| ambiguous_mass_tv | <= 0.12 |
| ambiguous_query_coverage | >= 0.9 |
| ambiguous_std_ratio | >= 0.7 |
| ambiguous_std_ratio | <= 1.3 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-model_vae_categorical"></a>

### model_vae_categorical

**model_vae_categorical: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_categorical.json) · [Experiment page](../experiments/model_vae_categorical.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

**Recorded outcome** · recomputed complete live curve and terminal suffix

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 0.999756 | >= 0.85 | PASS |
| decoder_mean_mass_tv | 0.0554199 | <= 0.15 | PASS |
| decoder_mean_modes | 2 | >= 2 | PASS |
| elbo_identity_error | 8.88178e-16 | <= 0.0001 | PASS |
| kl_identity_error | 5.81188e-07 | <= 1e-05 | PASS |
| likelihood_hq | 0.994141 | >= 0.85 | PASS |
| likelihood_mass_tv | 0.0610352 | <= 0.15 | PASS |
| likelihood_modes | 2 | >= 2 | PASS |
| posterior_mutual_information | 0.688927 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0033 | <= 1.2 | PASS |
| reconstruction_mse | 0.00866378 | <= 0.05 | PASS |
| shuffle_reconstruction_ratio | 254.279 | >= 5 | PASS |

Recorded terminal passing observations: **8**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/d9d3737bdb564115bba6c6922719f646.json)

Recorded conditions: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| reconstruction_mse | <= 0.05 |
| shuffle_reconstruction_ratio | >= 5 |
| posterior_mutual_information | >= 0.3 |
| posterior_noise_variance_ratio | >= 0.8 |
| posterior_noise_variance_ratio | <= 1.2 |
| kl_identity_error | <= 1e-05 |
| elbo_identity_error | <= 0.0001 |
| decoder_mean_hq | >= 0.85 |
| decoder_mean_mass_tv | <= 0.15 |
| decoder_mean_modes | >= 2 |
| likelihood_hq | >= 0.85 |
| likelihood_mass_tv | <= 0.15 |
| likelihood_modes | >= 2 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = encoder, generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../api-model-toys/vae.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-model_vae_hard"></a>

### model_vae_hard

**model_vae_hard: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_hard.json) · [Experiment page](../experiments/model_vae_hard.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

**Recorded outcome** · recomputed complete live curve and terminal suffix

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 1 | >= 0.85 | PASS |
| decoder_mean_mass_tv | 0.00366211 | <= 0.15 | PASS |
| decoder_mean_modes | 2 | >= 2 | PASS |
| elbo_identity_error | 0 | <= 0.0001 | PASS |
| kl_identity_error | 7.61862e-09 | <= 1e-05 | PASS |
| likelihood_hq | 0.999023 | >= 0.85 | PASS |
| likelihood_mass_tv | 0.00390625 | <= 0.15 | PASS |
| likelihood_modes | 2 | >= 2 | PASS |
| posterior_mutual_information | 2.20404 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0009 | <= 1.2 | PASS |
| reconstruction_mse | 0.00224542 | <= 0.05 | PASS |
| shuffle_reconstruction_ratio | 1001.74 | >= 5 | PASS |

Recorded terminal passing observations: **13**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/667e941503b247cf80450ab827f27228.json)

Recorded conditions: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| reconstruction_mse | <= 0.05 |
| shuffle_reconstruction_ratio | >= 5 |
| posterior_mutual_information | >= 0.3 |
| posterior_noise_variance_ratio | >= 0.8 |
| posterior_noise_variance_ratio | <= 1.2 |
| kl_identity_error | <= 1e-05 |
| elbo_identity_error | <= 0.0001 |
| decoder_mean_hq | >= 0.85 |
| decoder_mean_mass_tv | <= 0.15 |
| decoder_mean_modes | >= 2 |
| likelihood_hq | >= 0.85 |
| likelihood_mass_tv | <= 0.15 |
| likelihood_modes | >= 2 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = encoder, generator, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1200 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); task_model_kernel_and_posterior_without_serving_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../api-model-toys/vae.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-nash_overpowered_critic_ring16"></a>

### nash_overpowered_critic_ring16

**nash_overpowered_critic_ring16: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_critic_ring16.json) · [Experiment page](../experiments/nash_overpowered_critic_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1).

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 16 |
| hq | >= 0.8 |
| mass_tv | <= 0.18 |
| sw1_normalized | <= 0.12 |
| component_core_covariance_error | <= 0.98 |
| component_core_min_eigen_ratio | >= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../studies/t4-imbalance-nash.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-nash_overpowered_generator_ring16"></a>

### nash_overpowered_generator_ring16

**nash_overpowered_generator_ring16: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_generator_ring16.json) · [Experiment page](../experiments/nash_overpowered_generator_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1).

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| modes | == 16 |
| hq | >= 0.72 |
| mass_tv | <= 0.18 |
| sw1_normalized | <= 0.12 |
| component_core_covariance_error | <= 1.28 |
| component_core_min_eigen_ratio | >= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1600 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../studies/t4-imbalance-nash.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-nash_unequal_width_hostile_imbalance"></a>

### nash_unequal_width_hostile_imbalance

**nash_unequal_width_hostile_imbalance: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/nash_unequal_width_hostile_imbalance.json) · [Experiment page](../experiments/nash_unequal_width_hostile_imbalance.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [t4_imbalance_nash_stretch / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-t4_imbalance_nash_stretch-tier-1).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| min_mass_ratio | >= 0.6 |
| hq | >= 0.82 |
| mass_tv | <= 0.18 |
| sw1_normalized | <= 0.16 |
| resolved_core_covariance_error | <= 0.65 |
| resolved_core_min_eigen_ratio | >= 0.15 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 1100 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

[Explanation and existing training artifacts](../studies/t4-imbalance-nash.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-operator_parity_residual_rmsnorm_v1"></a>

### operator_parity_residual_rmsnorm_v1

**operator_parity_residual_rmsnorm_v1: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/operator_parity_residual_rmsnorm_v1.json) · [Experiment page](../experiments/operator_parity_residual_rmsnorm_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [operator_realization_diagnostic / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-operator_realization_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| max_relative_step_error | <= 0.05 |
| generator_peak_rms_step | >= 1e-06 |
| critic_peak_rms_step | >= 1e-06 |

At least 1 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 8 updates; timeout 120 seconds.

Current measurement: mog prior (sigma 0.1); fixed_initial_prior_and_target_feature_panels; weights live; output noise clean.

[Explanation and existing training artifacts](../law4-observable-controls/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-precision_gaussian_fp32"></a>

### precision_gaussian_fp32

**precision_gaussian_fp32: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_fp32.json) · [Experiment page](../experiments/precision_gaussian_fp32.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 4096 |
| finite_fraction | == 1 |
| mean_error_sigma | <= 0.2 |
| std_ratio | >= 0.8 |
| std_ratio | <= 1.2 |
| cdf_ks | <= 0.05 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8"></a>

### precision_gaussian_mxfp8

**precision_gaussian_mxfp8: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_mxfp8.json) · [Experiment page](../experiments/precision_gaussian_mxfp8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 4096 |
| finite_fraction | == 1 |
| mean_error_sigma | <= 0.2 |
| std_ratio | >= 0.8 |
| std_ratio | <= 1.2 |
| cdf_ks | <= 0.05 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4"></a>

### precision_gaussian_nvfp4

**precision_gaussian_nvfp4: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_nvfp4.json) · [Experiment page](../experiments/precision_gaussian_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 4096 |
| finite_fraction | == 1 |
| mean_error_sigma | <= 0.2 |
| std_ratio | >= 0.8 |
| std_ratio | <= 1.2 |
| cdf_ks | <= 0.05 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 1000 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-ring16_acquisition_v2"></a>

### ring16_acquisition_v2

**ring16_acquisition_v2: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/ring16_acquisition_v2.json) · [Experiment page](../experiments/ring16_acquisition_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · recomputed complete live curve and terminal suffix

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [host_profile_transfer / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_core_covariance_error | 1.54913 | <= 0.5 | FAIL |
| component_core_min_eigen_ratio | 0.488311 | >= 0.15 | PASS |
| hq | 0.667725 | >= 0.85 | FAIL |
| mass_tv | 0.0339355 | <= 0.15 | PASS |
| max_component_spill | 0.507937 | <= 0.05 | FAIL |
| modes | 16 | >= 16 | PASS |
| sample_count | 4096 | >= 4096 | PASS |

Recorded terminal passing observations: **0**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/c9aeece0efd74c3c8b435e899da32c70.json)

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sample_count | >= 4096 |
| modes | >= 16 |
| mass_tv | <= 0.15 |
| hq | >= 0.85 |
| component_core_covariance_error | <= 0.5 |
| component_core_min_eigen_ratio | >= 0.15 |
| max_component_spill | <= 0.05 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1600 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-ring16_bigan_continuous"></a>

### ring16_bigan_continuous

**ring16_bigan_continuous: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ring16_bigan_continuous.json) · [Experiment page](../experiments/ring16_bigan_continuous.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4).

Recorded conditions: mog prior (sigma 0.1); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | >= 16 |
| hq | >= 0.85 |
| mass_tv | <= 0.15 |
| recon_rmse | <= 0.12 |
| mode_consistency | >= 0.98 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; rng isolation = True; optimizer roles = generator, encoder, prior, discriminator; exact optimizer updates = True; mechanism exercised = True.

Declared budget: 4000 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.1); generated_and_paired_reconstructed_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-ring_extension_v2"></a>

### ring_extension_v2

**ring_extension_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ring_extension_v2.json) · [Experiment page](../experiments/ring_extension_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-3) · [formulation_comparison / Tier 3](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-3) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 3](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-3).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| modes | == 8 |
| hq | >= 0.9 |
| hq | <= 1 |

Confirmation checks: 200.
Hold updates: 1200.
Extension updates: 300.

Declared budget: 7500 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-rotated100"></a>

### rotated100

**rotated100: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/rotated100.json) · [Experiment page](../experiments/rotated100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 7000 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-rotated_critic_mode_recovery"></a>

### rotated_critic_mode_recovery

**rotated_critic_mode_recovery: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/rotated_critic_mode_recovery.json) · [Experiment page](../experiments/rotated_critic_mode_recovery.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [rotated_critic_diagnostic / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-rotated_critic_diagnostic-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| min_weak_aligned_gain | >= 0.5 |
| max_weak_orthogonal_gain | <= 0.25 |
| min_bulk_singular_gain | >= 0.25 |
| max_bulk_singular_gain | <= 2 |
| complement_arm_difference | <= 0.5 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 600 seconds.

Current measurement: mog prior (sigma 0.08); learned_parameter_measurement; weights live; output noise not_applied_to_measurement.

[Explanation and existing training artifacts](../rotated-critic/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-seq3d_bytegan_transformer_stretch"></a>

### seq3d_bytegan_transformer_stretch

**seq3d_bytegan_transformer_stretch: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/seq3d_bytegan_transformer_stretch.json) · [Experiment page](../experiments/seq3d_bytegan_transformer_stretch.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [sequence_3d_coverage_rev28 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-sequence_3d_coverage_rev28-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| output_shape_preserved | == 1 |
| cond_template_cos | >= 0.88 |
| cond_mode_hq | >= 0.85 |
| cond_z_diversity_ratio | >= 0.65 |
| cond_sign_balance | >= 0.3 |
| token_bit_acc | >= 0.88 |
| margin_p95 | <= 6 |
| logit_sat_frac | <= 0.15 |
| critic_whitened_slope_med | >= 0.01 |
| late_step_jitter_rms | <= 0.02 |
| d_forwards_per_step | <= 8.5 |

At least 5 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1600 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.15); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-slider_adapter_combined_stretch"></a>

### slider_adapter_combined_stretch

**slider_adapter_combined_stretch: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/slider_adapter_combined_stretch.json) · [Experiment page](../experiments/slider_adapter_combined_stretch.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-4) · [slider_coverage_rev27 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-slider_coverage_rev27-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| combined_rel_delta_l2_err | <= 0.25 |
| combined_delta_cos | >= 0.94 |
| combined_r_v | <= 0.45 |
| combined_acc_gap | <= 0.25 |
| combined_spurious_z_spread_ratio | <= 0.1 |
| combined_orth_z_spread_ratio | <= 0.08 |
| combined_overshoot_frac | <= 0.05 |
| combined_critic_slope_med | >= 0.01 |
| combined_min_step_scale_while_err_ge_0_40 | >= 0.5 |
| ctrl_rel_delta_l2_err | <= 0.25 |
| ctrl_delta_cos | >= 0.94 |
| ctrl_critic_slope_med | >= 0.01 |

At least 5 consecutive passing terminal observations.
Execution guards: exact optimizer updates = True; finite state = True; mechanism exercised = True; optimizer roles = generator, discriminator, prior; rng isolation = True.

Declared budget: 1600 updates; timeout 900 seconds.

Current measurement: mog prior (sigma 0.25); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-staggered100"></a>

### staggered100

**staggered100: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/staggered100.json) · [Experiment page](../experiments/staggered100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| coverage.min_samples | >= 20000 |
| coverage.min_modes | >= 100 |
| coverage.min_hq_mode_mass | >= 0.005 |
| coverage.min_precision | >= 0.75 |
| coverage.max_mass_tv | <= 0.1 |
| coverage.max_mode_mass | <= 0.02 |
| coverage.min_cov_eig_ratio | >= 0.4 |
| coverage.max_cov_eig_ratio | <= 1.7 |
| coverage.min_radial_median_ratio | >= 0.65 |
| coverage.max_radial_median_ratio | <= 1.4 |
| coverage.all_finite | == True |
| accuracy.mass_tv | <= 0.06 |
| accuracy.center_rms_sigma | <= 0.2 |
| accuracy.abs_cov_trace_bias | <= 0.1 |
| accuracy.radial_ks | <= 0.04 |

At least 5 consecutive passing terminal observations.
Both sustained coverage and independent holdout accuracy must pass.

Declared budget: 7000 updates; timeout 3600 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-t3_iso_beyond_horizon_init"></a>

### t3_iso_beyond_horizon_init

**t3_iso_beyond_horizon_init: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_beyond_horizon_init.json) · [Experiment page](../experiments/t3_iso_beyond_horizon_init.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · failed t3_iso_beyond_horizon_init thresholds: critic_grad_med <= 1.0, modes == 4, mass_tv <= 0.12

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| core_component_covariance_error | 5.24793 |
| core_min_eigen_ratio | 0 |
| critic_grad_med | 1.80328 |
| final_min_margin | -3.16667 |
| finite_fraction | 1 |
| hq | 0.929688 |
| init_control_modes | 2 |
| mass_tv | 0.5 |
| min_margin | -3.16667 |
| modes | 2 |
| step | 800 |
| suffix_min_margin | -3.16667 |

[Compact metrics and receipt provenance](../technique-receipts/c68828348fa54282bca3d52d841daa43.json)

Recorded conditions: particle_cloud prior (sigma 0); learned_particles_and_critic_gradient; weights live; output noise not_applied_to_measurement.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| critic_grad_med | <= 1 |
| init_control_modes | == 2 |
| modes | == 4 |
| mass_tv | <= 0.12 |
| hq | >= 0.92 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = discriminator; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); learned_particles_and_critic_gradient; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-t3_iso_scale_mass_8x"></a>

### t3_iso_scale_mass_8x

**t3_iso_scale_mass_8x: FAIL**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_scale_mass_8x.json) · [Experiment page](../experiments/t3_iso_scale_mass_8x.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (FAIL)</summary>

**Recorded outcome** · failed t3_iso_scale_mass_8x thresholds: critic_grad_med <= 1.0, modes == 4, hq >= 0.94, core_component_covariance_error <= 0.45, core_min_eigen_ratio >= 0.45

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-t3_causal_isolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| core_component_covariance_error | 3.59566 |
| core_min_eigen_ratio | 0 |
| critic_grad_med | 1.07459 |
| final_min_margin | -6.99035 |
| finite_fraction | 1 |
| full_component_covariance_error | 89.0804 |
| hq | 0.0996094 |
| mass_tv | 0.0215625 |
| min_margin | -7.08276 |
| modes | 1 |
| step | 800 |
| suffix_min_margin | -7.08276 |

[Compact metrics and receipt provenance](../technique-receipts/467d782968f34211a5209e6685a44d47.json)

Recorded conditions: particle_cloud prior (sigma 0); learned_particles_and_critic_gradient; weights live; output noise not_applied_to_measurement.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| finite_fraction | == 1 |
| critic_grad_med | <= 1 |
| modes | == 4 |
| mass_tv | <= 0.1 |
| hq | >= 0.94 |
| core_component_covariance_error | <= 0.45 |
| core_min_eigen_ratio | >= 0.45 |

At least 5 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = discriminator; exact optimizer updates = True; mechanism exercised = True; rng isolation = True.

Declared budget: 800 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); learned_particles_and_critic_gradient; weights live; output noise not_applied_to_measurement.

[Explanation and existing training artifacts](../studies/t3-third-piece-proof.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-two_player_balance_windows"></a>

### two_player_balance_windows

**two_player_balance_windows: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/two_player_balance_windows.json) · [Experiment page](../experiments/two_player_balance_windows.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · No recorded result for this selected configuration and source.

Recorded test definition unavailable; compatibility with today's declaration cannot be checked.

Execution: **not run**.

Used by: [coupled_player_balance / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-coupled_player_balance-tier-1).

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| min_signed_work_per_update | >= 0.0001 |
| min_signed_work_share | >= 0.1 |
| min_critic_influence_fraction | >= 0.05 |

At least 8 consecutive passing terminal observations.
Execution guards: finite state = True; optimizer roles = generator, discriminator, prior; exact optimizer updates = True; rng isolation = True.

Declared budget: 32 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.1); fixed_initial_prior_and_target_feature_panels; weights live; output noise clean.

[Explanation and existing training artifacts](../two-player-balance/README.md)

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-vector_anisotropic"></a>

### vector_anisotropic

**vector_anisotropic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_anisotropic.json) · [Experiment page](../experiments/vector_anisotropic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sw1_normalized | <= 0.18 |
| mass_tv | <= 0.15 |
| hq | >= 0.85 |
| component_covariance_error | <= 0.85 |
| component_min_eigen_ratio | >= 0.15 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-vector_overlap"></a>

### vector_overlap

**vector_overlap: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_overlap.json) · [Experiment page](../experiments/vector_overlap.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sw1_normalized | <= 0.18 |
| mean_error | <= 0.15 |
| covariance_error | <= 0.45 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-vector_spiral"></a>

### vector_spiral

**vector_spiral: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/vector_spiral.json) · [Experiment page](../experiments/vector_spiral.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Separate diagnostic evidence: **DIAG_PASS** (`research_diagnostic`, cohort match `separate_diagnostic_revision`, [readout-7b017c8ed900b677ebf6bf55](../records/readout-7b017c8ed900b677ebf6bf55.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sw1_normalized | <= 0.18 |
| mean_error | <= 0.15 |
| covariance_error | <= 0.45 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1600 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-vector_unequal_mass_v2"></a>

### vector_unequal_mass_v2

**vector_unequal_mass_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_mass_v2.json) · [Experiment page](../experiments/vector_unequal_mass_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sw1_normalized | <= 0.18 |
| mass_tv | <= 0.15 |
| hq | >= 0.85 |
| component_core_covariance_error | <= 0.5 |
| component_core_min_eigen_ratio | >= 0.15 |
| max_component_spill | <= 0.05 |
| min_mass_ratio | >= 0.25 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-vector_unequal_width"></a>

### vector_unequal_width

**vector_unequal_width: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_width.json) · [Experiment page](../experiments/vector_unequal_width.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

**Recorded outcome** · no compatible result

Test definition matches the recorded conditions.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| sw1_normalized | <= 0.18 |
| mass_tv | <= 0.15 |
| hq | >= 0.85 |
| component_covariance_error | <= 0.85 |
| component_min_eigen_ratio | >= 0.15 |

At least 5 consecutive passing terminal observations.
All 24 declared observations and final live metrics are required.

Declared budget: 1200 updates; timeout 1800 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-09ccd56831f0-experiment-zero_tanh_smoke"></a>

### zero_tanh_smoke

**zero_tanh_smoke: PASS**. [Current experiment declaration](../../../configs/forge/tasks/zero_tanh_smoke.json) · [Experiment page](../experiments/zero_tanh_smoke.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

**Recorded outcome** · recomputed the declared final zero-tanh bounds

Test definition matches the recorded conditions.

Actual task device: `0` (recorded execution receipt).

Used by: [aligned-laws-v3 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v3-tier-1) · [aligned-laws-v4 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v4-tier-1) · [aligned-laws-v5 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-aligned-laws-v5-tier-1) · [clockfree_continuous / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](bispf.md#cohort-cuda-09ccd56831f0-t4-strange-architectures-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| mean_abs_error | 0.0026402 | <= 0.005 | PASS |
| p99_abs_error | 0.0103361 | <= 0.025 | PASS |
| rms_error | 0.00350592 | <= 0.01 | PASS |
| saturated_fraction | 0 | == 0 | PASS |

[Compact metrics and receipt provenance](../technique-receipts/783a629ed41344069809acd1944e7b5d.json)

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights unavailable; output noise clean.

Current pass criteria:

| Metric | Required bound |
| --- | --- |
| mean_abs_error | <= 0.005 |
| rms_error | <= 0.01 |
| p99_abs_error | <= 0.025 |
| saturated_fraction | == 0 |


Declared budget: 1000 updates; timeout 120 seconds.

Current measurement: mog prior (sigma 0.1); public_prior_without_output_noise; weights unbound; output noise clean.

</details>

## Historical and diagnostic evidence

Separate configurations, API variants and serving laws retain their own scopes and supply no cells above.

- [Other configurations and original evidence bindings](../technique-inventory.json)
- [Compiled experiment memory](../EXPERIMENT_MEMORY.md)

## Refresh

```sh
python reports/forge/regenerate_technique_inventory.py
```

This page is generated alongside the leaderboard. Register new source evidence before refreshing; editing a page cannot change a verdict or earn qualification.

## References

- [Sinkhorn Distances: Lightspeed Computation of Optimal Transport](https://arxiv.org/abs/1306.0895). Entropic Optimal Transport Sinkhorn-Knopp coupling used to construct transport chords and scale-free transport residuals.
- [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). Base first-order optimizer family supported alongside DualNorm.
- [The relativistic discriminator: a key element missing from standard GAN](https://arxiv.org/abs/1807.00734). Relativistic pairing foundation extended by Sinkhorn Relativistic Pairing (SRpGAN).
