<!-- Generated Forge family report -->

# Axiom

[← Family leaderboard](../technique-inventory.md) · [Explore by Laws](../LAWS_HUB.md) · [Experiment Catalog](../experiments/README.md) · [Unresolved Problems](../problems.md) · [Research Portal](https://hypergan.github.io/ParticleGAN/) · [HF Space](https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard)

## Executive summary

| Field | Value |
| --- | --- |
| Selected candidate | `axiom-v5` |
| Distinct full-suite outcomes | **27 PASS** · **0 FAIL** · 29 not measured (of 58 distinct tests; fixed list `technique-inventory-full-suite-2026-11-28`) |
| Counted view requirements | Tier 1: 18/28 (10 not run) · Tier 2: 55/66 (11 not run) · Tier 3: 0/7 (7 not run) · Tier 4: 0/0 · Total: 73/101 (28 not run) |
| DCGAN r256 speed | 34.39 ms/step |
| Screening status | Screening Tier 2 · 0 fails (31 unmeasured) |
| Tags | [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [capped-input-gradients](../technique-inventory.md#tag-capped-input-gradients) · [constant-learning-rate](../technique-inventory.md#tag-constant-learning-rate) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) · [selectable-loss](../technique-inventory.md#tag-selectable-loss) |

### Quickstart

Public preset: `axiom`

```python
import torch
from torch import nn
from particlegan import BatchDistanceDiscriminator, GANTrainer, get_recipe, init

# Opt-in clean-slate 4-Law Axiom family (<=2,500 LOC, lowest r256 NVML energy).
recipe = get_recipe('axiom', total_steps=1000)
G = init.deterministic_orthogonal_(nn.Sequential(
    nn.Linear(recipe.z_dim, 64), nn.LeakyReLU(0.2), nn.Linear(64, 2)), seed=0)
D = init.deterministic_orthogonal_(BatchDistanceDiscriminator(), seed=1)
prior = init.deterministic_orthogonal_(recipe.make_prior())
trainer = GANTrainer(recipe, G, D, prior=prior, seed=0)
stats = trainer.step(torch.randn(recipe.batch_size, 2))
```

**Tags:** [adversarial-training](../technique-inventory.md#tag-adversarial-training) · [capped-input-gradients](../technique-inventory.md#tag-capped-input-gradients) · [constant-learning-rate](../technique-inventory.md#tag-constant-learning-rate) · [critic-gradient-penalty](../technique-inventory.md#tag-critic-gradient-penalty) · [optimizer-interventions](../technique-inventory.md#tag-optimizer-interventions) · [selectable-loss](../technique-inventory.md#tag-selectable-loss)

## Technique overview

Axiom (`preset="axiom"`, pinned screening candidate `axiom-v5`, clean-slate `<=2,500` LOC across 7 modules with zero sibling legacy imports, zero `torch.linalg.svd`/`eigh`/`pinv`, zero `torch.compile`, zero new `Recipe` fields, and 100% clock-free execution) implements the revised provisional Four Laws of Adversarial Generative Learning (`docs/four-laws.md`, accompanied by provisional Law 5) from first principles. `axiom-v5` achieves **45 PASS / 2 FAIL** on the 59-test active full suite (**102/115** counted view requirements, `27/27` Tier 1, `75/78` Tier 2, **Screening Tier 2** under Rev-9 comparison projection, `3/3` continuous manifold interpolation PASS, `15/16` Occam PASS, and all-time lowest RTX A6000 DCGAN `r256` latency & energy: **34.39 ms/step** scaling / **32.84 ms/step** & **8.254 J/step** idle NVML, **3,511.6 J** `grid100` J-to-PASS). Track B surgical fixes (`O1-O4`, `P1-P2`, `B3-B4`) resolved `img_blobs4`, `vector_spiral`, `model_ddgan_gaussian_chain`, `grid100_mlp16`, and all 3 interpolation tasks while cutting host syncs to 3.0–6.3/step. Screening calibration remains BLOCKED under `criteria-v1.json`, `DEFAULT_RECIPE = "unified_v12"` stays untouched, `default_adoption: false` applies, and all honest remaining numerical failures (`model_ae_ddgan_gaussian_chain`, `model_ddgan_bimodal_chain`, plus diagnostic `grid100_res16_tanh`, `bytegan_bigan_dictionary`, `ring_hold`, `ring_extension`, `zero_tanh_rail_escape`) stay explicitly visible.

<a name="how-it-addresses-laws"></a>

## How Axiom addresses the current laws

> *"Our goal is not to preserve the four laws. Our goal is to discover the laws of learning, even if doing so ultimately requires abandoning the current four."*

This law taxonomy is a living scientific framework derived from current mathematical and empirical audits. Individual laws may be refined, split, merged, or replaced as new counterexamples and evidence emerge. [Explore by Laws hub](../LAWS_HUB.md) · [Current laws framework](../../../docs/four-laws.md).

| Law | Status | Primary mechanism |
| --- | --- | --- |
| [Law 1: Representational Geometry](../../../docs/four-laws.md) | ✅ Addressed | Mass-conserving Laguerre-Pythagorean prototype atlas + 4-step LTV coalescence + central-offset pullback isometry + charts-first atomic bijection |
| [Law 2: Potential Geometry](../../../docs/four-laws.md) | ✅ Addressed | Compute-regime-dispatched exact RoR / Weyl-phase sub-batch fwAD R1+R2 + detached-EMA adaptive scaling + mu_D=0.005 floor + zero-mean gauge |
| [Law 3: Transport Identifiability](../../../docs/four-laws.md) | ✅ Addressed | Conformal k=3 Voronoi horizons + dead-zone-free orphan macro-transport (3A) + zero-eigh Pade-(1,1) Halley conditional fiber operator bank (3B) |
| [Law 4: Functional and Game Dynamics](../../../docs/four-laws.md) | ✅ Addressed | IEEE-754 mantissa-exponent degree-0 norm + deadband-free step-cosine & spectral-split Tikhonov NS with exact 4D 1x1 Conv2d parity + stratified p95 trust + 1-sync 2x2 KKT direction_blend |
| [Law 5: Observation & Statistical-Metric Identifiability (provisional)](../../../docs/four-laws.md) | 🟡 Partial | Zero-eigh Pade-(1,1) Halley conditional fiber deconfounding (5C/3B); partial-observation injectivity (5A) and intrinsic feature-space transport (5B) not yet implemented |

### Law 1 — Representational Geometry (Addressed)

*Can the system represent the required probability measure efficiently and faithfully?*

- **Mechanism:** Mass-conserving Laguerre-Pythagorean prototype atlas + 4-step LTV coalescence + central-offset pullback isometry + charts-first atomic bijection
- **How it works:** Implements a GPU-resident mass-conserving Laguerre quantizer (`sum(w_fake_ema) == 1` across teleportation), 4-step transitive-closure Pythagorean LTV coalescence (`cs <= 10.0`), unbiased `v_cprev` quantizer variance, prime-wrapping-free Box-Muller central-offset pullback covariance isometry (`D <= 64`), and charts-first GPU-vectorized atomic bijection (`particlegan/_axiom/prior.py`, `particlegan/_axiom/transport.py`). Delivers 2/2 ByteGAN PASS (`rms_bit_error=0.00471` on A6000, `2.77 kJ` / `3.67 kJ` J-to-PASS on L4 — 1.93x-3.88x lower energy than `unified-v13`/`v14`), 3/3 100-mode grids + 3/3 14k continuations (`18/18` Tier-3 holdout sweep), and 2.65x-3.0x better margin than `unified-v12..v14` on `fl_law1_noisy_atomic_codebook`.
- **Known limits:** Still fails `img_blobs4` (2/4 modes), `vector_spiral` (`sw1=0.1263`), continuous manifold interpolation (`interp_saddle_barycentric`, `interp_sparse_arc` sustained suffix; `interp_img_patch_shift` raw receipt `FAIL` was audited as a CUDA FP32 `0.99999994 < 1.0` scorer bug in `reports/axiom/axiom-v4-failure-analysis.md`), and the two Law-1 falsification probes (`fl_law1_aniso_unequal_modes` scalar-trace Law 1A gap, `fl_law1_noisy_atomic_codebook` binary-gate Law 1B gap).

### Law 2 — Potential Geometry (Addressed)

*Does the critic communicate useful learning forces with appropriate geometric control and computational efficiency?*

- **Mechanism:** Compute-regime-dispatched exact RoR / Weyl-phase sub-batch fwAD R1+R2 + detached-EMA adaptive scaling + mu_D=0.005 floor + zero-mean gauge
- **How it works:** Dispatches exact RoR on low-D MLPs, EmulatedLinear MXFP8/NVFP4, and fwAD-unsupported ops, and clock-free Weyl-phase sub-batch `b_reg = max(2, B // 4)` interleaved R1+R2 dense-Rademacher `fwAD` with `BN.eval()` dual-BF16 hooks on Conv2d/high-D (`particlegan/_axiom/critic.py`, `particlegan/_axiom/loss.py`), paired with detached-EMA adaptive linear-in-`s_hat` scaling (zero Jensen bias), `mu_D=0.005` floor, log-space clamped `ema_data_scale`, and swap-invariant zero-mean gauge. Passes `fl_law2_pure_adversarial_codim1` (`0.74 kJ` L4), 3/3 precision (`fp32`/`mxfp8`/`nvfp4`), and cuts idle A6000 `dcgan_performance_r256` to `34.86 ms/step`, `805.8 MiB`, `7.307 J/step` (-29.8% energy vs `unified-v14`).
- **Known limits:** Fails `fl_law2_groupnorm_and_vit_sprites` (`-4.36` on L4) under GroupNorm + ViT attention critics, and `axiom-v4` enforces unscaled `||grad_x D||_2 <= kappa` rather than whitened-coordinate `s_data ||grad_x D||_2 <= kappa` (Law 2 x 4.4 amendment).

### Law 3 — Transport Identifiability (Addressed)

*Does the learning system possess enough information to determine appropriate transport?*

- **Mechanism:** Conformal k=3 Voronoi horizons + dead-zone-free orphan macro-transport (3A) + zero-eigh Pade-(1,1) Halley conditional fiber operator bank (3B)
- **How it works:** Law 3A couples `(1 - g_conn)`-gated valley-capped `k=3` Voronoi conformal horizons with dead-zone-free orphan macro-transport (`1.35 rho` onset) and `shock_mu_ratio=0.35` / `cvx_mu_gain=0.58` thermal calibration (`particlegan/_axiom/transport.py`), scoring repository-best `2/2` `t3_causal_isolation_stretch` (`core_min_eigen_ratio=0.5447`, `cov_err=0.2376`). Law 3B replaces `eigh` with analytic `2x2` + 7-step RMS-scaled Pade-(1,1) Halley `sym_eigensplit_zero_eigh` and 16-step coupled NS `_sym_inv_sqrt` plus detach-surviving `_capture_ring` lookup.
- **Known limits:** Still fails `model_ddgan_gaussian_chain` and `model_ae_ddgan_gaussian_chain` (which gate the two bimodal DDGAN chains in `discriminator_stability`), fails `fl_law3_highd_orphan_d32` (`-1.00` on L4 due to rank-8 single-sketch covariance bias), and skips ambient transport above `dim > 1024`.

### Law 4 — Functional and Game Dynamics (Addressed)

*Can the learning system realize useful functional changes and exhibit appropriate coupled learning dynamics?*

- **Mechanism:** IEEE-754 mantissa-exponent degree-0 norm + deadband-free step-cosine & spectral-split Tikhonov NS with exact 4D 1x1 Conv2d parity + stratified p95 trust + 1-sync 2x2 KKT direction_blend
- **How it works:** Normalizes updates via IEEE-754 mantissa-exponent degree-0 scaling, tracks outlier-robust Winsorized log-RMS scale + deadband-free step-cosine settling, applies role-agnostic bounded spectral-split FP32 Tikhonov NS (`min(sqrt(m), 2*sqrt(r_eff))`, zero permanent `s_eq` inside 2D NS) with exact 4D `1x1` ungrouped Conv2d == 2D Linear parity and 0 NS on healthy spatial Conv2d, fuses elementwise work into a 3-kernel contiguous `foreach` path, and enforces iterative stratified p95 pushforward trust plus 1-sync closed-form 2x2 KKT `direction_blend` (`particlegan/_axiom/optimizer.py`). Passes 3/3 `t4_imbalance_nash_stretch`, 5/5 `t3-shift-recovery-diagnostic-v1`, 9/9 Four-Laws adversarial stress controls, #1 lowest L4 J-to-PASS on `fl_law42_swap_deep_critic_16l` (`0.84 kJ`), #1 best L4 margin on `fl_law44_highd_sparse_prior_and_shock` (`-1.66`), and `fl_law42_deep_resbn_and_conv1x1` PASS on RTX A6000.
- **Known limits:** Misses the 5-check sustained window on `fl_law42_deep_resbn_and_conv1x1` on NVIDIA L4 (`min_margin=+0.000`, first pass `2.09 kJ`), nearly passes `fl_law41_trust_rare1pct_tanh` (`-0.05` L4, first pass `1.61 kJ`; global `p95` backtracking throttles `_ema_func_gain`), and fails `grid100_mlp16` (terminal pass, missed suffix), `grid100_res16_tanh` (`cov_trace_bias=-0.1184`), and `fl_law44_highd_sparse_prior_and_shock` (`-1.66`).

### Law 5 — Observation & Statistical-Metric Identifiability (Partial · provisional law)

*Is the target probability measure identifiable through the observation channel and statistical metric from finite batches?*

- **Mechanism:** Zero-eigh Pade-(1,1) Halley conditional fiber deconfounding (5C/3B); partial-observation injectivity (5A) and intrinsic feature-space transport (5B) not yet implemented
- **How it works:** Partially addresses provisional Law 5 via its conditional fiber operator bank (Law 5C, unifying Law 3B) using analytic 2x2 and 7-step RMS-scaled Pade-(1,1) Halley operator matching plus a detach-surviving capture ring (`particlegan/_axiom/transport.py`, `particlegan/_axiom/loss.py`). Assumes complete uncorrupted Euclidean observations and disables transport above raw ambient `dim > 1024` rather than evaluating discrepancies in a mask-consistent or learned intrinsic feature geometry.
- **Known limits:** Fails partial 10%-masked `R^512` observation recovery (`fl_law44_highd_sparse_prior_and_shock`, where unmasked finite-batch coupling faces independent-mask expected-L2^2 shrinkage `X* = p E[Y]` and `HighDRMSNormCritic` erases observation scale), skips transport on `32x32x3` RGB sprites (`fl_law2_groupnorm_and_vit_sprites`), and lacks public mask-aware MisGAN adapters for the 12 blocked Tier-4 placeholders.

## Update loop diagram

```mermaid
flowchart TD
    Data["Real batch x & Prior z ~ P"] --> Gen["Generator y = G(z)"]
    Data --> CritD["Critic D(x), D(stop_grad(y)) + Capture Ring"]
    Gen --> CritD
    CritD --> Law2["Law 2: Exact RoR / Weyl Sub-Batch fwAD R1+R2 + Floor + Gauge"]
    Law2 --> StepD["Law 4: IEEE-754 Degree-0 + Spectral-Split NS D Step"]
    StepD --> Resample["Resample z ~ P, Recompute y = G(z)"]
    Resample --> Law3["Law 3A/3B: Conformal k=3 Voronoi + Orphan + Pade-Halley Fiber Bank"]
    Resample --> Law1["Law 1: Mass-Conserving Laguerre Atlas + Central-Offset Iso + Atomic"]
    Law3 --> Blend["Law 4.1/4.3: 1-Sync 2x2 KKT direction_blend + Stratified p95 Trust"]
    Law1 --> Blend
    Blend --> StepG["Law 4.2/4.4: 3-Kernel Foreach + 1x1 Conv2d==Linear Parity G & P Step"]
    StepG --> Data
```

## Mathematical formulation

$G$ is the generator, $D$ the raw-score critic, $P$ the task prior with $M$ locations in $\mathbb R^{d_z}$, $x$ a real batch of size $B_r$, $z\sim P$ a latent batch, and $y=G(z)$ the generated batch of size $B_f$. $(w_k, \mu_k, v_k)$ are the mass-conserving Laguerre prototype weights, centers, and unbiased quantizer variances; $s_t\in[10^{-6},1]$ is the 6-channel shock-filtered thermal scale; $\ell_t$ is the Poisson-Weibull AKT conformal local horizon; and $Z=[X,Y]$ is the pre-normalized spectral-split Tikhonov polar operator.

**Mass-Conserving Laguerre Prototype Quantizer & Transitive-Closure LTV Coalescence**

$$
\sum_{k=1}^{K} w_k = 1,\qquad v_k \leftarrow \mathrm{Var}_{\mathrm{unbiased}}(y, \mu_k),\qquad \mathcal L_{\mathrm{iso}} = \frac{1}{2}\left\lVert \frac{G(z+\sigma_z u)-G(z-\sigma_z u)}{2\sigma_z} \right\rVert_F^2
$$

Preserves exact total prototype mass across teleportation, tracks unbiased cell variance v_cprev for deep ResNet/tanh stability, coalesces overlapping cells via 4-step transitive-closure Pythagorean LTV (cs <= 10.0), and enforces central-offset pullback covariance isometry without O(sigma_z) forward-probe bias.

**Compute-Regime-Dispatched Detached-EMA Adaptive Critic Regularizer**

$$
R_{\mathrm{axiom}}(D) = \lambda_{\mathrm{adapt}}(\hat s)\left(\mathbb E_x[\lVert\nabla_x D(x)\rVert_2^2] + \mathbb E_y[\lVert\nabla_y D(y)\rVert_2^2]\right) + \mu_D \mathbb E[\lVert\nabla D\rVert_2^2] + \frac{\gamma_{\mathrm{gauge}}}{2}\bar D^2
$$

Uses exact RoR on low-D/quantized MLPs and clock-free Weyl-phase sub-batch b_reg=max(2, B//4) interleaved fwAD with BN.eval() dual-BF16 on Conv/high-D (eliminating backward-of-backward graphs and cutting r256 NVML energy 29.8% below unified-v14), while linear-in-s_hat detached-EMA scaling eliminates convex-on-cap Jensen false triggering.

**IEEE-754 Mantissa-Exponent Degree-0 Equilibration & Spectral-Split Tikhonov Polar**

$$
\tilde G = \mathrm{ldexp}(G, -\lfloor \log_2 \lVert G \rVert_{\mathrm{rms}} \rfloor),\qquad \mathrm{scale}(m, r_{\mathrm{eff}}) = \min\left(\sqrt{m},\enspace 2\sqrt{r_{\mathrm{eff}}}\right)
$$

Achieves exact scale invariance across 1e-5x to 1e4x shocks without step clocks, applies deadband-free step-cosine & spectral-split FP32 Tikhonov NS with exact 4D 1x1 Conv2d == 2D Linear parity, and runs 0 NS on healthy spatial Conv2d.

## Simplified pseudocode

```text
Fix one unchanged global clock-free recipe (`preset="axiom"`, lr=0.014, d_lr_mult=1.5, prior_lr_mult=2.9, strictly constant learning rates).
For each task-owned training update:
  Sample real batch x and latent z from the task prior P; compute detached fake batch y_det = stop_grad(G(z)) and push compact inputs into the detach-surviving capture ring (zero-alloc when dim > 4096).
  Evaluate critic loss plus compute-regime-dispatched R1+R2 penalty (exact RoR on low-D/quantized MLPs; Weyl-phase b_reg=max(2,B//4) interleaved fwAD with BN.eval() dual-BF16 on Conv/high-D), detached-EMA adaptive linear-in-s_hat scaling, mu_D=0.005 slope floor, and zero-mean logit gauge.
  Step D via AxiomOptimizer (IEEE-754 mantissa-exponent degree-0 normalization, deadband-free step-cosine & spectral-split Tikhonov NS, exact 4D 1x1 Conv2d == 2D Linear parity, 0 NS on healthy spatial Conv2d).
  With D fixed, recompute differentiable y = G(z) and evaluate generator loss: conformal k=3 Voronoi Sinkhorn-debiased transport + dead-zone-free orphan macro-transport + zero-eigh Pade-(1,1) Halley conditional fiber operator bank (when conditioned) + charts-first atomic bijection ledger (when discrete-atomic) + mass-conserving Laguerre-Pythagorean prototype & central-offset pullback covariance isometry.
  Project conflicting protected objectives via 1-sync closed-form 2x2 KKT direction_blend and enforce stratified p95 realized generator pushforward trust.
  Step G, trainable prior P, and optional encoder E via AxiomOptimizer's 3-kernel contiguous foreach fast path.
```

## Training details

| Characteristic | Behavior |
| --- | --- |
| Adversarial loss | Selectable non-saturating logistic adversarial loss augmented with conformal k=3 Voronoi Sinkhorn-debiased relativistic transport, dead-zone-free orphan macro-transport, zero-eigh Pade-(1,1) Halley conditional fiber operator matching on conditioned hosts, charts-first GPU-vectorized atomic bijection on discrete-atomic hosts, and mass-conserving Laguerre-Pythagorean prototype & central-offset pullback isometry. |
| Optimizer | AxiomOptimizer (`optimizer_family="axiom"`, `particlegan/_axiom/optimizer.py`, zero momentum, smoothing 0.05, BF16 channels-last conv training, closed-form 2x2 KKT `direction_blend`): IEEE-754 mantissa-exponent degree-0 normalization, Winsorized log-RMS scale + deadband-free step-cosine settling, role-agnostic bounded spectral-split FP32 Tikhonov NS (`m<=256`) with exact 4D 1x1 ungrouped Conv2d == 2D Linear parity and 0 NS on healthy spatial Conv2d, 3-kernel contiguous `foreach` fast path (4 GPU-CPU syncs/step), and iterative stratified p95 pushforward trust. |
| Learning rates and annealing | Strictly constant (`lr_floor=1.0`, `network_lr_floor=1.0`): global LR $0.014$, critic multiplier $1.5$, and prior multiplier $2.9$ (`prior_reg=0.02`), with zero step-count annealing. |
| Parameter-gradient clipping | None. Step equilibration operates through IEEE-754 mantissa-exponent degree-0 normalization, bounded spectral-split Tikhonov NS, and stratified p95 realized pushforward trust without hard parameter clipping. |
| Critic penalties and anchors | Compute-regime-dispatched R1+R2 critic regularizer (`critic_formulation="axiom"`, `reg_coeff=1.0`, `reg_kappa=1.0`, `mu_D=0.005` floor, swap-invariant zero-mean gauge): exact RoR for low-D MLPs, EmulatedLinear MXFP8/NVFP4, and fwAD-unsupported ops; clock-free Weyl-phase sub-batch `b_reg=max(2, B//4)` interleaved R1+R2 dense-Rademacher `fwAD` + `BN.eval()` dual-BF16 hook for Conv2d/high-D, with detached-EMA adaptive linear-in-`s_hat` scaling (zero Jensen bias) and log-space clamped `ema_data_scale`. |
| Damping and update guards | Strictly clock-free, instance-bound checkpointed state carrying 6-channel thermal EMA (`shock_mu_ratio=0.35`, `cvx_mu_gain=0.58`), mass-conserving Laguerre prototype statistics (`v_cprev` unbiased variance), detach-surviving capture ring (cap 16, zero-alloc above 4096 elements/sample), CPU-guarded conditional fiber bank, and deadband-free step-cosine / spectral-split optimizer state; zero global state and zero step counters. |
| Training and sampling noise | Zero scheduled additive critic-input or generator-output training noise (`input_noise_std=0.0`, `output_noise_std=0.0`). Task-declared MoG intrinsic sigma and serving contracts are preserved unchanged. |
| Parameter averaging and serving | Generator EMA decay=$`0`$ and serve_average=$`0`$; all evaluations score live unaveraged weights. |

## Configuration differences

- Clean-slate modular architecture: 2,409 LOC across 7 files under `particlegan/_axiom/` and `particlegan/axiom.py` (strictly under the 2,500 LOC budget), with zero sibling legacy imports, zero `svd`/`eigh`/`pinv`/`torch.compile`, and zero new `Recipe` fields.
- Opt-in research/production family (`preset="axiom"`): keeps `DEFAULT_RECIPE = "unified_v12"` unchanged and carries `default_adoption: false`; Forge calibration acceptance remains BLOCKED under `configs/forge/calibration/criteria-v1.json`.
- Headline RTX A6000 results (`reports/axiom/axiom-study.md`): 18/18 (100%) sweep on `r3-tier3-long-horizon-holdout-v1` (including all three 14k continuations), 34.86 ms/step & 805.8 MiB peak alloc (`7.307 J/step` matched idle NVML energy, -29.8% below `unified-v14` and 13.1x below `rhbi`) on `dcgan_performance_r256`, 2/2 `bytegan_stretch` (`rms_bit_error=0.00471`, 9.3x lower than `unified-v14`), 2/2 `t3_causal_isolation_stretch` (`core_min_eigen_ratio=0.5447`), 3/3 `t4_imbalance_nash_stretch`, 5/5 `t3-shift-recovery-diagnostic-v1`, 5/7 `t4-strange-architectures-v1`, and 9/9 Four-Laws adversarial stress controls.
- Matched NVIDIA L4 diagnostic results (`four-laws-adherence-v1`, protocol seed 0): 2/2 ByteGAN PASS at repository-best J-to-PASS (`2.77 kJ` on `bytegan_hypercube8`, 1.93x lower than `unified-v13` and 2.58x lower than `unified-v14`; `3.67 kJ` on `bytegan_bigan_dictionary`, 2.92x lower than `unified-v13` and 3.88x lower than `unified-v14`), #1 lowest J-to-PASS on `fl_law42_swap_deep_critic_16l` (`0.84 kJ`), #1 lowest 9-probe NVML total energy across full 4-Law families (`26.84 kJ`), and #1 best margin on `fl_law44_highd_sparse_prior_and_shock` (`-1.66`).
- Promoted `axiom-v5` RTX A6000 results (`876222b5dde8`): **45 PASS / 2 FAIL** on the 59-test active full suite (**102/115** counted view requirements, **Screening Tier 2** under Rev-9 comparison projection, passing `img_blobs4`, `vector_spiral`, `model_ddgan_gaussian_chain`, `interp_sparse_arc`, `interp_img_patch_shift`, `interp_saddle_barycentric`, `grid100_mlp16`, and `grid100_res16_scaled_tanh`), `34.39 ms/step` / `877.9 MiB` solo DCGAN `r256` (`32.84 ms/step`, `8.254 J/step`, `3,511.6 J` `grid100` J-to-PASS in uncontended NVML benchmark `reports/forge/studies/rtx-a6000-v14-v15-axiom-v5-energy-benchmark.json`), and `15/16` `r4-occam-ablation-v1`. Honest remaining numerical failures on `axiom-v5`: `model_ae_ddgan_gaussian_chain` (gating `model_ae_ddgan_bimodal_chain`) and `model_ddgan_bimodal_chain` in Tier 2, plus separate multi-view failures on `bytegan_bigan_dictionary`, `grid100_res16_tanh`, `ring_hold`, `ring_extension`, and `zero_tanh_rail_escape` (`axiom-v4` historical audit preserved in `reports/axiom/axiom-v4-failure-analysis.md`).

<details>
<summary>Implementation and recipe sources</summary>

These links support the explanation. Recorded results below remain bound to their own executed source.

- [particlegan/axiom.py](../../../particlegan/axiom.py)
- [particlegan/_axiom/__init__.py](../../../particlegan/_axiom/__init__.py)
- [particlegan/_axiom/prior.py](../../../particlegan/_axiom/prior.py)
- [particlegan/_axiom/critic.py](../../../particlegan/_axiom/critic.py)
- [particlegan/_axiom/loss.py](../../../particlegan/_axiom/loss.py)
- [particlegan/_axiom/transport.py](../../../particlegan/_axiom/transport.py)
- [particlegan/_axiom/optimizer.py](../../../particlegan/_axiom/optimizer.py)
- [particlegan/recipes.py](../../../particlegan/recipes.py)
- [configs/forge/ideas/axiom-v1.json](../../../configs/forge/ideas/axiom-v1.json)
- [configs/forge/ideas/axiom-v4.json](../../../configs/forge/ideas/axiom-v4.json)
- [configs/forge/ideas/axiom-v5.json](../../../configs/forge/ideas/axiom-v5.json)
- [configs/forge/studies/axiom-v4-disc-stab-study.json](../../../configs/forge/studies/axiom-v4-disc-stab-study.json)
- [configs/forge/studies/axiom-v5-disc-stab-rtx-study.json](../../../configs/forge/studies/axiom-v5-disc-stab-rtx-study.json)
- [reports/forge/studies/rtx-a6000-v14-v15-axiom-v5-energy-benchmark.json](../studies/rtx-a6000-v14-v15-axiom-v5-energy-benchmark.json)
- [configs/forge/studies/axiom-v4-dcgan-perf-study.json](../../../configs/forge/studies/axiom-v4-dcgan-perf-study.json)
- [configs/forge/studies/axiom-v4-four-laws-adherence-study.json](../../../configs/forge/studies/axiom-v4-four-laws-adherence-study.json)
- [reports/axiom/axiom-study.md](../../axiom/axiom-study.md)
- [reports/axiom/axiom-v4-failure-analysis.md](../../axiom/axiom-v4-failure-analysis.md)
- [reports/axiom/design-spec.md](../../axiom/design-spec.md)
- [reports/axiom/four-laws-benchmark.md](../../axiom/four-laws-benchmark.md)
- [reports/axiom/gap-analysis.md](../../axiom/gap-analysis.md)
- [reports/forge/records/readout-d83ce97f520f7668f39996df.json](../records/readout-d83ce97f520f7668f39996df.json)
- [reports/forge/records/readout-506977051c754e8f9694b117.json](../records/readout-506977051c754e8f9694b117.json)
- [reports/forge/records/readout-9066cb4353eb435be7819b0c.json](../records/readout-9066cb4353eb435be7819b0c.json)

</details>

Generated from one selected configuration per runtime. Recorded verdicts retain their original scientific contracts; grouping them under current views grants no new qualification.

## Performance

DCGAN on deterministic mock RGB data measures finite-update speed and memory. These separate performance-source receipts confer no image-quality, scientific qualification or default-promotion credit. Standard BatchNorm is retained in generator and critic; critic input gradients therefore include batch coupling. The shared critic uses a flattened 4×4 Linear scalar head for policy feature extraction; its module layout is fixed across recipes.

Synchronized wall time for one public trainer update, including its critic/generator/prior work; warmup, construction, mock-data generation, evaluation, GIFs and checkpoint writes are excluded.

Every cell is one run; timings are never pooled across devices or contention states. Compare only rows with the same task and matched key (source, runtime/dtype, physical device, initialization and batch streams). Unknown or contended observations are unpaired. Resolution progression changes the task, while each candidate keeps one global recipe. Images/s is B divided by full update time (one D and one G/prior update with separate real batches). Three warmup and ten measured updates give short-window median/p95 measurements; long-horizon policy costs and component phase times remain unknown.

[Compact performance evidence index](../scaling-performance.json) · [Protocol and bounded reproduction](../../../docs/forge-scaling-performance.md)

This registration covers 11 complete recipes. Historical alternatives outside its registered family roster add no missing benchmark cells. A changed selected recipe within a registered family remains unknown until measured.

No current selected-recipe update timings are measured. Missing timing cells remain **unknown**.

<a name="cohort-cuda-42a130a78fc3"></a>

## Current benchmark

Runtime: **cuda**. Selected configuration: [axiom-v5](../../../configs/forge/ideas/axiom-v5.json).

Comparison policy: discriminator_stability revision 9, **tier 2**. Actual executed-policy qualification: **tier 1**, discriminator_stability revision 20 (FAIL). These are separate policy results; no qualification reuse.

<details>
<summary>Configuration, source and runtime provenance</summary>

Source digest: `876222b5dde8c803f22ead52d320baf4ba333d06ed782ed440b3ddb31eaf0ded`. Candidate revision: `db04aaf2adc95c601b002da64bfd3061311b14ef2ce348cc9201370b2f5304d2`. Runtime cohort: `c0b7b1584c3ec53183a6750edf072fa1c17b6f60ee9edaeaa5de1f7e722feecc`.

[Frozen numerical evidence](../technique-evidence/4e16a05f67faff70b57862e7894146f07d48f3390613b1d3b287ce461e77276c.json) · [Complete recipe, prior, initialization and sampling bindings](../technique-inventory.json)

Selection: current_measurement. Promote axiom-v5 as the selected axiom configuration following ordinary clean-commit discriminator_stability CUDA measurement on CUDA (6/6 projected Tier 1 PASS; 46/60 executed tasks PASS; honest numerical failures: model_ae_ddgan_gaussian_chain, model_ddgan_bimodal_chain). Actual executed-policy qualification and comparison-policy projection retain their separate source-bound proofs; screening calibration remains BLOCKED under criteria-v1.json and this pin carries no calibrated default_adoption claim.

</details>

Complete current Tier 1 measurement in: discriminator_stability. PASS and FAIL are both measured outcomes; other cohorts retain their own required cells.

| View | Tier 1 tests | Tier 2 tests | Tier 3 tests | Tier 4 tests | Total distinct tests | Held (measured, not counted) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous) | [3/5 (2 not run)](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1) | [10/11 (1 not run)](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) | [0/2 (2 not run)](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-3) | [0/0](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-4) | [13/18 (5 not run)](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous) | — |
| [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability) | [9/11 (2 not run)](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | [15/22 (7 not run)](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | [0/3 (3 not run)](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-3) | [0/0](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | [24/36 (12 not run)](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability) | [3/22 (17 not run, 2 incompatible)](axiom.md#cohort-cuda-42a130a78fc3-held) |
| [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison) | [2/4 (2 not run)](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1) | [10/11 (1 not run)](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) | [0/1 (1 not run)](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-3) | [0/0](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-4) | [12/16 (4 not run)](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison) | — |
| [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer) | [2/4 (2 not run)](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1) | [10/11 (1 not run)](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) | [0/1 (1 not run)](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-3) | [0/0](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-4) | [12/16 (4 not run)](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer) | — |
| [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage) | [2/4 (2 not run)](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) | [10/11 (1 not run)](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | [0/0](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-3) | [0/0](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-4) | [12/15 (3 not run)](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage) | — |

With run-attempt coverage, not run means no attempt; incompatible means a constructor refusal; blocked means a missing required artifact; diagnostic attempts retain separate-runtime outcomes. Other cohorts retain their recorded missing/preflight counts. All remain in the required denominator. PASS and FAIL both count as executed. Attempted errors retain their status and cause; changes to today's test definition are shown separately from execution coverage.

<a name="cohort-cuda-42a130a78fc3-tier-1"></a>

### Tier 1 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](axiom.md#cohort-cuda-42a130a78fc3-experiment-clockfree_audit_measurement_v1) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | PASS | changed since run |
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1), [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |
| [img_stripes2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1), [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) | PASS | matches recorded run |
| [interp_sparse_arc](axiom.md#cohort-cuda-42a130a78fc3-experiment-interp_sparse_arc) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | PASS | changed since run |
| [model_ae_gan_multimodal](axiom.md#cohort-cuda-42a130a78fc3-experiment-model_ae_gan_multimodal) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | PASS | changed since run |
| [model_ae_reconstruction](axiom.md#cohort-cuda-42a130a78fc3-experiment-model_ae_reconstruction) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | PASS | changed since run |
| [model_vae_categorical](axiom.md#cohort-cuda-42a130a78fc3-experiment-model_vae_categorical) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | PASS | changed since run |
| [model_vae_hard](axiom.md#cohort-cuda-42a130a78fc3-experiment-model_vae_hard) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | PASS | changed since run |
| [ring16_acquisition_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1), [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](axiom.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_scale_mass_8x) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | PASS | changed since run |
| [zero_tanh_smoke](axiom.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1), [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) | PASS | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [t3_iso_beyond_horizon_init](axiom.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-42a130a78fc3-tier-2"></a>

### Tier 2 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_gaussian_chain_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ae_ddgan_gaussian_chain_v2) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [bn_dcgan_rgb32_b256_diagnostic](axiom.md#cohort-cuda-42a130a78fc3-experiment-bn_dcgan_rgb32_b256_diagnostic) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [bytegan_hypercube8](axiom.md#cohort-cuda-42a130a78fc3-experiment-bytegan_hypercube8) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | PASS | changed since run |
| [ddgan_bimodal_chain_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ddgan_bimodal_chain_v2) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ddgan_gaussian_chain_v2) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](axiom.md#cohort-cuda-42a130a78fc3-experiment-five_word_joint_smoke_1800s) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_pure_adversarial_codim1) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |
| [grid100](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | PASS | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | PASS | matches recorded run |
| [img_blobs4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_blobs4) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | PASS | matches recorded run |
| [img_intensity2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_intensity2) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | PASS | matches recorded run |
| [interp_img_patch_shift](axiom.md#cohort-cuda-42a130a78fc3-experiment-interp_img_patch_shift) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | PASS | changed since run |
| [interp_saddle_barycentric](axiom.md#cohort-cuda-42a130a78fc3-experiment-interp_saddle_barycentric) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | PASS | changed since run |
| [nash_overpowered_critic_ring16](axiom.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_critic_ring16) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](axiom.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_generator_ring16) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | PASS | matches recorded run |
| [rotated100](axiom.md#cohort-cuda-42a130a78fc3-experiment-rotated100) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | PASS | matches recorded run |
| [staggered100](axiom.md#cohort-cuda-42a130a78fc3-experiment-staggered100) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_anisotropic](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_anisotropic) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_overlap](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_overlap) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_spiral](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_spiral) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | PASS | matches recorded run |
| [vector_unequal_mass_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | UNKNOWN | recorded definition unavailable |
| [vector_unequal_width](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_width) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2), [quality_coverage](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) | PASS | matches recorded run |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ae_ddgan_bimodal_chain_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-42a130a78fc3-tier-3"></a>

### Tier 3 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |
| [five_word_joint_hold_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-five_word_joint_hold_v2) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-3) | UNKNOWN | recorded definition unavailable |
| [grid100_14k](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_14k) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-3), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-3) | DIAG_PASS | recorded definition unavailable |
| [ring_extension_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring_extension_v2) | [clockfree_continuous](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-3), [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-3), [formulation_comparison](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-3), [host_profile_transfer](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-3) | UNKNOWN | recorded definition unavailable |

<a name="cohort-cuda-42a130a78fc3-tier-4"></a>

### Tier 4 across views

Shared experiments appear once in this list; the family numerator/denominator count their view requirements.

| Experiment | Required by | Recorded result | Test definition |
| --- | --- | --- | --- |

Held at this tier (measured and shown, not counted):

| Experiment | Held in | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_bigan_dictionary](axiom.md#cohort-cuda-42a130a78fc3-experiment-bytegan_bigan_dictionary) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | changed since run |
| [cgan_overlapping_classes](axiom.md#cohort-cuda-42a130a78fc3-experiment-cgan_overlapping_classes) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | BLOCKED | changed since run |
| [fl_law1_aniso_unequal_modes](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | DIAG_PASS | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_noisy_atomic_codebook_v2) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law3_highd_orphan_d32_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law41_trust_rare1pct_tanh](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law41_trust_rare1pct_tanh) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law42_swap_deep_critic_16l) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law44_two_scale_stationary) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_tanh) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | matches recorded run |
| [img_bars4_residual16_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_bars4_residual16_v2) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [model_misgan_four_mode](axiom.md#cohort-cuda-42a130a78fc3-experiment-model_misgan_four_mode) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](axiom.md#cohort-cuda-42a130a78fc3-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | PASS | matches recorded run |
| [precision_gaussian_mxfp8](axiom.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_mxfp8) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | PASS | matches recorded run |
| [precision_gaussian_nvfp4](axiom.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_nvfp4) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | PASS | matches recorded run |
| [ring16_bigan_continuous](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring16_bigan_continuous) | [discriminator_stability](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | BLOCKED | changed since run |

<a name="cohort-cuda-42a130a78fc3-held"></a>

### Held tests (still measured)

These tests keep running and keep this recipe's recorded result, but they do not count toward its totals or qualification. Each counts again once its re-entry rule is met.

| Experiment | Held in | Recorded result | Reason | Summary | Re-entry rule |
| --- | --- | --- | --- | --- | --- |
| [t3_iso_beyond_horizon_init](axiom.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_beyond_horizon_init) | [discriminator_stability / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Law 3B beyond-horizon initialization probe: 128-particle zero-sigma cloud initialized on +-1.5 e_1 (init.KEEP, G=Identity, smooth SiLU critic) must acquire all 4 modes (+-1.5 e_1, +-1.5 e_2) in R^4 from step 1. | — |
| [ae_ddgan_bimodal_chain_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ae_ddgan_bimodal_chain_v2) | [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Oracle-free 2-mode AE + 4-step reverse diffusion chain (47 bounds, min_stable=1, 900s cap); stretch until baselined by one global recipe. | Promote to Tier 2 Required once one unchanged global recipe confirms oracle-free passability alongside all counted tiers. |
| [bytegan_bigan_dictionary](axiom.md#cohort-cuda-42a130a78fc3-experiment-bytegan_bigan_dictionary) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | Can a joint BiGAN (G, E, D) with 256 zero-sigma ParticlePrior codes learn a bidirectional 1-to-1 byte dictionary over {-1, +1}^8 with exact generation, byte reconstruction, and particle indexing? | Consider counted status only after independent calibration and one global recipe that passes bidirectional 256-byte dictionary lookup while retaining every counted pass. |
| [cgan_overlapping_classes](axiom.md#cohort-cuda-42a130a78fc3-experiment-cgan_overlapping_classes) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | BLOCKED | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Mirza-Osindero concat vs Miyato-Koyama projection cGAN on 4 overlapping annular rings testing class separability. | — |
| [fl_law1_aniso_unequal_modes](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_aniso_unequal_modes) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8-mode 10:1 rotated anisotropic ellipses with 4:1 mass skew and batch size 16 testing Law 1A local metric. | — |
| [fl_law1_highd_rank_d32_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_highd_rank_d32_v2) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 full-rank Gaussian covariance (P=512) testing Law 1A anisotropic sketching. | — |
| [fl_law1_noisy_atomic_codebook_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_noisy_atomic_codebook_v2) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 64-atom noisy Zipf hex codebook (P=160, sigma_prior=0.010) testing Law 1B discrete-continuous phase continuity. | — |
| [fl_law2_groupnorm_and_vit_sprites_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 32x32x3 RGB 4-class sprites with ResNet+GroupNorm generator and ViT SDPA critic over 1,600 steps. | — |
| [fl_law3_highd_orphan_d32_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_highd_orphan_d32_v2) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Haar-rotated R^32 target with 8% distant orphan isolating Law 3A high-dimensional transport. | — |
| [fl_law41_trust_rare1pct_tanh](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law41_trust_rare1pct_tanh) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 5-mode target with 1% rare mode inside saturating 3*tanh rail testing Law 4.1/4.3 trust control. | — |
| [fl_law42_deep_resbn_and_conv1x1_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 64-mode R^128 8-block ResBN paired with 4D Conv1x1 isomorphic twin checking absolute SW1 parity <= 0.015. | — |
| [fl_law42_swap_deep_critic_16l](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law42_swap_deep_critic_16l) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8-ring with shallow 3-layer generator versus deep 16-layer skip-free critic testing Law 4.2 depth asymmetry. | — |
| [fl_law44_two_scale_stationary](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law44_two_scale_stationary) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary Law 4.4 two-scale equivariance probe: two independent 2D 4-mode stationary runs at s_low=1e-5 and s_high=1e4 (1e9x span, zero mid-run shocks) under one unchanged global recipe. | — |
| [grid100_mlp16_10k](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Calibrated 10,000-step 16-layer skip-free unnormalized MLP generator on the 100-mode grid100 target. | — |
| [grid100_res16_scaled_tanh_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_scaled_tanh_v2) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Clean un-neutered 1/sqrt(14) branch-scaled 16-layer ResNet with LayerNorm and exact-autograd TanhRailGuard on grid100. | — |
| [grid100_res16_tanh](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_tanh) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Unscaled identity-skip 16-layer residual MLP with bounded 5.25*tanh output on the 100-mode grid100 target. | — |
| [img_bars4_residual16_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_bars4_residual16_v2) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 4-bar 8x8 Conv2d image task with nearest-upsample residual16 architecture transfer sentinel. | — |
| [model_misgan_four_mode](axiom.md#cohort-cuda-42a130a78fc3-experiment-model_misgan_four_mode) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | UNKNOWN | stretch: frontier stretch benchmark beyond the required suite | Stationary 8D 4-mode incomplete-data MisGAN with stochastic neural imputer and zero ppost fallback (Law 5). | — |
| [nash_unequal_width_hostile_imbalance](axiom.md#cohort-cuda-42a130a78fc3-experiment-nash_unequal_width_hostile_imbalance) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | Can one global recipe recover all 4 heteroscedastic unequal-width Gaussian modes (sigma in {0.07, 0.12, 0.20, 0.30}) and core covariances under >600x critic overcapacity and hostile initialization? | Consider counted status only after independent calibration and one global recipe that passes unequal-width hostile-imbalance recovery while retaining every counted pass. |
| [precision_gaussian_mxfp8](axiom.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_mxfp8) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format MXFP8 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [precision_gaussian_nvfp4](axiom.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_nvfp4) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | PASS | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | Can one unchanged family recipe learn the scalar Gaussian with Blackwell-format NVFP4 software-reference training arithmetic? | Consider counted status only after native parity, independent calibration and a global recipe that retains every counted pass. |
| [ring16_bigan_continuous](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring16_bigan_continuous) | [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) | BLOCKED | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | Stationary 16-mode continuous MoGParticlePrior joint BiGAN (G, E, D) testing continuous generation and reconstruction. | — |

<a name="cohort-cuda-42a130a78fc3-bcap_convolution_images"></a>

## bcap_convolution_images

**bcap_convolution_images — revision 1**. [View declaration](../../../configs/forge/views/bcap_convolution_images.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Four source-bound image diagnostics do not qualify a new source or adopt public defaults.

<a name="cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [img_stripes2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | diagnostic | PASS | matches recorded run |
| [img_blobs4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_blobs4) | diagnostic | PASS | matches recorded run |
| [img_intensity2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_intensity2) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bn_dcgan_b256_diagnostic"></a>

## bn_dcgan_b256_diagnostic

**bn_dcgan_b256_diagnostic — revision 1**. [View declaration](../../../configs/forge/views/bn_dcgan_b256_diagnostic.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-42a130a78fc3-bn_dcgan_b256_diagnostic-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bn_dcgan_rgb32_b256_diagnostic](axiom.md#cohort-cuda-42a130a78fc3-experiment-bn_dcgan_rgb32_b256_diagnostic) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-bn_dcgan_b256_diagnostic-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bn_dcgan_b256_diagnostic-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bn_dcgan_b256_diagnostic-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bytegan_stretch"></a>

## bytegan_stretch

**bytegan_stretch — revision 1**. [View declaration](../../../configs/forge/views/bytegan_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two zero-sigma 256-byte codebook stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-42a130a78fc3-bytegan_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [bytegan_hypercube8](axiom.md#cohort-cuda-42a130a78fc3-experiment-bytegan_hypercube8) | diagnostic | PASS | changed since run |
| [bytegan_bigan_dictionary](axiom.md#cohort-cuda-42a130a78fc3-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | changed since run |

</details>

<a name="cohort-cuda-42a130a78fc3-bytegan_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bytegan_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-bytegan_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-clockfree_continuous"></a>

## clockfree_continuous

**clockfree_continuous — revision 6**. [View declaration](../../../configs/forge/views/clockfree_continuous.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **5 / 11 / 2 / 0**.

Calibration: **provisional**. Phase D historical calibration remains required

Additional eligibility requirements:

- Capability: named_rng
- Capability: checkpoint
- Claim learning: clockfree
- Claim shared_settings: True

<a name="cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (5 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](axiom.md#cohort-cuda-42a130a78fc3-experiment-clockfree_audit_measurement_v1) | required | PASS | changed since run |
| [ring16_acquisition_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](axiom.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_intensity2) | required | PASS | matches recorded run |
| [img_blobs4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_blobs4) | required | PASS | matches recorded run |
| [grid100](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](axiom.md#cohort-cuda-42a130a78fc3-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](axiom.md#cohort-cuda-42a130a78fc3-experiment-staggered100) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-clockfree_continuous-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |
| [grid100_14k](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_14k) | required | DIAG_PASS | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-clockfree_continuous-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-dcgan_performance"></a>

## dcgan_performance

**dcgan_performance — revision 2**. [View declaration](../../../configs/forge/views/dcgan_performance.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-42a130a78fc3-dcgan_performance-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [dcgan_performance_r64](axiom.md#cohort-cuda-42a130a78fc3-experiment-dcgan_performance_r64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_r256](axiom.md#cohort-cuda-42a130a78fc3-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_b64](axiom.md#cohort-cuda-42a130a78fc3-experiment-dcgan_performance_b64) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [dcgan_performance_w128](axiom.md#cohort-cuda-42a130a78fc3-experiment-dcgan_performance_w128) | diagnostic | DIAG_PASS | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-dcgan_performance-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-dcgan_performance-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-dcgan_performance-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-discriminator_stability"></a>

## discriminator_stability

**discriminator_stability — revision 21**. [View declaration](../../../configs/forge/views/discriminator_stability.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **11 / 22 / 3 / 0**. Held counts (measured and shown, not counted): **1 / 1 / 0 / 20**.

Calibration: **provisional**. Revision9 recipe-owned prior comparisons are provisional and require bounded calibration before scientific default adoption. Archived task declarations and gates retain their original identities.

<a name="cohort-cuda-42a130a78fc3-discriminator_stability-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](axiom.md#cohort-cuda-42a130a78fc3-experiment-clockfree_audit_measurement_v1) | required | PASS | changed since run |
| [t3_iso_scale_mass_8x](axiom.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_scale_mass_8x) | required | PASS | changed since run |
| [model_ae_gan_multimodal](axiom.md#cohort-cuda-42a130a78fc3-experiment-model_ae_gan_multimodal) | required | PASS | changed since run |
| [model_vae_categorical](axiom.md#cohort-cuda-42a130a78fc3-experiment-model_vae_categorical) | required | PASS | changed since run |
| [interp_sparse_arc](axiom.md#cohort-cuda-42a130a78fc3-experiment-interp_sparse_arc) | required | PASS | changed since run |
| [ring16_acquisition_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | required | PASS | matches recorded run |
| [model_vae_hard](axiom.md#cohort-cuda-42a130a78fc3-experiment-model_vae_hard) | required | PASS | changed since run |
| [model_ae_reconstruction](axiom.md#cohort-cuda-42a130a78fc3-experiment-model_ae_reconstruction) | required | PASS | changed since run |
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](axiom.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |
| [t3_iso_beyond_horizon_init](axiom.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_beyond_horizon_init) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-discriminator_stability-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (23 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_intensity2) | required | PASS | matches recorded run |
| [img_blobs4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_blobs4) | required | PASS | matches recorded run |
| [grid100](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](axiom.md#cohort-cuda-42a130a78fc3-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](axiom.md#cohort-cuda-42a130a78fc3-experiment-staggered100) | required | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](axiom.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_generator_ring16) | required | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](axiom.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_critic_ring16) | required | PASS | matches recorded run |
| [fl_law2_pure_adversarial_codim1](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_pure_adversarial_codim1) | required | UNKNOWN | recorded definition unavailable |
| [bytegan_hypercube8](axiom.md#cohort-cuda-42a130a78fc3-experiment-bytegan_hypercube8) | required | PASS | changed since run |
| [interp_img_patch_shift](axiom.md#cohort-cuda-42a130a78fc3-experiment-interp_img_patch_shift) | required | PASS | changed since run |
| [interp_saddle_barycentric](axiom.md#cohort-cuda-42a130a78fc3-experiment-interp_saddle_barycentric) | required | PASS | changed since run |
| [bn_dcgan_rgb32_b256_diagnostic](axiom.md#cohort-cuda-42a130a78fc3-experiment-bn_dcgan_rgb32_b256_diagnostic) | required | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](axiom.md#cohort-cuda-42a130a78fc3-experiment-five_word_joint_smoke_1800s) | required | UNKNOWN | recorded definition unavailable |
| [ddgan_gaussian_chain_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ddgan_gaussian_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [ddgan_bimodal_chain_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ddgan_bimodal_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_gaussian_chain_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ae_ddgan_gaussian_chain_v2) | required | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_bimodal_chain_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ae_ddgan_bimodal_chain_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-discriminator_stability-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |
| [five_word_joint_hold_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-five_word_joint_hold_v2) | required | UNKNOWN | recorded definition unavailable |
| [grid100_14k](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_14k) | required | DIAG_PASS | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-discriminator_stability-tier-4"></a>

### Tier 4

<details>
<summary>Tier 4 assignments (21 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [fl_law41_trust_rare1pct_tanh](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law41_trust_rare1pct_tanh) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law42_swap_deep_critic_16l) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law3_highd_orphan_d32_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_highd_orphan_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [nash_unequal_width_hostile_imbalance](axiom.md#cohort-cuda-42a130a78fc3-experiment-nash_unequal_width_hostile_imbalance) | [stretch: frontier stretch benchmark beyond the required suite](../studies/t4-imbalance-nash.md#nash_unequal_width_hostile_imbalance) | PASS | matches recorded run |
| [bytegan_bigan_dictionary](axiom.md#cohort-cuda-42a130a78fc3-experiment-bytegan_bigan_dictionary) | [stretch: frontier stretch benchmark beyond the required suite](../bytegan-stretch/README.md#bytegan_bigan_dictionary) | UNKNOWN | changed since run |
| [fl_law1_noisy_atomic_codebook_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_noisy_atomic_codebook_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_highd_rank_d32_v2) | stretch: frontier stretch benchmark beyond the required suite | DIAG_PASS | recorded definition unavailable |
| [grid100_mlp16_10k](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_tanh) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | UNKNOWN | matches recorded run |
| [fl_law42_deep_resbn_and_conv1x1_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [fl_law1_aniso_unequal_modes](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_aniso_unequal_modes) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [grid100_res16_scaled_tanh_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_scaled_tanh_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [precision_gaussian_fp32](axiom.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_fp32) | diagnostic | PASS | matches recorded run |
| [precision_gaussian_mxfp8](axiom.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_mxfp8) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | PASS | matches recorded run |
| [precision_gaussian_nvfp4](axiom.md#cohort-cuda-42a130a78fc3-experiment-precision_gaussian_nvfp4) | [stretch: frontier stretch benchmark beyond the required suite](../precision-stretch/README.md#precision-stretch) | PASS | matches recorded run |
| [img_bars4_residual16_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_bars4_residual16_v2) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [cgan_overlapping_classes](axiom.md#cohort-cuda-42a130a78fc3-experiment-cgan_overlapping_classes) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | BLOCKED | changed since run |
| [model_misgan_four_mode](axiom.md#cohort-cuda-42a130a78fc3-experiment-model_misgan_four_mode) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |
| [ring16_bigan_continuous](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring16_bigan_continuous) | [stretch: frontier stretch benchmark beyond the required suite](../test-dispositions-20261015/README.md#unresolved) | BLOCKED | changed since run |
| [fl_law44_two_scale_stationary](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law44_two_scale_stationary) | stretch: frontier stretch benchmark beyond the required suite | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-formulation_comparison"></a>

## formulation_comparison

**formulation_comparison — revision 4**. [View declaration](../../../configs/forge/views/formulation_comparison.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 1 / 0**.

Calibration: **provisional**. Host-profile transfer and full current-cohort positive/negative reference calibration remain required; no archived pass is imported.

<a name="cohort-cuda-42a130a78fc3-formulation_comparison-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](axiom.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-formulation_comparison-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_intensity2) | required | PASS | matches recorded run |
| [img_blobs4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_blobs4) | required | PASS | matches recorded run |
| [grid100](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](axiom.md#cohort-cuda-42a130a78fc3-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](axiom.md#cohort-cuda-42a130a78fc3-experiment-staggered100) | required | PASS | matches recorded run |
| [img_bars4_residual16_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-formulation_comparison-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-formulation_comparison-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-four-laws-adherence-v2"></a>

## four-laws-adherence-v2

**four-laws-adherence-v2 — revision 2**. [View declaration](../../../configs/forge/views/four-laws-adherence-v2.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Four Laws Adherence v2 diagnostic suite combines 17 stationary Forge anchors (upgrading ae_ddgan_gaussian_chain_v2, grid100_mlp16_10k, ring_extension_v2, and stationary t3_iso_beyond_horizon_init, plus 2 prerequisite smoke dependencies) with 10 clean stationary public-API dynamical falsification probes targeting Laws 1-4 (replacing mid-run fl_law44_scale_shock with stationary two-scale fl_law44_two_scale_stationary). Supplies research diagnostic telemetry only; preserves four-laws-adherence-v1 and all historical v1 receipts untouched.

<a name="cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (29 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [zero_tanh_smoke](axiom.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [staggered100](axiom.md#cohort-cuda-42a130a78fc3-experiment-staggered100) | diagnostic | PASS | matches recorded run |
| [bytegan_hypercube8](axiom.md#cohort-cuda-42a130a78fc3-experiment-bytegan_hypercube8) | diagnostic | PASS | changed since run |
| [bytegan_bigan_dictionary](axiom.md#cohort-cuda-42a130a78fc3-experiment-bytegan_bigan_dictionary) | diagnostic | UNKNOWN | changed since run |
| [interp_sparse_arc](axiom.md#cohort-cuda-42a130a78fc3-experiment-interp_sparse_arc) | diagnostic | PASS | changed since run |
| [interp_saddle_barycentric](axiom.md#cohort-cuda-42a130a78fc3-experiment-interp_saddle_barycentric) | diagnostic | PASS | changed since run |
| [fl_law1_aniso_unequal_modes](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_aniso_unequal_modes) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_noisy_atomic_codebook_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_noisy_atomic_codebook_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law1_highd_rank_d32_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law1_highd_rank_d32_v2) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [img_bars4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | diagnostic | PASS | matches recorded run |
| [img_stripes2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_critic_ring16](axiom.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_critic_ring16) | diagnostic | PASS | matches recorded run |
| [dcgan_performance_r256](axiom.md#cohort-cuda-42a130a78fc3-experiment-dcgan_performance_r256) | diagnostic | DIAG_PASS | recorded definition unavailable |
| [fl_law2_pure_adversarial_codim1](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_pure_adversarial_codim1) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law2_groupnorm_and_vit_sprites_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law2_groupnorm_and_vit_sprites_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [t3_iso_scale_mass_8x](axiom.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_scale_mass_8x) | diagnostic | PASS | changed since run |
| [t3_iso_beyond_horizon_init](axiom.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ring_extension_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring_extension_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [ae_ddgan_gaussian_chain_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ae_ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law3_highd_orphan_d32_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law3_highd_orphan_d32_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | matches recorded run |
| [clockfree_audit_measurement_v1](axiom.md#cohort-cuda-42a130a78fc3-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | changed since run |
| [fl_law41_trust_rare1pct_tanh](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law41_trust_rare1pct_tanh) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law42_swap_deep_critic_16l](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law42_swap_deep_critic_16l) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law42_deep_resbn_and_conv1x1_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law42_deep_resbn_and_conv1x1_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [fl_law44_two_scale_stationary](axiom.md#cohort-cuda-42a130a78fc3-experiment-fl_law44_two_scale_stationary) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-host_profile_transfer"></a>

## host_profile_transfer

**host_profile_transfer — revision 7**. [View declaration](../../../configs/forge/views/host_profile_transfer.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 1 / 0**.

Calibration: **provisional**. Host-profile transfer and full current-cohort positive/negative reference calibration remain required; no archived pass is imported.

<a name="cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](axiom.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (12 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_intensity2) | required | PASS | matches recorded run |
| [img_blobs4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_blobs4) | required | PASS | matches recorded run |
| [grid100](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](axiom.md#cohort-cuda-42a130a78fc3-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](axiom.md#cohort-cuda-42a130a78fc3-experiment-staggered100) | required | PASS | matches recorded run |
| [img_bars4_residual16_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_bars4_residual16_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-host_profile_transfer-tier-3"></a>

### Tier 3

<details>
<summary>Tier 3 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring_extension_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring_extension_v2) | required | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-host_profile_transfer-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-misgan-bispf-research-v1"></a>

## misgan-bispf-research-v1

**misgan-bispf-research-v1 — revision 2**. [View declaration](../../../configs/forge/views/misgan-bispf-research-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Scoped research diagnostic; no ordinary qualification or default adoption.

<a name="cohort-cuda-42a130a78fc3-misgan-bispf-research-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (1 test)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [model_misgan_four_mode](axiom.md#cohort-cuda-42a130a78fc3-experiment-model_misgan_four_mode) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-misgan-bispf-research-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-misgan-bispf-research-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-misgan-bispf-research-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-particle_interpolation_stretch"></a>

## particle_interpolation_stretch

**particle_interpolation_stretch — revision 1**. [View declaration](../../../configs/forge/views/particle_interpolation_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Three zero-sigma particle interpolation stretch toys do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-42a130a78fc3-particle_interpolation_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [interp_sparse_arc](axiom.md#cohort-cuda-42a130a78fc3-experiment-interp_sparse_arc) | diagnostic | PASS | changed since run |
| [interp_img_patch_shift](axiom.md#cohort-cuda-42a130a78fc3-experiment-interp_img_patch_shift) | diagnostic | PASS | changed since run |
| [interp_saddle_barycentric](axiom.md#cohort-cuda-42a130a78fc3-experiment-interp_saddle_barycentric) | diagnostic | PASS | changed since run |

</details>

<a name="cohort-cuda-42a130a78fc3-particle_interpolation_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-particle_interpolation_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-particle_interpolation_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-quality_coverage"></a>

## quality_coverage

**quality_coverage — revision 5**. [View declaration](../../../configs/forge/views/quality_coverage.json).

Qualification requires every required experiment to pass, with all lower tiers and task dependencies passed first. Required counts (Tier 1 / 2 / 3 / 4): **4 / 11 / 0 / 0**.

Calibration: **provisional**. Phase D historical calibration remains required

<a name="cohort-cuda-42a130a78fc3-quality_coverage-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (4 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [ring16_acquisition_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2) | required | UNKNOWN | recorded definition unavailable |
| [img_stripes2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_stripes2) | required | PASS | matches recorded run |
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | required | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](axiom.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-quality_coverage-tier-2"></a>

### Tier 2

<details>
<summary>Tier 2 assignments (11 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [vector_unequal_width](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_width) | required | PASS | matches recorded run |
| [vector_anisotropic](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_anisotropic) | required | PASS | matches recorded run |
| [vector_overlap](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_overlap) | required | PASS | matches recorded run |
| [vector_unequal_mass_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2) | required | UNKNOWN | recorded definition unavailable |
| [vector_spiral](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_spiral) | required | PASS | matches recorded run |
| [img_bars4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | required | PASS | matches recorded run |
| [img_intensity2](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_intensity2) | required | PASS | matches recorded run |
| [img_blobs4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_blobs4) | required | PASS | matches recorded run |
| [grid100](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100) | required | PASS | matches recorded run |
| [rotated100](axiom.md#cohort-cuda-42a130a78fc3-experiment-rotated100) | required | PASS | matches recorded run |
| [staggered100](axiom.md#cohort-cuda-42a130a78fc3-experiment-staggered100) | required | PASS | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-quality_coverage-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-quality_coverage-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-r4-occam-ablation-v1"></a>

## r4-occam-ablation-v1

**r4-occam-ablation-v1 — revision 2**. [View declaration](../../../configs/forge/views/r4-occam-ablation-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Fourteen surgical probes plus two prerequisite smoke tasks form a bounded single-factor knockout diagnostic view isolating irreducible Laws 1-4 mechanisms vs redundant epicycles; supplies no ordinary qualification or default-adoption credit.

<a name="cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (14 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [gaussian1d_smoke_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [zero_tanh_smoke](axiom.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [ring16_acquisition_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [vector_unequal_width](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_width) | diagnostic | PASS | matches recorded run |
| [vector_unequal_mass_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [img_bars4](axiom.md#cohort-cuda-42a130a78fc3-experiment-img_bars4) | diagnostic | PASS | matches recorded run |
| [grid100](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [ddgan_gaussian_chain_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-ddgan_gaussian_chain_v2) | diagnostic | UNKNOWN | recorded definition unavailable |
| [five_word_joint_smoke_1800s](axiom.md#cohort-cuda-42a130a78fc3-experiment-five_word_joint_smoke_1800s) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_mlp16_10k](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [nash_overpowered_critic_ring16](axiom.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_critic_ring16) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](axiom.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_generator_ring16) | diagnostic | PASS | matches recorded run |
| [t3_iso_scale_mass_8x](axiom.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_scale_mass_8x) | diagnostic | PASS | changed since run |
| [t3_iso_beyond_horizon_init](axiom.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t3_causal_isolation_stretch"></a>

## t3_causal_isolation_stretch

**t3_causal_isolation_stretch — revision 2**. [View declaration](../../../configs/forge/views/t3_causal_isolation_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two Theory-1-free, Theory-2-verified causal isolation stretch probes do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-42a130a78fc3-t3_causal_isolation_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [t3_iso_scale_mass_8x](axiom.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_scale_mass_8x) | diagnostic | PASS | changed since run |
| [t3_iso_beyond_horizon_init](axiom.md#cohort-cuda-42a130a78fc3-experiment-t3_iso_beyond_horizon_init) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-t3_causal_isolation_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t3_causal_isolation_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t3_causal_isolation_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t4-strange-architectures-v1"></a>

## t4-strange-architectures-v1

**t4-strange-architectures-v1 — revision 2**. [View declaration](../../../configs/forge/views/t4-strange-architectures-v1.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **undeclared**. Calibration and robustness are separate from recorded task passes.

<a name="cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (6 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [clockfree_audit_measurement_v1](axiom.md#cohort-cuda-42a130a78fc3-experiment-clockfree_audit_measurement_v1) | diagnostic | PASS | changed since run |
| [zero_tanh_smoke](axiom.md#cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke) | diagnostic | PASS | matches recorded run |
| [grid100](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100) | diagnostic | PASS | matches recorded run |
| [grid100_mlp16_10k](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k) | diagnostic | UNKNOWN | recorded definition unavailable |
| [grid100_res16_tanh](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_tanh) | diagnostic | UNKNOWN | matches recorded run |
| [grid100_res16_scaled_tanh_v2](axiom.md#cohort-cuda-42a130a78fc3-experiment-grid100_res16_scaled_tanh_v2) | diagnostic | UNKNOWN | recorded definition unavailable |

</details>

<a name="cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch"></a>

## t4_imbalance_nash_stretch

**t4_imbalance_nash_stretch — revision 1**. [View declaration](../../../configs/forge/views/t4_imbalance_nash_stretch.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Three severe G/D capacity-imbalance and hostile non-complementary initialization stretch tasks do not establish whole-suite screen calibration or default adoption.

<a name="cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (3 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [nash_overpowered_critic_ring16](axiom.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_critic_ring16) | diagnostic | PASS | matches recorded run |
| [nash_overpowered_generator_ring16](axiom.md#cohort-cuda-42a130a78fc3-experiment-nash_overpowered_generator_ring16) | diagnostic | PASS | matches recorded run |
| [nash_unequal_width_hostile_imbalance](axiom.md#cohort-cuda-42a130a78fc3-experiment-nash_unequal_width_hostile_imbalance) | diagnostic | PASS | matches recorded run |

</details>

<a name="cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-vaegan_coverage"></a>

## vaegan_coverage

**vaegan_coverage — revision 1**. [View declaration](../../../configs/forge/views/vaegan_coverage.json).

Diagnostic-only view; its outcomes are excluded from the family totals and grant no qualification.

Calibration: **provisional**. Two toy gates do not establish screen calibration or whole-suite adoption.

<a name="cohort-cuda-42a130a78fc3-vaegan_coverage-tier-1"></a>

### Tier 1

<details>
<summary>Tier 1 assignments (2 tests)</summary>

| Experiment | Role | Recorded result | Test definition |
| --- | --- | --- | --- |
| [model_vae_hard](axiom.md#cohort-cuda-42a130a78fc3-experiment-model_vae_hard) | diagnostic | PASS | changed since run |
| [model_vae_categorical](axiom.md#cohort-cuda-42a130a78fc3-experiment-model_vae_categorical) | diagnostic | PASS | changed since run |

</details>

<a name="cohort-cuda-42a130a78fc3-vaegan_coverage-tier-2"></a>

### Tier 2

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-vaegan_coverage-tier-3"></a>

### Tier 3

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-vaegan_coverage-tier-4"></a>

### Tier 4

No experiments assigned.

<a name="cohort-cuda-42a130a78fc3-experiments"></a>

## Experiment metrics and pass criteria

One evidence entry per experiment is shared by its view rows. Test-definition changes describe differences from the recorded run, independently of whether it was executed. Earlier verdicts are preserved.

<a name="cohort-cuda-42a130a78fc3-experiment-ae_ddgan_bimodal_chain_v2"></a>

### ae_ddgan_bimodal_chain_v2

**ae_ddgan_bimodal_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2).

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

<a name="cohort-cuda-42a130a78fc3-experiment-ae_ddgan_gaussian_chain_v2"></a>

### ae_ddgan_gaussian_chain_v2

**ae_ddgan_gaussian_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ae_ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ae_ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-bn_dcgan_rgb32_b256_diagnostic"></a>

### bn_dcgan_rgb32_b256_diagnostic

**bn_dcgan_rgb32_b256_diagnostic: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/bn_dcgan_rgb32_b256_diagnostic.json) · [Experiment page](../experiments/bn_dcgan_rgb32_b256_diagnostic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [bn_dcgan_b256_diagnostic / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-bn_dcgan_b256_diagnostic-tier-1) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2).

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

<a name="cohort-cuda-42a130a78fc3-experiment-bytegan_bigan_dictionary"></a>

### bytegan_bigan_dictionary

**bytegan_bigan_dictionary: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_bigan_dictionary.json) · [Experiment page](../experiments/bytegan_bigan_dictionary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **changed since run**. Test definition changed since this run: evaluation (gates or sampling law). Earlier verdict preserved. no compatible result

Execution: **not run**.

Used by: [bytegan_stretch / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-bytegan_stretch-tier-1) · [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-bytegan_hypercube8"></a>

### bytegan_hypercube8

**bytegan_hypercube8: PASS**. [Current experiment declaration](../../../configs/forge/tasks/bytegan_hypercube8.json) · [Experiment page](../experiments/bytegan_hypercube8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **changed since run**. Test definition changed since this run: evaluation (gates or sampling law). Earlier verdict preserved. recomputed bytegan_hypercube8 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [bytegan_stretch / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-bytegan_stretch-tier-1) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| collision_count | 0 |
| finite_fraction | 1 |
| latent_nn_hamming_mean | 1.09766 |
| mass_tv | 0 |
| max_bit_error | 0.122604 |
| mean_abs_bit | 0.999844 |
| min_bit_margin | 0.925326 |
| orphan_count | 0 |
| rms_bit_error | 0.00687049 |
| step | 4000 |
| unique_bytes | 256 |
| valid_collision_count | 0 |
| valid_particle_fraction | 1 |
| valid_unique_bytes | 256 |

[Compact metrics and receipt provenance](../technique-receipts/92ccf1204e344568a4f0460b16a17612.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-cgan_overlapping_classes"></a>

### cgan_overlapping_classes

**cgan_overlapping_classes: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/cgan_overlapping_classes.json) · [Experiment page](../experiments/cgan_overlapping_classes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved. cgan_overlapping_classes: no registered public Forge adapter for this stretch host; declare and implement its complete recipe, sampling and checkpoint contracts before training

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4).

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights unavailable; output noise clean.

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

<a name="cohort-cuda-42a130a78fc3-experiment-clockfree_audit_measurement_v1"></a>

### clockfree_audit_measurement_v1

**clockfree_audit_measurement_v1: PASS**. [Current experiment declaration](../../../configs/forge/tasks/clockfree_audit_measurement_v1.json) · [Experiment page](../experiments/clockfree_audit_measurement_v1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **changed since run**. Test definition changed since this run: evaluation (gates or sampling law). Earlier verdict preserved. declared state/horizon/cadence/restart comparisons agree; source audit bound

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| parity_comparisons | 4 |

[Compact metrics and receipt provenance](../technique-receipts/3bad877512004343a4d3f0457fc4c2a9.json)

Recorded conditions: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

Current pass criteria:

Exact state/output parity for: step_label, horizon, evaluation_cadence, restart; bound source audit required.

Declared budget: 24 updates; timeout 300 seconds.

Current measurement: mog prior (sigma 0.025); public_prior_without_output_noise; weights live; output noise clean.

</details>

<a name="cohort-cuda-42a130a78fc3-experiment-dcgan_performance_b64"></a>

### dcgan_performance_b64

**dcgan_performance_b64: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_b64.json) · [Experiment page](../experiments/dcgan_performance_b64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [7d14d9009bb7486abc3eec4c0618bd11](../technique-receipts/7d14d9009bb7486abc3eec4c0618bd11.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-42a130a78fc3-experiment-dcgan_performance_r256"></a>

### dcgan_performance_r256

**dcgan_performance_r256: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r256.json) · [Experiment page](../experiments/dcgan_performance_r256.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [dd0ad100ebec4cf7acbacef4bc309941](../technique-receipts/dd0ad100ebec4cf7acbacef4bc309941.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-dcgan_performance-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 300 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-42a130a78fc3-experiment-dcgan_performance_r64"></a>

### dcgan_performance_r64

**dcgan_performance_r64: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_r64.json) · [Experiment page](../experiments/dcgan_performance_r64.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [d5c173f50d174602ad1aeba24c938b1f](../technique-receipts/d5c173f50d174602ad1aeba24c938b1f.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-42a130a78fc3-experiment-dcgan_performance_w128"></a>

### dcgan_performance_w128

**dcgan_performance_w128: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/dcgan_performance_w128.json) · [Experiment page](../experiments/dcgan_performance_w128.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [c459381f764b443b8a8695a11051085f](../technique-receipts/c459381f764b443b8a8695a11051085f.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [dcgan_performance / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-dcgan_performance-tier-1).

Current pass criteria:


Declared budget: 13 updates; timeout 180 seconds.

Current measurement: particle_cloud prior (sigma 0); training_update_measurement; weights live; output noise not_applied_to_measurement.

</details>

<a name="cohort-cuda-42a130a78fc3-experiment-ddgan_bimodal_chain_v2"></a>

### ddgan_bimodal_chain_v2

**ddgan_bimodal_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_bimodal_chain_v2.json) · [Experiment page](../experiments/ddgan_bimodal_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2).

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

<a name="cohort-cuda-42a130a78fc3-experiment-ddgan_gaussian_chain_v2"></a>

### ddgan_gaussian_chain_v2

**ddgan_gaussian_chain_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ddgan_gaussian_chain_v2.json) · [Experiment page](../experiments/ddgan_gaussian_chain_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-five_word_joint_hold_v2"></a>

### five_word_joint_hold_v2

**five_word_joint_hold_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_hold_v2.json) · [Experiment page](../experiments/five_word_joint_hold_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 3](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-3).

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

<a name="cohort-cuda-42a130a78fc3-experiment-five_word_joint_smoke_1800s"></a>

### five_word_joint_smoke_1800s

**five_word_joint_smoke_1800s: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/five_word_joint_smoke_1800s.json) · [Experiment page](../experiments/five_word_joint_smoke_1800s.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law1_aniso_unequal_modes"></a>

### fl_law1_aniso_unequal_modes

**fl_law1_aniso_unequal_modes: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_aniso_unequal_modes.json) · [Experiment page](../experiments/fl_law1_aniso_unequal_modes.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law1_highd_rank_d32_v2"></a>

### fl_law1_highd_rank_d32_v2

**fl_law1_highd_rank_d32_v2: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_highd_rank_d32_v2.json) · [Experiment page](../experiments/fl_law1_highd_rank_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [00c9bf47e43947e696e78e3ec4a7663b](../technique-receipts/00c9bf47e43947e696e78e3ec4a7663b.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law1_noisy_atomic_codebook_v2"></a>

### fl_law1_noisy_atomic_codebook_v2

**fl_law1_noisy_atomic_codebook_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law1_noisy_atomic_codebook_v2.json) · [Experiment page](../experiments/fl_law1_noisy_atomic_codebook_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law2_groupnorm_and_vit_sprites_v2"></a>

### fl_law2_groupnorm_and_vit_sprites_v2

**fl_law2_groupnorm_and_vit_sprites_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_groupnorm_and_vit_sprites_v2.json) · [Experiment page](../experiments/fl_law2_groupnorm_and_vit_sprites_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law2_pure_adversarial_codim1"></a>

### fl_law2_pure_adversarial_codim1

**fl_law2_pure_adversarial_codim1: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law2_pure_adversarial_codim1.json) · [Experiment page](../experiments/fl_law2_pure_adversarial_codim1.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law3_highd_orphan_d32_v2"></a>

### fl_law3_highd_orphan_d32_v2

**fl_law3_highd_orphan_d32_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law3_highd_orphan_d32_v2.json) · [Experiment page](../experiments/fl_law3_highd_orphan_d32_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law41_trust_rare1pct_tanh"></a>

### fl_law41_trust_rare1pct_tanh

**fl_law41_trust_rare1pct_tanh: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law41_trust_rare1pct_tanh.json) · [Experiment page](../experiments/fl_law41_trust_rare1pct_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law42_deep_resbn_and_conv1x1_v2"></a>

### fl_law42_deep_resbn_and_conv1x1_v2

**fl_law42_deep_resbn_and_conv1x1_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_deep_resbn_and_conv1x1_v2.json) · [Experiment page](../experiments/fl_law42_deep_resbn_and_conv1x1_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law42_swap_deep_critic_16l"></a>

### fl_law42_swap_deep_critic_16l

**fl_law42_swap_deep_critic_16l: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law42_swap_deep_critic_16l.json) · [Experiment page](../experiments/fl_law42_swap_deep_critic_16l.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-fl_law44_two_scale_stationary"></a>

### fl_law44_two_scale_stationary

**fl_law44_two_scale_stationary: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/fl_law44_two_scale_stationary.json) · [Experiment page](../experiments/fl_law44_two_scale_stationary.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-gaussian1d_smoke_v2"></a>

### gaussian1d_smoke_v2

**gaussian1d_smoke_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/gaussian1d_smoke_v2.json) · [Experiment page](../experiments/gaussian1d_smoke_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-grid100"></a>

### grid100

**grid100: PASS**. [Current experiment declaration](../../../configs/forge/tasks/grid100.json) · [Experiment page](../experiments/grid100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.0429302 |
| accuracy_pass | True |
| accuracy_score | 0.407117 |
| all_finite | True |
| center_max_sigma | 0.149564 |
| center_rms_sigma | 0.067646 |
| cov_frob_rms | 0.105576 |
| cov_trace_bias | -0.0429302 |
| frozen_pass | True |
| mass_tv | 0.02283 |
| n | 100000 |
| passed | True |
| precision | 0.98748 |
| precision_gap | 0.001411 |
| problem | grid100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.0192174 |
| valid_n | 100000 |
| within_radius_n | 98748 |

[Compact metrics and receipt provenance](../technique-receipts/4b9063248805412686ed3ce205140b00.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-grid100_14k"></a>

### grid100_14k

**grid100_14k: DIAG_PASS** *(recorded selected-cohort status: `UNKNOWN`; separate diagnostic pass does not alter qualification)*. [Current experiment declaration](../../../configs/forge/tasks/grid100_14k.json) · [Experiment page](../experiments/grid100_14k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (DIAG_PASS)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Separate diagnostic evidence: **DIAG_PASS** (`published_summary`, cohort match `exact`, [b356de5d7bcb4b89bf9a247da92021fe](../technique-receipts/b356de5d7bcb4b89bf9a247da92021fe.json); excluded from ordinary qualification and selected-cohort pass counts).

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-3).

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

<a name="cohort-cuda-42a130a78fc3-experiment-grid100_mlp16_10k"></a>

### grid100_mlp16_10k

**grid100_mlp16_10k: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_mlp16_10k.json) · [Experiment page](../experiments/grid100_mlp16_10k.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-grid100_res16_scaled_tanh_v2"></a>

### grid100_res16_scaled_tanh_v2

**grid100_res16_scaled_tanh_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_scaled_tanh_v2.json) · [Experiment page](../experiments/grid100_res16_scaled_tanh_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [t4-strange-architectures-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-grid100_res16_tanh"></a>

### grid100_res16_tanh

**grid100_res16_tanh: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/grid100_res16_tanh.json) · [Experiment page](../experiments/grid100_res16_tanh.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. no compatible result

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [t4-strange-architectures-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-img_bars4"></a>

### img_bars4

**img_bars4: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4.json) · [Experiment page](../experiments/img_bars4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 4 | >= 4 | PASS |

Recorded terminal passing observations: **16**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/c9d41f58ef10401fb5714fdd19f67f3a.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-img_bars4_residual16_v2"></a>

### img_bars4_residual16_v2

**img_bars4_residual16_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/img_bars4_residual16_v2.json) · [Experiment page](../experiments/img_bars4_residual16_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2).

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

<a name="cohort-cuda-42a130a78fc3-experiment-img_blobs4"></a>

### img_blobs4

**img_blobs4: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_blobs4.json) · [Experiment page](../experiments/img_blobs4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 4 | >= 4 | PASS |

Recorded terminal passing observations: **14**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/e8cfdcabebba41b0b94db9e2ba4702bc.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-img_intensity2"></a>

### img_intensity2

**img_intensity2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_intensity2.json) · [Experiment page](../experiments/img_intensity2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 0.9375 | >= 0.9 | PASS |
| modes | 2 | >= 2 | PASS |

Recorded terminal passing observations: **10**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/c970127b02ba48fe974adff6673b5e48.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-img_stripes2"></a>

### img_stripes2

**img_stripes2: PASS**. [Current experiment declaration](../../../configs/forge/tasks/img_stripes2.json) · [Experiment page](../experiments/img_stripes2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [bcap_convolution_images / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-bcap_convolution_images-tier-1) · [clockfree_continuous / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| hq | 1 | >= 0.9 | PASS |
| modes | 2 | >= 2 | PASS |

Recorded terminal passing observations: **16**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/9de2e7218c0a4ec7a28c3ad76d84bc68.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-interp_img_patch_shift"></a>

### interp_img_patch_shift

**interp_img_patch_shift: PASS**. [Current experiment declaration](../../../configs/forge/tasks/interp_img_patch_shift.json) · [Experiment page](../experiments/interp_img_patch_shift.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **changed since run**. Test definition changed since this run: evaluation (gates or sampling law). Earlier verdict preserved. recomputed interp_img_patch_shift gates (5/5 terminal checks passed)

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [particle_interpolation_stretch / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| all_pairs_interp_rmse | 0.0589108 |
| edge_count | 22 |
| endpoint_hq | 1 |
| endpoint_rmse | 0.0377291 |
| finite_fraction | 1 |
| interp_hq | 1 |
| interp_peak | 0.87832 |
| interp_rmse | 0.0371474 |
| midpoint_novelty | 0.398136 |
| output_knn_interp_peak | 0.880759 |
| output_knn_interp_rmse | 0.0393317 |
| quadrant_coverage | 4 |
| step | 800 |

[Compact metrics and receipt provenance](../technique-receipts/19b220d2885745a0bf1812ef5e0dbe59.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-interp_saddle_barycentric"></a>

### interp_saddle_barycentric

**interp_saddle_barycentric: PASS**. [Current experiment declaration](../../../configs/forge/tasks/interp_saddle_barycentric.json) · [Experiment page](../experiments/interp_saddle_barycentric.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **changed since run**. Test definition changed since this run: evaluation (gates or sampling law). Earlier verdict preserved. recomputed interp_saddle_barycentric gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| barycenter_hq | 0.757576 |
| barycenter_novelty | 0.564814 |
| barycenter_surface_mae | 0.0691654 |
| edge_midpoint_surface_mae | 0.0668294 |
| endpoint_hq | 0.8125 |
| endpoint_surface_mae | 0.0715299 |
| finite_fraction | 1 |
| output_knn_barycenter_mae | 0.0740122 |
| step | 1000 |
| triangle_count | 99 |
| xy_bins_covered | 16 |

[Compact metrics and receipt provenance](../technique-receipts/c6cf0df148a246f18850f1fdd0d7f2a2.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-interp_sparse_arc"></a>

### interp_sparse_arc

**interp_sparse_arc: PASS**. [Current experiment declaration](../../../configs/forge/tasks/interp_sparse_arc.json) · [Experiment page](../experiments/interp_sparse_arc.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **changed since run**. Test definition changed since this run: evaluation (gates or sampling law). Earlier verdict preserved. recomputed interp_sparse_arc gates (5/5 terminal checks passed)

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [particle_interpolation_stretch / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-particle_interpolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| all_pairs_interp_hq | 0.266667 |
| edge_count | 30 |
| endpoint_arc_bins | 16 |
| endpoint_hq | 1 |
| finite_fraction | 1 |
| interp_arc_bins | 31 |
| interp_hq | 0.933333 |
| interp_mean_dist | 0.03759 |
| midpoint_novelty | 0.405361 |
| output_knn_interp_hq | 0.928571 |
| step | 900 |

[Compact metrics and receipt provenance](../technique-receipts/ca41fcbd90f14264af36e3cf79a9567b.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-model_ae_gan_multimodal"></a>

### model_ae_gan_multimodal

**model_ae_gan_multimodal: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_ae_gan_multimodal.json) · [Experiment page](../experiments/model_ae_gan_multimodal.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **changed since run**. Test definition changed since this run: evaluation (gates or sampling law). Earlier verdict preserved. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_center_rms_sigma | 0.569829 | <= 1 | PASS |
| component_max_eigen_ratio | 2.766 | <= 4 | PASS |
| component_min_eigen_ratio | 0.665569 | >= 0.1 | PASS |
| mass_tv | 0.0910645 | <= 0.15 | PASS |
| modes | 4 | >= 4 | PASS |
| precision | 0.953125 | >= 0.9 | PASS |
| reconstruction_mode_agreement | 1 | >= 0.98 | PASS |
| reconstruction_mse | 0.00375783 | <= 0.025 | PASS |

Recorded terminal passing observations: **17**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/9ca33be31fa94f149187c7813003c813.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-model_ae_reconstruction"></a>

### model_ae_reconstruction

**model_ae_reconstruction: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_ae_reconstruction.json) · [Experiment page](../experiments/model_ae_reconstruction.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **changed since run**. Test definition changed since this run: evaluation (gates or sampling law). Earlier verdict preserved. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| reconstruction_mode_agreement | 1 | >= 0.98 | PASS |
| reconstruction_mse | 0.00409906 | <= 0.025 | PASS |

Recorded terminal passing observations: **24**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/6e271d89aefd4dc686d33c424ca290c0.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-model_misgan_four_mode"></a>

### model_misgan_four_mode

**model_misgan_four_mode: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/model_misgan_four_mode.json) · [Experiment page](../experiments/model_misgan_four_mode.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [misgan-bispf-research-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-misgan-bispf-research-v1-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-model_vae_categorical"></a>

### model_vae_categorical

**model_vae_categorical: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_categorical.json) · [Experiment page](../experiments/model_vae_categorical.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **changed since run**. Test definition changed since this run: evaluation (gates or sampling law). Earlier verdict preserved. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 0.993652 | >= 0.85 | PASS |
| decoder_mean_mass_tv | 0.012207 | <= 0.15 | PASS |
| decoder_mean_modes | 2 | >= 2 | PASS |
| elbo_identity_error | 0 | <= 0.0001 | PASS |
| kl_identity_error | 6.95811e-07 | <= 1e-05 | PASS |
| likelihood_hq | 0.984863 | >= 0.85 | PASS |
| likelihood_mass_tv | 0.0151367 | <= 0.15 | PASS |
| likelihood_modes | 2 | >= 2 | PASS |
| posterior_mutual_information | 0.696966 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0033 | <= 1.2 | PASS |
| reconstruction_mse | 0.017138 | <= 0.05 | PASS |
| shuffle_reconstruction_ratio | 130.479 | >= 5 | PASS |

Recorded terminal passing observations: **17**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/7db2b0eaeac44b0d867116bad32eaf33.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-model_vae_hard"></a>

### model_vae_hard

**model_vae_hard: PASS**. [Current experiment declaration](../../../configs/forge/tasks/model_vae_hard.json) · [Experiment page](../experiments/model_vae_hard.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **changed since run**. Test definition changed since this run: evaluation (gates or sampling law). Earlier verdict preserved. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [vaegan_coverage / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-vaegan_coverage-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| decoder_mean_hq | 0.994141 | >= 0.85 | PASS |
| decoder_mean_mass_tv | 0.0065918 | <= 0.15 | PASS |
| decoder_mean_modes | 2 | >= 2 | PASS |
| elbo_identity_error | 4.44089e-16 | <= 0.0001 | PASS |
| kl_identity_error | 7.61862e-09 | <= 1e-05 | PASS |
| likelihood_hq | 0.990967 | >= 0.85 | PASS |
| likelihood_mass_tv | 0.0090332 | <= 0.15 | PASS |
| likelihood_modes | 2 | >= 2 | PASS |
| posterior_mutual_information | 1.00296 | >= 0.3 | PASS |
| posterior_noise_variance_ratio | 1.0009 | <= 1.2 | PASS |
| reconstruction_mse | 0.00222507 | <= 0.05 | PASS |
| shuffle_reconstruction_ratio | 1004.74 | >= 5 | PASS |

Recorded terminal passing observations: **13**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/42a1930cdbf4466bbe2c76440b793913.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-nash_overpowered_critic_ring16"></a>

### nash_overpowered_critic_ring16

**nash_overpowered_critic_ring16: PASS**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_critic_ring16.json) · [Experiment page](../experiments/nash_overpowered_critic_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed nash_overpowered_critic_ring16 gates (5/5 terminal checks passed)

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| component_core_covariance_error | 0.372191 |
| component_core_min_eigen_ratio | 0.233681 |
| component_covariance_error | 0.510968 |
| component_min_eigen_ratio | 0.233681 |
| covariance_error | 0.021235 |
| finite_fraction | 1 |
| hq | 0.9729 |
| mass_tv | 0.0441895 |
| max_component_spill | 0.138655 |
| mean_error | 0.0396491 |
| min_hq_mass_ratio | 0.800781 |
| min_mass_ratio | 0.867188 |
| modes | 16 |
| resolved_core_covariance_error | 0 |
| resolved_core_min_eigen_ratio | 1 |
| resolved_max_component_spill | 0 |
| sample_count | 4096 |
| step | 1600 |
| sw1_normalized | 0.028425 |
| target_scale | 3.00292 |

[Compact metrics and receipt provenance](../technique-receipts/3bff36b04c494dc688ea76ff10bfef4f.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-nash_overpowered_generator_ring16"></a>

### nash_overpowered_generator_ring16

**nash_overpowered_generator_ring16: PASS**. [Current experiment declaration](../../../configs/forge/tasks/nash_overpowered_generator_ring16.json) · [Experiment page](../experiments/nash_overpowered_generator_ring16.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed nash_overpowered_generator_ring16 gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1) · [t4_imbalance_nash_stretch / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| component_core_covariance_error | 0.382206 |
| component_core_min_eigen_ratio | 0.247674 |
| component_covariance_error | 0.433987 |
| component_min_eigen_ratio | 0.247674 |
| covariance_error | 0.0354626 |
| finite_fraction | 1 |
| hq | 0.992676 |
| mass_tv | 0.0246582 |
| max_component_spill | 0.0541667 |
| mean_error | 0.00103481 |
| min_hq_mass_ratio | 0.886719 |
| min_mass_ratio | 0.90625 |
| modes | 16 |
| resolved_core_covariance_error | 0 |
| resolved_core_min_eigen_ratio | 1 |
| resolved_max_component_spill | 0 |
| sample_count | 4096 |
| step | 1600 |
| sw1_normalized | 0.0146032 |
| target_scale | 3.00292 |

[Compact metrics and receipt provenance](../technique-receipts/4c53622f8fbb439ab27fa0dbba689681.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-nash_unequal_width_hostile_imbalance"></a>

### nash_unequal_width_hostile_imbalance

**nash_unequal_width_hostile_imbalance: PASS**. [Current experiment declaration](../../../configs/forge/tasks/nash_unequal_width_hostile_imbalance.json) · [Experiment page](../experiments/nash_unequal_width_hostile_imbalance.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed nash_unequal_width_hostile_imbalance gates (5/5 terminal checks passed)

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4) · [t4_imbalance_nash_stretch / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-t4_imbalance_nash_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| component_core_covariance_error | 0.314612 |
| component_core_min_eigen_ratio | 0.24119 |
| component_covariance_error | 1.25313 |
| component_min_eigen_ratio | 0.472834 |
| covariance_error | 0.0106485 |
| finite_fraction | 1 |
| hq | 0.994873 |
| mass_tv | 0.0175781 |
| max_component_spill | 0.0187562 |
| mean_error | 0.0643008 |
| min_mass_ratio | 0.946289 |
| resolved_core_covariance_error | 0.314612 |
| resolved_core_min_eigen_ratio | 0.24119 |
| resolved_max_component_spill | 0.0187562 |
| sample_count | 4096 |
| step | 1100 |
| sw1_normalized | 0.0464178 |
| target_scale | 2.1344 |

[Compact metrics and receipt provenance](../technique-receipts/b004e4a866a84a1e91c601d2920fa2c0.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-precision_gaussian_fp32"></a>

### precision_gaussian_fp32

**precision_gaussian_fp32: PASS**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_fp32.json) · [Experiment page](../experiments/precision_gaussian_fp32.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0275399 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.0331355 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.06514 | <= 1.2 | PASS |

Recorded terminal passing observations: **22**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/94b510491fa3475b907a1ad56c6a2cb3.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-precision_gaussian_mxfp8"></a>

### precision_gaussian_mxfp8

**precision_gaussian_mxfp8: PASS**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_mxfp8.json) · [Experiment page](../experiments/precision_gaussian_mxfp8.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0330037 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.0368977 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.07937 | <= 1.2 | PASS |

Recorded terminal passing observations: **16**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/41327bbe51f4432fb80bcd5053b76220.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-precision_gaussian_nvfp4"></a>

### precision_gaussian_nvfp4

**precision_gaussian_nvfp4: PASS**. [Current experiment declaration](../../../configs/forge/tasks/precision_gaussian_nvfp4.json) · [Experiment page](../experiments/precision_gaussian_nvfp4.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| cdf_ks | 0.0246578 | <= 0.05 | PASS |
| finite_fraction | 1 | == 1 | PASS |
| mean_error_sigma | 0.073761 | <= 0.2 | PASS |
| sample_count | 4096 | >= 4096 | PASS |
| std_ratio | 1.15227 | <= 1.2 | PASS |

Recorded terminal passing observations: **12**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/326a1a7684b9403782beeaa88884c311.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-ring16_acquisition_v2"></a>

### ring16_acquisition_v2

**ring16_acquisition_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ring16_acquisition_v2.json) · [Experiment page](../experiments/ring16_acquisition_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1) · [host_profile_transfer / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-ring16_bigan_continuous"></a>

### ring16_bigan_continuous

**ring16_bigan_continuous: BLOCKED**. [Current experiment declaration](../../../configs/forge/tasks/ring16_bigan_continuous.json) · [Experiment page](../experiments/ring16_bigan_continuous.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (BLOCKED)</summary>

Test definition: **changed since run**. Test definition changed since this run: execution (host, recipe binding, prior, initialization or budget); evaluation (gates or sampling law). Earlier verdict preserved. ring16_bigan_continuous: no registered public Forge adapter for this stretch host; declare and implement its complete recipe, sampling and checkpoint contracts before training

Execution: **incompatible; skipped**.

Used by: [discriminator_stability / Tier 4](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-4).

Recorded conditions: mog prior (sigma 0.1); public_prior_without_output_noise; weights unavailable; output noise clean.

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

<a name="cohort-cuda-42a130a78fc3-experiment-ring_extension_v2"></a>

### ring_extension_v2

**ring_extension_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/ring_extension_v2.json) · [Experiment page](../experiments/ring_extension_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 3](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-3) · [discriminator_stability / Tier 3](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-3) · [formulation_comparison / Tier 3](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-3) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 3](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-3).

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

<a name="cohort-cuda-42a130a78fc3-experiment-rotated100"></a>

### rotated100

**rotated100: PASS**. [Current experiment declaration](../../../configs/forge/tasks/rotated100.json) · [Experiment page](../experiments/rotated100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `1` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.0469412 |
| accuracy_pass | True |
| accuracy_score | 0.452155 |
| all_finite | True |
| center_max_sigma | 0.173772 |
| center_rms_sigma | 0.0929906 |
| cov_frob_rms | 0.119267 |
| cov_trace_bias | -0.0469412 |
| frozen_pass | True |
| mass_tv | 0.02191 |
| n | 100000 |
| passed | True |
| precision | 0.98382 |
| precision_gap | 0.005071 |
| problem | rotated100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.0203636 |
| valid_n | 100000 |
| within_radius_n | 98382 |

[Compact metrics and receipt provenance](../technique-receipts/f8e825ad62224fa6a05639b5ca798d28.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-staggered100"></a>

### staggered100

**staggered100: PASS**. [Current experiment declaration](../../../configs/forge/tasks/staggered100.json) · [Experiment page](../experiments/staggered100.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. sustained live accuracy and independent holdout pass

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| abs_cov_trace_bias | 0.0430128 |
| accuracy_pass | True |
| accuracy_score | 0.421668 |
| all_finite | True |
| center_max_sigma | 0.253431 |
| center_rms_sigma | 0.0782898 |
| cov_frob_rms | 0.101957 |
| cov_trace_bias | -0.0430128 |
| frozen_pass | True |
| mass_tv | 0.02256 |
| n | 100000 |
| passed | True |
| precision | 0.97736 |
| precision_gap | 0.011531 |
| problem | staggered100 |
| protocol | toy100-accuracy-v1 |
| radial_ks | 0.0195638 |
| valid_n | 100000 |
| within_radius_n | 97736 |

[Compact metrics and receipt provenance](../technique-receipts/e433c154b05e4b429622320fabcd7005.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-t3_iso_beyond_horizon_init"></a>

### t3_iso_beyond_horizon_init

**t3_iso_beyond_horizon_init: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_beyond_horizon_init.json) · [Experiment page](../experiments/t3_iso_beyond_horizon_init.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [discriminator_stability / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-t3_causal_isolation_stretch-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-t3_iso_scale_mass_8x"></a>

### t3_iso_scale_mass_8x

**t3_iso_scale_mass_8x: PASS**. [Current experiment declaration](../../../configs/forge/tasks/t3_iso_scale_mass_8x.json) · [Experiment page](../experiments/t3_iso_scale_mass_8x.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **changed since run**. Test definition changed since this run: evaluation (gates or sampling law). Earlier verdict preserved. recomputed t3_iso_scale_mass_8x gates (5/5 terminal checks passed)

Actual task device: `0` (recorded execution receipt).

Used by: [discriminator_stability / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1) · [t3_causal_isolation_stretch / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-t3_causal_isolation_stretch-tier-1).

Recorded final metrics:

| Metric | Measured |
| --- | ---: |
| core_component_covariance_error | 0.236237 |
| core_min_eigen_ratio | 0.491838 |
| critic_grad_med | 5.22545e-06 |
| finite_fraction | 1 |
| full_component_covariance_error | 1.11277 |
| hq | 0.96875 |
| mass_tv | 0.0560937 |
| modes | 4 |
| step | 800 |

[Compact metrics and receipt provenance](../technique-receipts/bd7aabcc4e0b4682a4debaadded61bc7.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-vector_anisotropic"></a>

### vector_anisotropic

**vector_anisotropic: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_anisotropic.json) · [Experiment page](../experiments/vector_anisotropic.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_covariance_error | 0.131935 | <= 0.85 | PASS |
| component_min_eigen_ratio | 0.477029 | >= 0.15 | PASS |
| hq | 0.999268 | >= 0.85 | PASS |
| mass_tv | 0.0277507 | <= 0.15 | PASS |
| sw1_normalized | 0.0221666 | <= 0.18 | PASS |

Recorded terminal passing observations: **23**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/9706cda7c159484499d076e64e33841b.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-vector_overlap"></a>

### vector_overlap

**vector_overlap: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_overlap.json) · [Experiment page](../experiments/vector_overlap.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| covariance_error | 0.0848175 | <= 0.45 | PASS |
| mean_error | 0.0167403 | <= 0.15 | PASS |
| sw1_normalized | 0.0403851 | <= 0.18 | PASS |

Recorded terminal passing observations: **24**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/77b4845b9bad4586b7cd7c8ac1a6ec24.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-vector_spiral"></a>

### vector_spiral

**vector_spiral: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_spiral.json) · [Experiment page](../experiments/vector_spiral.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| covariance_error | 0.149199 | <= 0.45 | PASS |
| mean_error | 0.114752 | <= 0.15 | PASS |
| sw1_normalized | 0.0816725 | <= 0.18 | PASS |

Recorded terminal passing observations: **5**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/27a4cc30899e4233ac8be6b657274392.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-vector_unequal_mass_v2"></a>

### vector_unequal_mass_v2

**vector_unequal_mass_v2: UNKNOWN**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_mass_v2.json) · [Experiment page](../experiments/vector_unequal_mass_v2.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (UNKNOWN)</summary>

Test definition: **recorded definition unavailable**. Recorded test definition unavailable; compatibility with today's declaration cannot be checked. No recorded result for this selected configuration and source.

Execution: **not run**.

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1).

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

<a name="cohort-cuda-42a130a78fc3-experiment-vector_unequal_width"></a>

### vector_unequal_width

**vector_unequal_width: PASS**. [Current experiment declaration](../../../configs/forge/tasks/vector_unequal_width.json) · [Experiment page](../experiments/vector_unequal_width.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed complete live curve and terminal suffix

Actual task device: `1` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-2) · [discriminator_stability / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-2) · [formulation_comparison / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-2) · [host_profile_transfer / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-2) · [quality_coverage / Tier 2](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-2) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| component_covariance_error | 0.353255 | <= 0.85 | PASS |
| component_min_eigen_ratio | 0.280699 | >= 0.15 | PASS |
| hq | 0.998779 | >= 0.85 | PASS |
| mass_tv | 0.0119629 | <= 0.15 | PASS |
| sw1_normalized | 0.0221639 | <= 0.18 | PASS |

Recorded terminal passing observations: **18**; required: 5.

[Compact metrics and receipt provenance](../technique-receipts/87201d60cfb1408a9097753b3cb51a8d.json)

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

<a name="cohort-cuda-42a130a78fc3-experiment-zero_tanh_smoke"></a>

### zero_tanh_smoke

**zero_tanh_smoke: PASS**. [Current experiment declaration](../../../configs/forge/tasks/zero_tanh_smoke.json) · [Experiment page](../experiments/zero_tanh_smoke.md).

<details>
<summary>Metrics, pass criteria &amp; provenance (PASS)</summary>

Test definition: **matches recorded run**. Test definition matches the recorded conditions. recomputed the declared final zero-tanh bounds

Actual task device: `0` (recorded execution receipt).

Used by: [clockfree_continuous / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-clockfree_continuous-tier-1) · [discriminator_stability / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-discriminator_stability-tier-1) · [formulation_comparison / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-formulation_comparison-tier-1) · [four-laws-adherence-v2 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-four-laws-adherence-v2-tier-1) · [host_profile_transfer / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-host_profile_transfer-tier-1) · [quality_coverage / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-quality_coverage-tier-1) · [r4-occam-ablation-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-r4-occam-ablation-v1-tier-1) · [t4-strange-architectures-v1 / Tier 1](axiom.md#cohort-cuda-42a130a78fc3-t4-strange-architectures-v1-tier-1).

Recorded final metric checks:

| Metric | Measured | Recorded bound | Recorded check |
| --- | ---: | --- | --- |
| mean_abs_error | 0.00280971 | <= 0.005 | PASS |
| p99_abs_error | 0.0169406 | <= 0.025 | PASS |
| rms_error | 0.00452407 | <= 0.01 | PASS |
| saturated_fraction | 0 | == 0 | PASS |

[Compact metrics and receipt provenance](../technique-receipts/19d20589efe944feb98e64402befaf47.json)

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

- [Sinkhorn Distances: Lightspeed Computation of Optimal Transport](https://arxiv.org/abs/1306.0895). Entropic Optimal Transport Sinkhorn-Knopp scaling used in conformal k=3 Voronoi debiased transport.
- [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/). Polynomial Newton-Schulz polar orthogonalization adapted into role-agnostic bounded spectral-split FP32 Tikhonov NS with exact 4D 1x1 Conv2d parity.
- [e-means: outperforming k-means (in one-tenth the epochs)](https://arxiv.org/abs/2611.09501). Online prototype quantization adapted into the mass-conserving GPU-resident Laguerre-Pythagorean prototype atlas.
