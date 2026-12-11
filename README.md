# ParticleGAN

![ParticleGAN — conceptual artwork of luminous particles flowing into distinct clusters](docs/media/readme/particlegan-hero.png)

[![Tests](https://github.com/HyperGAN/ParticleGAN/actions/workflows/tests.yml/badge.svg)](https://github.com/HyperGAN/ParticleGAN/actions/workflows/tests.yml)

**GANs with a learnable particle prior, for PyTorch.**

## Current default winner: Unified-v20

**Unified-v20** — `get_recipe("unified_v20")`, pinned as `DEFAULT_RECIPE = "unified_v20"`
in [`particlegan/recipes.py`](particlegan/recipes.py) — is the selected research default:
a clock-free, constant-learning-rate formulation that unites the mechanisms which survived
the Forge battery across all five learning laws, with zero `torch.autograd.grad`,
`torch.linalg.svd`/`eigh` and `torch.linalg.pinv` calls in the update path.

Its score on the fixed Forge full suite (70 toy problems, list
`technique-inventory-full-suite-2026-12-06`, rev-26 NVIDIA L4 receipts):

```
Full suite     ██████████████████████████████████████████████░░░░  64/70 PASS · 91.4%
Requirements   ████████████████████████████████████████████████░░  102/107 · 95.3%
Screening T1   ██████████████████████████████████████████████████  15/15 PASS · 100%
```

- Required gates **41/42 PASS** (Tier 1: 28/28 · Tier 2: 67/72 · Tier 3: 7/7 counted
  requirements), Tier-3 endurance **3/3**, Occam ablation battery **14/14**.
- Energy is a selection metric here, not a side effect: `dcgan_r256` runs at
  **5.178 J/step** on an NVIDIA L4, and the full rev-26 suite costs **561.30 kJ —
  16.2% less than unified-v19** at the same required-gate score.
- The failures stay published, not hidden: 5 FAIL (`vector_anisotropic`,
  `fl_law4_cond_swap_deep_critic_v2`, `global_minima_algebraic_net`,
  `fl_law1_aniso_unequal_modes`, `model_misgan_four_mode`) plus 1 L4-hardware `BLOCKED`
  task. Forge screening calibration is still `BLOCKED` under `criteria-v1`, so
  unified-v20 is the owner-selected research default with `default_adoption: false`.

Full record: [Unified family report](reports/forge/families/unified.md) ·
[Technique inventory](reports/forge/technique-inventory.md) ·
[Laws hub](reports/forge/LAWS_HUB.md)

## What ParticleGAN does

If you already train GANs, the one-sentence version: **ParticleGAN makes the latent
prior a trainable part of the game, and packages everything else that decides whether
a GAN trains at all — critic penalty, optimizer interventions, prior update rule — as
a *recipe* you select rather than a loop you hand-tune.**

A GAN usually draws its latent code from a fixed Gaussian. ParticleGAN replaces that
noise with a table of learnable latent vectors (*particles*), optimized together with
the generator, so the prior itself can move toward the data's modes. You write an
ordinary PyTorch GAN loop, or call `GANTrainer`, and the recipe builds the optimizers,
critic penalty and prior regularizer. Model families (`gan`, `mog`, `ddgan`, `ae_gan`,
…) select *what* is trained; the recipe selects *how the game is played*.

### A hill-climb to working GANs, run on toy problems

This library is the scoreboard of a standing hill-climb. GAN failure is rarely the
loss on paper — it is the interaction of penalty geometry, optimizer dynamics and
prior support — so candidate formulations are treated as falsifiable claims and run
against **Forge**, a fixed battery of ~70 small toy problems chosen to isolate one
capability each: mode coverage on 100-Gaussian grids, rings, discrete image toys,
BiGAN inversion, conditional fibers, endurance holds. Families (`unified`, `axiom`,
`wfr_core`, `bispf`, `e22`, …) compete on the same battery, and the score counts both
pass gates *and* joules-to-quality on matched hardware — a recipe that wins by
burning twice the energy has not won. An explanation only gets promoted to a **law**
(five today: chart economy; potential force & dissipation geometry; observation,
metric & fiber identifiability; realizable, contractive dynamics; finite-action work
efficiency) when it survives its controls and a check on an untouched task. Promoting
a winner to the default is one line — `DEFAULT_RECIPE` in
[`particlegan/recipes.py`](particlegan/recipes.py) — and the losers stay in the record.
[The agent research loop for GAN stabilization](docs/forge-hill-climb-process.md)

What the climb has established so far:

- **The prior should be trained, not sampled.** In the matched prior ablation (only
  the prior policy changes), the learned particle table passes 7/15 graded toys
  against 5/15 for a frozen table and 5/15 for fresh Gaussian noise, with ring16
  sample quality `hq` 0.95 vs 0.61 / 0.53
  ([ablation](reports/prior-ablation-2026-10-25/README.md)).
- **Stability mechanisms compose, and each one is load-bearing.** Unified-v20 unites
  the surviving mechanism from each law, and the family report records the knockouts:
  removing 2D Newton–Schulz collapses `grid100` from 0.9929 to 0.0244; removing
  Laguerre mass balancing drops a 14/16 battery to 7/15
  ([Unified family report](reports/forge/families/unified.md)).
- **Energy is measurable progress.** Unified-v20 holds unified-v19's required-gate
  score (41/42) while cutting full-suite energy 16.2% (561.30 vs 669.94 kJ) and
  runner wall time 10.0% on the same L4 cohort.
- **The frontier is explicit.** The 5 remaining FAILs and the blocked screening
  calibration above are the next rung of the climb, kept visible in the
  [technique inventory](reports/forge/technique-inventory.md) rather than averaged away.

## Install

Requires Python 3.11+. PyTorch and NumPy are installed as dependencies.

```bash
python -m pip install particlegan           # the library (0.18.0)
```

To run the examples, experiments and tests, install from source with the extras you need:

```bash
git clone https://github.com/HyperGAN/ParticleGAN.git
cd ParticleGAN
python -m pip install -e '.[dev,experiments]'   # tests plus examples/experiments (the toy100 CI job)
python -m pip install -e '.[dev,experiments,images,lunar]'   # what the main CI test job installs
```

| Extra | Adds | Needed for |
| --- | --- | --- |
| `dev` | pytest | the test suite |
| `experiments` | NumPy, Matplotlib, Pillow, PyYAML, POT, SciPy | examples, `python -m experiments.forge` and the toy benchmarks |
| `images` | torchvision, Pillow, torch-fidelity, SciPy <1.18, tqdm | CIFAR and other image experiments, FID |
| `mog` | SciPy | faster exact nearest-neighbour calibration of mixture-of-Gaussians priors (falls back to Torch without it) |
| `gym` | Gymnasium with Box2D | Gym control experiments |
| `lunar` | the `gym` extra plus rich, Pillow and imageio | the Lunar Lander world model and controllers |

Version pins live in [`pyproject.toml`](pyproject.toml). For CUDA, install a
torch/torchvision build that matches your driver before installing the extras.

## Train a GAN

You supply ordinary PyTorch modules. `GANTrainer` binds the recipe's optimizers,
critic penalty and prior regularizer:

```python
import torch
from torch import nn
from particlegan import GANTrainer, get_recipe, init

def real_batch(n):  # replace with your DataLoader: 8 Gaussians on a ring
    angle = torch.randint(8, (n, 1)) * torch.pi / 4
    return torch.cat([angle.cos(), angle.sin()], 1) + 0.05 * torch.randn(n, 2)

recipe = get_recipe(total_steps=2000)
G = nn.Sequential(nn.Linear(recipe.z_dim, 128), nn.LeakyReLU(0.2), nn.Linear(128, 2))
D = nn.Sequential(nn.Linear(2, 128), nn.LeakyReLU(0.2), nn.Linear(128, 1))
init.deterministic_orthogonal_(G, seed=0)
init.deterministic_orthogonal_(D, seed=1)
prior = init.deterministic_orthogonal_(recipe.make_prior())
trainer = GANTrainer(recipe, G, D, prior=prior, seed=0)
for _ in range(recipe.total_steps):
    trainer.step(real_batch(recipe.batch_size))
samples = trainer.sample(1024)
```

A model family selects what is being trained. A trainer preset supplies its
losses, optimizers, penalties and prior update rule. For example,
`get_recipe("ae_gan", trainer="ka2")` selects an autoencoder GAN with KA2
updates in a caller-owned loop. For the unconditional scalar GAN above,
`GANTrainer` executes both players’ updates. This example uses the package’s selected research default, Unified-v20.
[Recipe selector](particlegan/recipes.py) · [Recipe settings](docs/api.md#recipes-and-defaults) · [Unified family results](reports/forge/families/unified.md)

Without `prior=`, the trainer builds a randomly drawn particle table. Networks
and device placement belong to the caller. The trainer does not reinitialize
supplied modules, so load pretrained weights before constructing it and
initialize only fresh parameters. Optimizers exclude frozen parameters while
retaining gradients through frozen modules to trainable inputs.

Caller-owned loops use the recipe's role-named factories, including
`make_optimizers`, `make_critic_penalty` and `make_prior_regularizer`.
Save the resolved `recipe.to_dict()` and the complete `trainer.state_dict()`
for continuation; restore the recipe with `Recipe.from_dict(saved_fields)`.
Changing the current default does not migrate an old run. Bare or partial `Recipe(...)` calls raise
an error: use `get_recipe()` to select the current public recipe for new runs.
See the [API reference](docs/api.md#recipes-and-defaults) for component ownership
and optimizer contracts.

For categorical data and wide continuous feature vectors, see the
[BISPF input-domain walkthrough](docs/bispf-input-domains.md). It includes a
checked numerical example and a runnable four-category GAN with training GIF,
quality metrics and checkpoint continuation.

## Results and status

A finite-sample experiment illustrates how a passing result can raise a new
question. A large critic learned to recognize its 256 training examples. In
the recorded RTX A6000 probe, switching from Unified-v17 to Unified-v18
reduced the critic’s overfitting ratio from 2.03 to 0.226. The same change
worsened feature FID on the fresh-data control from 18.2 to 41.13, still within
its limit of 45. The resulting prediction for a larger task includes an
early-quality check to distinguish better generalization from slower learning.
[Experiment and gates](reports/forge/experiments/cap_finite_sample_critic_memorization.md) · [GAN stabilization findings and open questions](docs/theory-learnings.md)

Explore the live research and benchmark evidence across three synchronized views.

- **[Research Portal (GitHub Pages)](https://hypergan.github.io/ParticleGAN/)** — searchable documentation portal with interactive leaderboard, NVML energy Pareto scatter, evolving laws, family narratives, and dedicated per-experiment pages.
- **[Interactive Leaderboard Space (Hugging Face)](https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard)** — live receipt explorer, Laws × Family matrix, Experiment Deep-Dive schematics, and side-by-side training GIFs streamed from [`HyperGAN/particlegan-forge-evidence`](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence).
- **[Technique Inventory (GitHub)](reports/forge/technique-inventory.md)** — the single canonical status page in Git (including the generated **[Capability Matrix](reports/forge/technique-inventory.md#capability-matrix)** showing the active hill-climb frontier across top families), alongside **[Experiments, capabilities and working theory](reports/forge/LAWS_HUB.md)** and the **[Experiment Catalog](reports/forge/experiments/README.md)**. Other report pages are historical records.

The published results below identify their recipe, task and hardware cohort.

- **The selected public default and promoted screening cohort (`unified-v20`) are explicitly disclosed.** Across matched
  single-`source_digest` Colab NVIDIA L4 Forge evaluations (`de32c8c19f67`, `seed = 0`,
  `deterministic_orthogonal_`), the selected research default **`unified-v20`**
  (`DEFAULT_RECIPE = "unified_v20"`, `particlegan/_unified_v20/`, `default_adoption: false`) reaches
  **`Screening Tier 1`** (`15/15` Tier-1 PASS = `11/11` required + `4/4` stretch), **`41/42`
  required PASS** (tying published `unified-v19` while flipping T2 required
  **`interp_img_patch_shift`** and T4 stretch **`bytegan_bigan_dictionary`** UP to PASS;
  **`102/107`** counted view requirements = `28/28` T1, `67/72` T2, `7/7` T3), **`64/70` fixed
  full suite (`91.4%`) / `65/71` total (`65/70` non-blocked runnable = `92.9%`)** (`23/28` stretch
  + `1/1` diagnostic `bn_dcgan_rgb32_b256_diagnostic`, `0` INCOMPLETE/TIMEOUT, `1` expected L4
  hardware `BLOCKED` `grid25_convergence_efficiency`), **`14/14` (`100%`)** on NVIDIA L4
  `r4-occam-ablation-v1`, **`3/3`** Tier-3 endurance (`ring_extension_v2`,
  `five_word_joint_hold_v2`, `grid100_14k`), and **`21/26` runnable PASS (`13/17` dynamical probes:
  `1/3` L1, `3/3` L2, `3/5` L3, `5/5` L4, `1/1` L5)** on Colab NVIDIA L4 `aligned-laws-v5` at
  **`78.45 kJ`** (-18.2% vs `unified-v19`'s `95.94 kJ`, matched 13-PASS sum J-to-PASS `20.09 kJ`
  vs `24.30 kJ`, -17.3%) — while cutting total rev-26 suite NVML energy by **`-16.2%` (`561.30 kJ`
  vs `669.94 kJ`, `-108.64 kJ` saved)** and runner wall by **`-10.0%` (`4.29 h` vs `4.76 h`)**. On
  uncontended Colab NVIDIA L4 NVML benchmarks
  ([`l4-unified-v20-energy-benchmark.json`](reports/forge/studies/l4-unified-v20-energy-benchmark.json)),
  `unified-v20` sets new all-time L4 energy records across all three workloads: `dcgan_r256` at
  **`5.178 J/step` (`2.844 J/step` dynamic)** (-7.0% / -8.7% vs published `v19`'s `5.565 / 3.114
  J/step`; -35.6% / -36.5% vs HEAD `v19`'s `8.037 / 4.479 J/step`), `90.93 ms/step` med (`86.68`
  mean, `184.59 img/s`, `80.27 ms` sync-audit), `874.0 MiB` reserved (-280 MiB vs `v19`), `284 KB`
  (`0.0121 B/param`) state, and `2.6 syncs/step`; `ring16_acquisition` at **`64.13 ms/step` /
  `1.959 J/step` / `2,482.1 J` sustained (-39.3% vs Pub `v19`) / `3,134.5 J` total (-29.7%)**; and
  `grid100` at **`65.56 ms/step` / `2.223 J/step` / `1,667.5 J` first-pass (-35.7%) / `5,558.3 J`
  sustained (-8.2%) / `15,563.2 J` total (-35.7%, `-8.65 kJ` saved; `prec=0.9880`)**.
  Prior presets **`unified_v19`** (`get_recipe("unified_v19")`, 0.17.0 default, `98ecdf47c2b3`,
  `17/17` L4 `aligned-laws-v5` probes at `5.64 kJ/PASS`, `65/70` fixed / `66/71` total rev-26 PASS,
  [`l4-unified-v19-energy-benchmark.json`](reports/forge/studies/l4-unified-v19-energy-benchmark.json)),
  **`unified_v18`** (`get_recipe("unified_v18")`, `ff1aacf48df6`,
  [`l4-unified-v18-energy-benchmark.json`](reports/forge/studies/l4-unified-v18-energy-benchmark.json)),
  and **`unified_v17`** (`get_recipe("unified_v17")`, `0.16.x`, `63ffef5de68b`, PR #709;
  [`readout-4073c1be`](reports/forge/records/readout-4073c1be2458b0743355360e.json),
  [`l4-unified-v15-v16-v17-energy-benchmark.json`](reports/forge/studies/l4-unified-v15-v16-v17-energy-benchmark.json),
  [`rtx-a6000-unified-v17-energy-benchmark.json`](reports/forge/studies/rtx-a6000-unified-v17-energy-benchmark.json))
  remain explicitly available while Forge calibration stays `BLOCKED` (`default_adoption: false`).
  On the canonical [technique inventory](reports/forge/technique-inventory.md)
  (`configs/forge/selections/family-current-v1.json`, `discriminator_stability` rev-26 on
  `NVIDIA L4` across all 13 families with `default_adoption: false` and prior rev-26/rev-23/rev-22
  selections preserved byte-for-byte in `configs/forge/selections/history/` and
  `manifest.archived_policies`),
  `unified` pins **`unified-v20`** (`64/70` fixed full suite = `91.4%`, `65/71` total, `102/107`
  counted view requirements, `Screening Tier 1`, `5.178 J/step` L4 `dcgan_r256`), `axiom` pins
  `axiom-v6` (`31/70` active / `32/71` total, `56/107` counted view requirements), and `wfr_core`
  pins `wfr-core` (`19/70` active / `20/71` total, `47/107` counted view requirements); full
  rev-26 L4 receipts, freshly rendered actual-training GIFs, and NVIDIA L4 NVML energy benchmarks
  are published across [LAWS_HUB.md](reports/forge/LAWS_HUB.md), all experiment pages, GitHub
  Pages, and Hugging Face.
  Source-bound scope corrections in
  [`reports/forge/evidence-corrections-2026-11-08.json`](reports/forge/evidence-corrections-2026-11-08.json)
  and [`reports/forge/evidence-corrections-2026-11-26.json`](reports/forge/evidence-corrections-2026-11-26.json)
  remain preserved without rewriting historical receipts.
  See the [Unified family report](reports/forge/families/unified.md),
  [Axiom family report](reports/forge/families/axiom.md), and
  [Axiom v6 study](reports/axiom/axiom-v6-study.md). Forge's screening calibration remains
  provisional (`BLOCKED` under `criteria-v1.json`; see
  [r3-calibration-holdout](reports/forge/studies/r3-calibration-holdout.md)), Tier 2/3 full-tier
  qualification is incomplete, and all remaining `unified-v20` non-passes (`5` FAIL:
  `vector_anisotropic`, `fl_law4_cond_swap_deep_critic_v2`, `global_minima_algebraic_net`,
  `fl_law1_aniso_unequal_modes`, `model_misgan_four_mode`; `1` expected L4 hardware `BLOCKED`:
  `grid25_convergence_efficiency`) stay explicitly visible.
- **Controlled prior comparison** ([matched prior ablation, 2026-10-25](reports/prior-ablation-2026-10-25/README.md)).
  Each arm changes only the prior policy. Architecture, data, budget, seed 0 and
  the initial table are the same. These are one-seed diagnostics with no
  qualification credit.

  | Prior | Toy tests passed (15 graded in all arms) | Ring16 high-quality fraction | CIFAR-10 DDGAN FID50k ↓ |
  | --- | ---: | ---: | ---: |
  | Learned particle table (default) | 7 | 0.95 | 79.7 |
  | Frozen table | 5 | 0.61 | 108.5* |
  | Fresh N(0, I) latent | 5 | 0.53 | 82.7 |

  \* Final checkpoint only; the same run scored 80.8 FID5k at step 7500, so this
  is most likely a bad excursion. All FIDs are single point estimates.

  On the toy suite the learned table buys sample precision at seed 0: it alone
  passes `ring16_acquisition` and `mode_hold` (2 of the 15 matched tests, both at
  a +0.00 margin with no recorded noise floor). The fixed priors cover the 100-mode grids
  more evenly but less precisely, and every arm fails those grids. On CIFAR the
  gaps are inside the run's own checkpoint-to-checkpoint and rerun noise
  (up to 9.4 FID5k between same-config reruns), so no image-scale prior effect is
  established.
- **BISPF shape/step-gate ablation (`bispf_shape_gates=False`).** In the same
  [2026-10-25 ablation study](reports/prior-ablation-2026-10-25/README.md) (Arm A4,
  `bispf-pure-global-v1`), disabling all 10 shape/step gates in `BISPFGates` drops
  full-suite passes from **19/49 to 13/49** (and from **7/15 to 5/15** on the matched
  sampled-latent subset), losing `ring16_acquisition` (reaches `hq = 0.958` at the
  endpoint but only 2/5 consecutive stable checks), `mode_hold` (7/8 modes),
  `ring_extension` and `img_stripes2`. For wide continuous vectors (`dim >= 170`) where
  only the automatic categorical simplex heuristic is unwanted, pass
  `penalty_options={"input_domain": "continuous"}` to `GANTrainer` (or
  `recipe.make_critic_penalty(opt_d, input_domain="continuous")`) as documented in
  [BISPF input domains](docs/bispf-input-domains.md).
- **Headline numbers below are single runs** without error bars, unless a linked
  report says otherwise.

### The 100-Gaussian animations

The lead [`100gaussians.gif`](100gaussians.gif) retains its recorded **0.11.0** Unified (`get_recipe("unified_v11")`) training run on the Forge `grid100` `MoGParticlePrior(20000, σ=0.025, standardize=False)` cohort; the other two animations retain their archived 0.9.1 and opt-in E22 identities.

| Animation | Recipe | What it shows | Pass/fail metric | Result |
| --- | --- | --- | --- | --- |
| [`100gaussians.gif`](100gaussians.gif) | **Archived 0.11.0 default** (`get_recipe("unified_v11")`) with the Forge `grid100` task prior (`MoGParticlePrior(20000, σ=0.025, standardize=False)`). | 100-Gaussian grid, public deterministic initialization, protocol seed 0, 7,000 updates (live weights, clean sampling, 260.5 s on RTX A6000). | All 100 modes with ≥10 samples within 3σ, **and** `hq` (share of samples within 3σ) ≥ 0.95, at each of 5 terminal checks. | **PASS**: 100/100 modes, `hq` 98.52% (5/5 terminal checks 98.52%–99.39%), Mode TV `0.04555`, Sliced W1 `0.08353`, core width ratio `0.957` ([receipt](reports/readme-100gaussians/README.md#current-default); archived 0.9.0 `ParticlePrior` FAIL retained [here](reports/readme-100gaussians/README.md#archived-090-default-particleprior-cohort)) |
| [stripes GIF](reports/forge/bispf-throughput/media/bispf-throughput-v1/img_stripes2.gif) | **Archived 0.9.1 default** (`get_recipe("bispf_optimized")`, batched SVD, BF16/channels-last) | Fixed 600-update `img_stripes2` image task | The task's declared Forge gate, including all required modes | **PASS** ([readout](reports/forge/bispf-throughput/README.md)) |
| [E22 GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/496272b90f1c06483db8ff1846ca5f07186d859d/media/e22-animation/e22-100gaussians.gif) | **Not the default.** Opt-in preset `get_recipe("e22", ...)` with an identity `nn.Linear(2, 2)` generator, a 20,000-row table, batch 2,048 and seed 1234 | Grid, rotated and staggered 100-Gaussian layouts, 7,000 updates each | Native gates: worst live precision over the last 5 checks ≥ 0.97 and worst centre error ≤ 0.20σ | **PASS** on all three layouts (precision .9822–.9851); the animation draws reach `hq` 98.3–98.6% ([E22 results](docs/e22.md#results), [animation](reports/e22-animation/README.md)). In the Forge suite, E22 is 0/115: its policy cohort is blocked or incompatible with the current task definitions. |

![0.11.0 default (unified_v11, MoGParticlePrior) on the 100-Gaussian grid: particle outputs, target modes and numerical learning curves (PASS: 100/100 modes, hq 98.5%)](100gaussians.gif)

![Actual training of the 0.9.1 BISPF default on the stripes task, with numerical quality observations (PASS)](reports/forge/bispf-throughput/media/bispf-throughput-v1/img_stripes2.gif)

![E22 (not the default) on the grid, rotated and staggered 100-Gaussian problems](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/496272b90f1c06483db8ff1846ca5f07186d859d/media/e22-animation/e22-100gaussians.gif)

The E22 run uses a different generator, table size, batch and seed, so it is not
a matched comparison with the default's animation.

## Releases, Forge and throughput

**Running experiments.** Start with the [agent research loop](docs/forge-hill-climb-process.md)
to frame the question and the [Forge quickstart](EXPERIMENTATION.md#quickstart) to run a bounded study. The
[research attempt catalog](reports/forge/research-catalog/README.md) lists source-bound
results, reusable lessons, failures and publication links. The
[experiments by tier](reports/forge/EXPERIMENTS_BY_TIER.md) page shows goals and
training GIFs. The [experiment memory](reports/forge/EXPERIMENT_MEMORY.md) explains the
hypotheses, comparisons and recommendations behind the recorded results. These views
are regenerated as experiments change. Release selection requires completed Forge
qualification and review of the winner. The
[0.10 Forge requirements](reports/forge/convergence-policy-010/README.md) make accurate
acquisition, settling, endurance and recovery required again.

**Changing the default.** A promotion changes one line in
[particlegan/recipes.py](particlegan/recipes.py): `DEFAULT_RECIPE = "unified_v20"`.
All model-family factories inherit that trainer preset. Explicit presets such as
`get_recipe("unified_v19")`, `get_recipe("unified_v18")`, `get_recipe("unified_v17")`, `get_recipe("unified_v16")`, `get_recipe("axiom")`, `get_recipe("wfr_core")`, `get_recipe("unified_v15")`, `get_recipe("unified_v12")`, `get_recipe("unified_v11")`, `get_recipe("minimal")`, `get_recipe("empf")`, `get_recipe("rhbi_optimized")`,
`get_recipe("rhbi")`, `get_recipe("bispf_optimized")` and
`get_recipe("ka2")` remain available. This is the owner-selected research default;
Forge calibration remains provisional (`BLOCKED`), Tier 2/3 qualification is incomplete,
and untouched multi-seed/natural-image confirmation remains open.

**0.9.1 throughput.** Version 0.9.1 made the faster BISPF execution policy the
default, and kept explicit historical settings and saved-recipe restoration (see the
[changelog](CHANGELOG.md) for compatibility limits). Batched convolution updates and
BF16/channels-last training accelerate supported CUDA image networks. Weights,
optimizer arithmetic and sampling stay FP32. CPU and nonconvolutional networks keep
their previous execution. The [throughput readout](reports/forge/bispf-throughput/README.md)
preserves 19 passing and 11 failing task verdicts. It measures 2.15× faster 256×256
DCGAN updates and about 2.3× faster small image updates than 0.9.0. Across all six
DCGAN workloads, speedups range from 1.02× to 2.15×. These results do not establish
natural-image convergence or a universal architecture guarantee.

## Repeatable initialization

The recipe never touches your weights: networks train from whatever they are
built with. `particlegan.init` is optional tooling in the spirit of
`torch.nn.init`, and the examples use it:

```python
from particlegan import init

init.deterministic_orthogonal_(G, seed=0)   # G, D and an encoder get different seeds
init.deterministic_orthogonal_(D, seed=1)
prior = init.deterministic_orthogonal_(recipe.make_prior())
```

It writes orthogonal matrices at PyTorch's default scale, patterned biases and
an evenly spread particle table, derived from `seed` alone: the same seed and
architecture give the same weights, and no random state is used. Call it on
fresh networks, before loading weights or building optimizers. A custom layer
it does not know raises an error until you declare it with `init.register`.
Values depend on each parameter's position in the module you pass, so
initialize whole networks: a submodule initialized on its own gets different
values. Projects with custom layers can guard this with a one-line test that
`init.declarations(net)` has no `None` entries
([example](docs/api.md#declarationsmodule)).
See the [API reference](docs/api.md#initialization) and the
[math and architecture guide](docs/initialization.md).

## Model families

Pass a model family to `get_recipe(name)` to use it with the shared trainer
preset. Use `trainer=` to choose a different preset for that model.

| Name | Model |
| --- | --- |
| `gan` (default) | GAN with a learnable particle prior |
| `mog` | GAN with a mixture-of-Gaussians particle prior |
| `ddgan` | Denoising-diffusion GAN with a UCD (class-conditional) critic |
| `ddgan_mog` | `ddgan` with a mixture-of-Gaussians prior |
| `ae_gan` | Autoencoder GAN: an encoder routes data to particles |
| `vae_gan` | Variational variant of `ae_gan` |
| `ae_ddgan` | Autoencoder denoising-diffusion GAN |

Any field can be overridden: `get_recipe("mog", total_steps=20_000)`.
The `e22` policy preset selects a scalar particle GAN with stationarity control,
row evidence, birth/death, learned noise and served averages. Set the task’s
dimensions and output noise explicitly.
`get_recipe("e22", num_particles=20_000, z_dim=2, batch_size=2048, output_noise_std=.029)`.
[`E22Policy`](docs/e22.md) exposes the same controls used by `GANTrainer` for
caller-owned backward passes and optimizer steps, with checkpointing and served snapshots.
For conditional softmax blends, use `get_recipe("e22_routed", ...)` with the
explicit [`RoutedRows` contract](docs/e22_routed.md). This adaptation measures
the whole conditional forward and validates row moves on separate guard
contexts. Frozen BF16 modules can accompany FP32 trainable parameters and tables.
Multiple token routing sites can share one bank and controller through the
[full-model routing contract](docs/e22_routed_sites.md). Candidate checks rerun
the complete model, including downstream sites and the final paired output.
`RoutedRows(probe_interval=20)` schedules expensive row probes separately from
per-update gradient evidence and saves its clock in checkpoints. The optional
`output_error_guard=True` bounds clean paired-output MSE on guard contexts;
it does not establish repair of the noisy adversarial game. Split rows
transport their parent's Adam history at half mass.

## Learn more

- [Working theory of adversarial learning](docs/theory-laws.md) and [research glossary](RESEARCH_GLOSSARY.md#acronyms-and-short-names)
- [Experiments, capabilities and working theory](reports/forge/LAWS_HUB.md): rev-26 NVIDIA L4 evaluation of the selected `unified-v20` default (`DEFAULT_RECIPE = "unified_v20"`; `64/70` fixed full-suite / `65/71` total rev-26 PASS, `41/42` required, `14/14` Occam, `21/26` runnable / `13/17` `aligned-laws-v5` dynamical probes PASS at `78.45 kJ` [-18.2%], `-16.2%` rev-26 suite energy `561.30 kJ`, flipping `interp_img_patch_shift` and `bytegan_bigan_dictionary` UP) and [v20 L4 NVML energy benchmark](reports/forge/studies/l4-unified-v20-energy-benchmark.json) (`5.178 J/step` / `2.844` dyn / `90.93 ms` med / `874 MiB` res / `284 KB` state / `2.6` syncs `dcgan_r256`, `-39.3%` `ring16` J_sp, `-35.7%` `grid100` totJ), alongside prior 0.17.0 default `unified_v19` ([v19 L4 NVML energy benchmark](reports/forge/studies/l4-unified-v19-energy-benchmark.json)), `unified_v18` ([L4 NVML energy benchmark](reports/forge/studies/l4-unified-v18-energy-benchmark.json)), and `0.16.x` `unified_v17` ([RTX A6000 NVML energy benchmark](reports/forge/studies/rtx-a6000-unified-v17-energy-benchmark.json)).
- [Axiom v6 formulation study](reports/axiom/axiom-v6-study.md): official 11-study Forge evaluation of the `0.14.0` default `axiom` (`55/65` unique executed tasks PASS, `18/18` `t3-holdout`, `6/6` `dcgan_performance`, `8/10` `fl_law*`, `9/9` Four-Laws structural benchmark). Historical `axiom-v4` (`758b397a5`) comparative readouts stay archived in [axiom-study.md](reports/axiom/axiom-study.md), [design spec](reports/axiom/design-spec.md), and [Four-Laws benchmark](reports/axiom/four-laws-benchmark.md) (historical `9/9 PASS vs 0/9` table retracted; `scripts/axiom_four_laws_benchmark.py` repaired).
- [Optimized BISPF settings and measured behavior](reports/forge/bispf-optimized/README.md)
- [BISPF continuous vs. categorical input domains](docs/bispf-input-domains.md): explicit penalty domain declarations (`input_domain="continuous"` or `"categorical"`) for wide continuous vectors (`dim >= 170`) and categorical codebooks
- [Historical KA2 formulation](docs/ka2.md), including several critics and conditional critics
- [E22](docs/e22.md): a schedule-free configuration for the native 100-Gaussian problems with no data-space statistics
- [ParticleGAN Atlas](docs/atlas.md): illustrated E22 comparison, local population corrections and automatic backend selection
- For conditional E22, start with the [routing contract and study history](docs/e22_routed.md).
- [API reference](docs/api.md) and a [minimal DDGAN + UCD loop](docs/api.md#a-minimal-ddgan--ucd-loop)
- Examples: [`quickstart_gan.py`](examples/quickstart_gan.py) (GANTrainer with checkpoints),
  [`e22_external_loop.py`](examples/e22_external_loop.py) (E22 in a caller-owned loop),
  [`e22_routed_paired.py`](examples/e22_routed_paired.py) (source/time-conditioned paired-error training),
  [`e22_routed_sites.py`](examples/e22_routed_sites.py) (sequential shared-bank routing and spatial ablations),
  [`pytorch_loop.py`](examples/pytorch_loop.py) (the full update in your own loop),
  [`100gaussians.py`](examples/100gaussians.py) (the benchmark above),
  [`particle_autoencoder.py`](examples/particle_autoencoder.py) (AE/VAE-GAN),
  [`fast_lander.py`](examples/fast_lander.py) (world model and controllers for Lunar Lander)
- [Changelog](CHANGELOG.md) · [Releasing](docs/releasing.md)

## Citation

```bibtex
@software{particlegan2025,
  author = {Martyn Garcia},
  title = {ParticleGAN: Learnable Priors for Stable GANs},
  year = {2025},
  url = {https://github.com/HyperGAN/ParticleGAN}
}
```

## License

MIT
