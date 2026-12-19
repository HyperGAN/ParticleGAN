# ParticleGAN

![ParticleGAN — conceptual artwork of luminous particles flowing into distinct clusters](docs/media/readme/particlegan-hero.png)

[![Tests](https://github.com/HyperGAN/ParticleGAN/actions/workflows/tests.yml/badge.svg)](https://github.com/HyperGAN/ParticleGAN/actions/workflows/tests.yml)

**GANs with a learnable particle prior, for PyTorch.**

ParticleGAN draws latent codes from a table of vectors called *particles*.
By default, the generator and the table learn together. You supply the networks
and data. A *recipe* selects the losses, optimizers, critic penalty and prior updates.

[Install and try it](#install) · [Train a GAN](#train-a-gan) · [Research loop](docs/forge-hill-climb-process.md) · [API](docs/api.md#reference-index) · [Contributor guide](docs/contributing.md) · [Tests](docs/testing.md)

## How we investigate GAN failures

**What lets a GAN reach and sustain high sample quality with less energy?** We use
Forge, our experiment framework, to investigate why training breaks down.

| Starting point | Question | Example |
| --- | --- | --- |
| [Working theory](docs/theory-laws.md) | When should training fail, and why? | A large critic can memorize a small fixed dataset even if it sees every example at each update. |
| [Capability](docs/forge-capabilities.md) | What must any learner be able to do? | Generalize to fresh examples while still giving the generator useful feedback. |
| [Experiment](reports/forge/experiments/cap_finite_sample_critic_memorization.md) | Which observations distinguish competing explanations? | Change critic size or the supply of fresh data and measure the gap between training and held-out scores. |

A recipe proposes **how** to meet that demand. We also work backwards from a
surprise. A result can expose a shortcut in the test, reveal a missing
capability or change the theory. The original measurement stays on record.
[Follow the critic example from a surprising result to the next prediction](docs/forge-hill-climb-process.md#why-a-passing-control-changed-the-question).

## Current research default

**Unified-v21** uses constant learning rates and adjusts training without a step
schedule. [`get_recipe()`](particlegan/recipes.py) selects it today. Use
`get_recipe("unified_v21")` to pin it. Forge identifies this candidate as
[`unified-v21`](configs/forge/ideas/unified-v21.json).

```
Full suite     ████████████████████████████████████████████░░░░░░  68/77 PASS · 88.3%
```

On the recorded rev-27 NVIDIA L4 suite, **`unified-v21` passed 68 fixed full-suite
tests (69/78 total including diagnostic), failed 8, and had 1 hardware-blocked**
(+4 wins, 0 regressions vs matched `unified-v20`). Forge screening reached Tier 1.
Calibration remains blocked and independent confirmation is still open
(`default_adoption: false`).
[Unified results](reports/forge/families/unified.md) · [Full-suite outcomes](reports/forge/technique-inventory.md#full-suite-results--failures-included)

## Install

Requires Python 3.11+. The library installs PyTorch and NumPy as dependencies.

```bash
python -m pip install particlegan
```

For the development examples, use the guide and scripts from the same checkout.
In a virtual environment, run the [quickstart](examples/quickstart_gan.py) on CPU.
It prints the resolved recipe and progress. The first command saves after one
update. The second resumes and prints `Saved step 2 to runs/quickstart.pt`.

```bash
git clone --branch develop https://github.com/HyperGAN/ParticleGAN.git
cd ParticleGAN
python -m pip install -e '.[dev,experiments]'
python -u examples/quickstart_gan.py --steps 2 --stop-after 1 --output runs/quickstart.pt
python -u examples/quickstart_gan.py --steps 2 --resume runs/quickstart.pt --output runs/quickstart.pt
```

This checks that training and checkpoint loading work. For the full CPU test
suite, follow the [test setup](docs/testing.md#full-cpu-suite), including
`images`, `lunar` and `hf`. For other workloads see [optional dependencies](#optional-dependencies).

## What ParticleGAN does

A [model family](#model-families) selects what is trained. A trainer preset
specifies how to update it. Use `GANTrainer` for an unconditional scalar GAN
or the [component API](docs/api.md#recipes-and-defaults) for your own PyTorch loop.

## Train a GAN

The example below trains on eight Gaussian clusters. Replace `real_batch` with
your data loader. Importing ParticleGAN disables multithreaded autograd scheduling
on the importing thread. [CPU operator thread pools and CUDA parallelism are unchanged.](docs/api.md#gantrainer)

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

Each step updates the critic, draws fresh particles, then updates the generator
and prior. `trainer.sample(1024)` returns 1,024 two-dimensional samples using
live weights with output noise disabled. The [caller-owned example](examples/pytorch_loop.py)
illustrates the component factories and reuses a single fake batch across both
updates. See [the trainer contract](docs/api.md#gantrainer) for the differences.

Without `prior=`, the trainer builds a randomly drawn particle table. Networks
and device placement belong to the caller. The trainer does not reinitialize
supplied modules, so load pretrained weights before constructing it and
initialize only fresh parameters. Optimizers exclude frozen parameters while
retaining gradients through frozen modules to trainable inputs.

Use `get_recipe()` for a new run. To resume, restore the saved recipe with
`Recipe.from_dict(saved_fields)`, construct the same networks and load the
trainer and data pipeline state. The [quickstart](examples/quickstart_gan.py)
saves both. For inference alone, see [exporting a generator and its prior](docs/api.md#inference-and-checkpoints).

For categorical data and wide continuous feature vectors, see the
[BISPF input-domain walkthrough](docs/bispf-input-domains.md). It includes a
checked numerical example and a runnable four-category GAN with training GIF,
quality metrics and checkpoint continuation.

## Discrete and continuous outputs (norm-less models)

When training normalization-free generators and critics (no `LayerNorm`, `RMSNorm`, or `BatchNorm`) on discrete or mixed discrete/continuous targets:

- **Use unbounded `nn.Linear` output heads targeting finite coordinates** (`{-1, +1}`, `{0, 1}`, `[0, 1]`, `[-1, 1]`) — never `softmax`, `tanh`, or logit softcaps inside `G` during training. Exact discrete vertices (`{0, 1}`, `{-1, +1}`) sit at `logits -> ±∞` under squashing maps, causing a norm-free `G` to grow activations unboundedly until `softmax`/`tanh` (`sech² -> 0`) freezes dead (unlike RGB images, whose pixels lie mostly inside `(-1, +1)` so `D` punishes `±1` saturation). Targeting finite real coordinates lets `D` immediately reject overshoots (`+1.0 -> +1.5`), keeping `G` anchored at `O(1)` with non-saturating gradients everywhere, as demonstrated in [`benchmarks/toy_audit/api_bytegan.py`](benchmarks/toy_audit/api_bytegan.py) (`SimpleMLPGenerator` in [`lib/toy_models.py`](lib/toy_models.py)). Decode discrete heads via `argmax` or thresholding and clamp continuous heads only at inference/evaluation time.
- **Keep norm-less critics (`D`) strictly linear-growth (`O(||h||)`) under R1/R2 penalties:** use `GELU`, `LeakyReLU`, or sigmoid-gated MoE throughout `D`; avoid `SwiGLU` and unnormalized quadratic/Hadamard products `a * b` (which turn `||∇D||²` into an `O(||h||⁴)` cliff that drives `GELU` units dead), and avoid pairing unpenalized (`penalty = 0`) auxiliary critic losses with penalized adversarial losses on a shared trunk.
- **Variable-length sequences in norm-less transformers:** use learned `<PAD>` embeddings with plain unmasked `scaled_dot_product_attention` to keep architectures vanilla and on FlashAttention SDPA fast paths, applying sequence masks only at eval-time `argmax` decoding if needed.

See the [discrete and continuous outputs guide](docs/discrete-and-continuous-outputs.md) for full details and code patterns.

## Results and status

### How Forge compares recipes

Forge tests candidate recipes on small problems such as covering a grid of
100 modes, recovering latent codes and sustaining quality over longer runs.
The [inventory](reports/forge/technique-inventory.md) reports which numerical
gates each recipe passed. We also measure the energy needed to reach and
sustain quality on matched hardware. The [research loop](docs/forge-hill-climb-process.md)
explains how these results inform the [working theory](docs/theory-laws.md)
and which controls and independent checks a conclusion still needs.

- **Learning the prior helped on some tasks.** In the matched prior ablation (only
  the prior policy changes), the learned particle table passes 7/15 graded toys
  against 5/15 for a frozen table and 5/15 for fresh Gaussian noise, with ring16
  sample quality `hq` 0.95 vs 0.61 / 0.53
  ([ablation](reports/prior-ablation-2026-10-25/README.md)).
- **Removing a mechanism can reduce quality.** Removing 2D Newton–Schulz
  reduced `grid100` from 0.9929 to 0.0244. The Laguerre mass balancing
  ablation recorded 7/15 passes against 14/16 for its reference
  ([Unified family report](reports/forge/families/unified.md)).
- **Energy use fell and conditional coverage rose on matched hardware.** Unified-v21
  lifts Tier-1 required passes from 11/14 to 14/14 (`44/45` required, `+4` net wins /
  `0` regressions on rev-27 L4) while matching `unified-v20` on the rev-26 policy at
  `547.01 kJ` (`-2.5%` vs `unified-v20`'s `561.30 kJ`, `-18.3%` vs `unified-v19`'s `669.94 kJ`).

### Reading the evidence

The [capability matrix](reports/forge/technique-inventory.md#capability-matrix)
counts whole experiments that directly test each capability. Check which
condition missed its threshold before explaining a failure. In a
[conditional memorization test](reports/forge/experiments/cap_cond_finite_sample_memorization.md),
Unified-v21 passed the large-critic checks. The **small critic** missed two
limits, so the experiment failed. [Trace this result back to the theory](docs/forge-hill-climb-process.md#how-to-read-a-capability-matrix-cell).

Explore the live research and benchmark evidence across three synchronized views.

- **[Research Portal (GitHub Pages)](https://hypergan.github.io/ParticleGAN/)** — searchable documentation portal with interactive leaderboard, NVML energy Pareto scatter, evolving laws, family narratives, and dedicated per-experiment pages.
- **[Interactive Leaderboard Space (Hugging Face)](https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard)** — live receipt explorer, Laws × Family matrix, Experiment Deep-Dive schematics, and side-by-side training GIFs streamed from [`HyperGAN/particlegan-forge-evidence`](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence).
- **[Technique Inventory (GitHub)](reports/forge/technique-inventory.md)** — the single canonical status page in Git (including the generated **[Capability Matrix](reports/forge/technique-inventory.md#capability-matrix)** showing the active hill-climb frontier across top families), alongside **[Experiments, capabilities and working theory](reports/forge/LAWS_HUB.md)** and the **[Experiment Catalog](reports/forge/experiments/README.md)**. Other report pages are historical records.

The published results below identify their recipe, task and hardware cohort.

- **The selected public default and promoted rev-27 screening cohort (`unified-v21`) are explicitly disclosed.** Across matched
  single-`source_digest` Colab NVIDIA L4 Forge evaluations (`28e07bfc8`, snapshot `ced38a411fcb`,
  `seed = 0`, `deterministic_orthogonal_`), the selected research default **`unified-v21`**
  (`DEFAULT_RECIPE = "unified_v21"`, `particlegan/_unified_v21/`, `default_adoption: false`) reaches
  **`Screening Tier 1`** (`18/18` Tier-1 PASS = `14/14` required [+3 vs `v20`'s `11/14`] + `4/4`
  stretch), **`44/45` required PASS** (`+3` vs `v20`'s `41/45`; **`105/110`** counted view
  requirements = `31/31` T1, `67/72` T2, `7/7` T3), **`68/77` fixed full suite (`88.3%`) /
  `69/78` total (`69/77` non-blocked runnable = `89.6%`)** (`24/32` stretch [+1 vs `v20`] + `1/1`
  diagnostic `bn_dcgan_rgb32_b256_diagnostic`, `0` INVALID, `0` INCOMPLETE/TIMEOUT, `1` expected L4
  hardware `BLOCKED` `grid25_convergence_efficiency`, `686.11 kJ` NVML energy / `5.51 h` wall),
  **`+4` net wins (`0` regressions)** vs matched `unified-v20` (`65/78` rev-27) by flipping
  **`cap_cond_carrier_lockdown`** (T1-req), **`cap_cond_fiber_bipolar_det`** (T1-req),
  **`cap_cond_secant_and_thermal`** (T1-req), and **`cap_highd_cond_fiber_bank`** (T2-str) UP to
  PASS, **`65/71` (`64/70` fixed = `91.4%`, `0` diffs)** on the rev-26 comparison policy at
  **`547.01 kJ`** (`-2.5%` / `-14.29 kJ` vs `unified-v20`'s `561.30 kJ`), **`3/3`** Tier-3 endurance
  (`ring_extension_v2`, `five_word_joint_hold_v2`, `grid100_14k`), and **`21/26` runnable PASS
  (`13/17` dynamical probes: `1/3` L1, `3/3` L2, `3/5` L3, `5/5` L4, `1/1` L5; `0` diffs vs `v20`)**
  on Colab NVIDIA L4 `aligned-laws-v5` at **`75.30 kJ`** for the 17 probes (`-4.0%` vs
  `unified-v20`'s `78.45 kJ`; `188.11 kJ` across 26 runnable tasks). Prior presets
  **`unified_v20`** (`get_recipe("unified_v20")`, 0.18.x default, `de32c8c19f67`, uncontended L4
  `dcgan_r256` record `5.178 J/step` / `90.93 ms/step` in
  [`l4-unified-v20-energy-benchmark.json`](reports/forge/studies/l4-unified-v20-energy-benchmark.json)),
  **`unified_v19`** (`get_recipe("unified_v19")`, 0.17.0 default, `98ecdf47c2b3`,
  `17/17` L4 `aligned-laws-v5` probes at `5.64 kJ/PASS`, `65/70` fixed / `66/71` total rev-26 PASS,
  [`l4-unified-v19-energy-benchmark.json`](reports/forge/studies/l4-unified-v19-energy-benchmark.json)),
  **`unified_v18`** (`get_recipe("unified_v18")`, `ff1aacf48df6`,
  [`l4-unified-v18-energy-benchmark.json`](reports/forge/studies/l4-unified-v18-energy-benchmark.json)),
  and **`unified_v17`** (`get_recipe("unified_v17")`, `0.16.x`, `63ffef5de68b`, PR #709;
  [`readout-4073c1be`](reports/forge/records/readout-4073c1be2458b0743355360e.json),
  [`l4-unified-v15-v16-v17-energy-benchmark.json`](reports/forge/studies/l4-unified-v15-v16-v17-energy-benchmark.json),
  [`rtx-a6000-unified-v17-energy-benchmark.json`](reports/forge/studies/rtx-a6000-unified-v17-energy-benchmark.json))
  remain explicitly available (`particlegan/_unified_v20/` is preserved byte-identical to `origin/develop`).
  On the canonical [technique inventory](reports/forge/technique-inventory.md)
  (`configs/forge/selections/family-current-v1.json`, `discriminator_stability` rev-27 on
  `NVIDIA L4` across all 13 families with `default_adoption: false` and prior rev-26/rev-23/rev-22
  selections preserved byte-for-byte in `configs/forge/selections/history/` and
  `manifest.archived_policies`),
  `unified` pins **`unified-v21`** (`68/77` fixed full suite = `88.3%`, `69/78` total, `105/110`
  counted view requirements, `Screening Tier 1`), `axiom` pins
  `axiom-v6` (`31/77` fixed, `56/110` counted view requirements), and `wfr_core`
  pins `wfr-core` (`19/77` fixed, `47/110` counted view requirements); full
  rev-27 L4 receipts, freshly rendered actual-training GIFs, and NVIDIA L4 NVML energy benchmarks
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
  qualification is incomplete, and all remaining `unified-v21` non-passes (`8` rev-27 FAIL:
  `vector_anisotropic`, `fl_law4_cond_swap_deep_critic_v2`, `global_minima_algebraic_net`,
  `cap_cond_finite_sample_memorization`, `cap_small_batch_critic_generalization`,
  `fl_law1_aniso_unequal_modes`, `model_misgan_four_mode`, `slider_adapter_combined_stretch`;
  `1` expected L4 hardware `BLOCKED`: `grid25_convergence_efficiency`) stay explicitly visible.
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

**Changing the default.** The model-family factories inherit the
[current research default](#current-research-default) from `DEFAULT_RECIPE` in
[particlegan/recipes.py](particlegan/recipes.py). Explicit presets such as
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

## Optional dependencies

| Extra | Adds | Needed for |
| --- | --- | --- |
| `dev` | pytest and Ruff | tests and lint checks |
| `experiments` | NumPy, Matplotlib, Pillow, PyYAML, POT, SciPy | examples, `python -m experiments.forge` and the toy benchmarks |
| `images` | torchvision, Pillow, torch-fidelity, SciPy <1.18, tqdm | CIFAR and other image experiments, FID |
| `mog` | SciPy | faster exact nearest-neighbour calibration of mixture-of-Gaussians priors (falls back to Torch without it) |
| `gym` | Gymnasium with Box2D | Gym control experiments |
| `lunar` | the `gym` extra plus rich, Pillow and imageio | the Lunar Lander world model and controllers |
| `hf` | huggingface_hub and PyArrow | evidence publication and offline artifact tests |
| `docs` | MkDocs, Material and PyMdown Extensions | research portal build |

Version pins live in [`pyproject.toml`](pyproject.toml). For CUDA, install a
torch/torchvision build that matches your driver before installing the extras.

## Learn more

- [Contributor guide](docs/contributing.md) · [Running tests](docs/testing.md) · [Research glossary](RESEARCH_GLOSSARY.md#acronyms-and-short-names)
- [Working theory of adversarial learning](docs/theory-laws.md) · [Experiments, capabilities and working theory](reports/forge/LAWS_HUB.md) · [Unified-v20 energy benchmark](reports/forge/studies/l4-unified-v20-energy-benchmark.json)
- [Axiom v6 formulation study](reports/axiom/axiom-v6-study.md): official 11-study Forge evaluation of the `0.14.0` default `axiom` (`55/65` unique executed tasks PASS, `18/18` `t3-holdout`, `6/6` `dcgan_performance`, `8/10` `fl_law*`, `9/9` Four-Laws structural benchmark). Historical `axiom-v4` (`758b397a5`) comparative readouts stay archived in [axiom-study.md](reports/axiom/axiom-study.md), [design spec](reports/axiom/design-spec.md), and [Four-Laws benchmark](reports/axiom/four-laws-benchmark.md) (historical `9/9 PASS vs 0/9` table retracted; `scripts/axiom_four_laws_benchmark.py` repaired).
- [Optimized BISPF settings and measured behavior](reports/forge/bispf-optimized/README.md)
- [Discrete and continuous outputs in norm-less ParticleGAN](docs/discrete-and-continuous-outputs.md): why unbounded `nn.Linear` heads replace `softmax`/`tanh`/softcaps, linear-growth norm-less critics under R1/R2, and unmasked `<PAD>` transformer sequences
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
  [`pytorch_loop.py`](examples/pytorch_loop.py) (component loop with one shared fake batch),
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
