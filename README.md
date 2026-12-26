# ParticleGAN

![ParticleGAN — conceptual artwork of luminous particles flowing into distinct clusters](docs/media/readme/particlegan-hero.png)

[![Tests](https://github.com/HyperGAN/ParticleGAN/actions/workflows/tests.yml/badge.svg)](https://github.com/HyperGAN/ParticleGAN/actions/workflows/tests.yml)

**GANs with a learnable particle prior, for PyTorch.**

ParticleGAN draws latent codes from a table of vectors called *particles*.
By default, the generator and the table learn together. You supply the networks
and data. A *recipe* selects the losses, optimizers, critic penalty and prior updates.

[Install and try it](#install) · [Train a GAN](#train-a-gan) · [Research portal](https://hypergan.github.io/ParticleGAN/) · [Research loop](docs/forge-hill-climb-process.md) · [API](docs/api.md#reference-index) · [Contributor guide](docs/contributing.md) · [Tests](docs/testing.md)

## How we investigate GAN failures

**What lets a GAN reach and sustain high sample quality with less energy?** We use
Forge, our experiment framework, to investigate why training breaks down.

- **[Working theory](docs/theory-laws.md) · When should training fail?**
  A large critic can memorize a small fixed dataset even if it sees every example at each update.
- **[Capability](reports/forge/capabilities/resist_finite_sample_critic_memorization.md) · What must the learner do?**
  The critic must generalize to fresh examples while still giving the generator useful feedback.
- **[Experiment](reports/forge/experiments/cap_finite_sample_critic_memorization.md) · How can we tell?**
  Change critic size or the supply of fresh data. Compare scores on training and held-out examples and check sample quality.

A recipe proposes **how** to meet that demand. We also work backwards from a
surprise. A result can expose a shortcut in the test, reveal a missing
capability or change the theory. The original measurement stays on record.
[Follow the critic example](docs/forge-hill-climb-process.md#why-a-passing-control-changed-the-question) · [Browse capabilities by question](reports/forge/capabilities/README.md)

## Current research default

**Unified-v22** uses constant learning rates and adjusts training without a step
schedule. [`get_recipe()`](particlegan/recipes.py) selects it today. Use
`get_recipe("unified_v22")` to pin it (or `get_recipe("unified_v21")` for the
0.19.x default). Forge identifies this candidate as
[`unified-v22`](configs/forge/ideas/unified-v22.json).

```
Full suite     ██████████████████████████████████████████░░░░░░░░  73/86 PASS · 84.9%
```

On NVIDIA L4 revision 28 (`864a82e1744b`, snapshot `69c58fe23b55`), **73 of 86
non-diagnostic tests passed (`74/87` including the separate diagnostic), 12 failed
and 1 was hardware-blocked**, gaining **+5 passes over `unified-v21` with zero
regressions** (`17/17` Tier-1 required, `47/48` required, `3/3` Tier-3 endurance)
while reducing matched 86-task suite energy by **-5.6%** (`762.66 kJ` vs `808.01 kJ`;
`764.84 kJ` across all 87 tasks) and rev-26 comparison energy by **-3.2%** (`529.77 kJ`
vs `547.01 kJ`). Calibration remains blocked and independent confirmation is open
(`default_adoption: false`). [Unified results](reports/forge/families/unified.md) · [Full-suite outcomes](reports/forge/technique-inventory.md#full-suite-results--failures-included)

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

In shared or multi-repo virtual environments, verify that `import particlegan`
resolves cleanly to your checkout with `unified_v22` and zero shadow-import
collisions (no manual `PYTHONPATH` required):

```bash
cd /tmp && env -u PYTHONPATH particlegan-doctor --require-recipe unified_v22
```

See the [editable install and environment hygiene guide](docs/editable-install-hygiene.md)
for `--no-build-isolation --no-deps -e .` upgrades, PEP 660 shadow-import
troubleshooting, and downstream `unified_v22` integration details.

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
- **Energy use fell while conditional and 3D sequence coverage rose on matched hardware.**
  Unified-v22 lifts Tier-1 required passes from 14/14 to 17/17 (`47/48` required,
  `+5` net wins / `0` regressions on rev-28 L4 over `unified-v21`) while cutting
  rev-26 comparison energy to `529.77 kJ` (`-3.2%` vs `unified-v21`'s `547.01 kJ`,
  `-5.6%` vs `unified-v20`'s `561.30 kJ`, `-20.9%` vs `unified-v19`'s `669.94 kJ`).

### Reading the evidence

The [capability matrix](reports/forge/technique-inventory.md#capability-matrix)
counts whole experiments that directly test each capability. Unified-v22
passed [one of three tests of critic generalization](reports/forge/capabilities/resist_finite_sample_critic_memorization.md#family-unified).
In the [conditional test](reports/forge/experiments/cap_cond_finite_sample_memorization.md),
the large critic passed. The **small critic** missed both the sample quality
and overfitting limits. That result challenges an explanation based on the
large critic’s capacity alone. [Follow the measurements back to the theory](docs/forge-hill-climb-process.md#how-to-read-a-capability-matrix-cell).

- On [GitHub Pages](https://hypergan.github.io/ParticleGAN/), start with a
  question and compare the experiments that test it.
- In the [Hugging Face Space](https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard),
  search for a capability and inspect each recipe’s results, measurements and training clips.
  The [dataset](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence) has the underlying tables.
- On GitHub, the [technique inventory](reports/forge/technique-inventory.md)
  is the current leaderboard. Follow the [theory map](reports/forge/LAWS_HUB.md)
  or look up a task in the [experiment catalog](reports/forge/experiments/README.md).

### Why the pass counts differ

The [Unified family report](reports/forge/families/unified.md) follows the same
recipe across several ways of counting. The revision 28 results on NVIDIA L4
come from one source (`864a82e1744b`, snapshot `69c58fe23b55`), seed 0 and
`deterministic_orthogonal_` initialization.

- **47/48 required tests passed.** These are the distinct tests that determine
  screening progress. Unified-v22 passed all 17 Tier 1 requirements, up from
  14 for Unified-v21. Tier 2 and Tier 3 qualification remain incomplete.
- **108/113 requirements passed.** Several views require the same tests.
  Counting each use gives 34/34 in Tier 1, 67/72 in Tier 2 and 7/7 in Tier 3.
- **73/86 full-suite tests passed.** Add 26/38 stretch tests to the 47 required
  passes. The batch-normalization diagnostic passed separately. The recorded
  evaluation across all 87 tasks used 764.84 kJ over 6.21 hours.

<details>
<summary>Which tests changed or failed on revision 28?</summary>

Unified-v22 gained three Tier-1 required passes (`cap_3d_tensor_reshape_and_op_parity`,
`cap_3d_small_strata_dispersion`, `cap_3d_transformer_margin_saturation`) and two
Tier-2 stretch passes (`cap_3d_seq_probe_efficiency`, `cap_3d_mixed_cond_stratum_scaling`)
over the matched Unified-v21 run, with zero regressions across all 101 runnable tasks.
Tier 1 including stretch reached 21/22. All three endurance tests passed
(`ring_extension_v2`, `five_word_joint_hold_v2`, `grid100_14k`).

Twelve tests failed numerically.

- `vector_anisotropic`
- `fl_law4_cond_swap_deep_critic_v2`
- `global_minima_algebraic_net`
- `cap_cond_finite_sample_memorization`
- `cap_small_batch_critic_generalization`
- `fl_law1_aniso_unequal_modes`
- `model_misgan_four_mode`
- `slider_adapter_combined_stretch`
- `cap_3d_discrete_cond_diversity`
- `cap_3d_sparse_critic_revival`
- `cap_3d_discrete_thermal_settling`
- `seq3d_bytegan_transformer_stretch`

The hardware requirement blocked `grid25_convergence_efficiency` on L4.
There were no invalid, incomplete or timed-out runs. The blocked task stays
in the denominator. [Check the individual gates](reports/forge/families/unified.md#current-benchmark).

</details>

<details>
<summary>Earlier policies, energy measurements and selection history</summary>

The revision 26 comparison uses a smaller suite. Unified-v22, Unified-v21 and
Unified-v20 passed the same 64/70 fixed tests (65/71 with the diagnostic).
They used 529.77 kJ, 547.01 kJ and 561.30 kJ respectively (`-3.2%` vs `v21`,
`-5.6%` vs `v20`). On the separate `aligned-laws-v5` L4 comparison, Unified-v22
passed 21/26 runnable tasks (0 diffs vs `v21`) using 181.53 kJ (`-3.5%` vs
Unified-v21's 188.11 kJ). The 17 dynamics probes used 77.81 kJ (13 passes across
Laws 1–5: 1/3, 3/3, 3/5, 5/5 and 1/1).

Earlier presets are available by name. Compare hardware and workloads
before comparing their energy costs.

- `unified_v21` (`0.19.x` default, `28e07bfc8`, snapshot `ced38a411fcb`):
  68/77 fixed rev-27 passes (`69/78` total) at 686.11 kJ on L4.

- [`unified_v20` on L4](reports/forge/studies/l4-unified-v20-energy-benchmark.json)
  (0.18.x default, `de32c8c19f67`). Its uncontended DCGAN r256 measurement
  was 5.178 J/step and 90.93 ms/step.
- [`unified_v19` on L4](reports/forge/studies/l4-unified-v19-energy-benchmark.json)
  (0.17.0 default, `98ecdf47c2b3`). It passed 17/17 `aligned-laws-v5` probes
  at 5.64 kJ/PASS and 65/70 fixed tests on revision 26 (66/71 with the diagnostic).
- [`unified_v18` on L4](reports/forge/studies/l4-unified-v18-energy-benchmark.json)
  (`ff1aacf48df6`).
- [`unified_v17` readout](reports/forge/records/readout-4073c1be2458b0743355360e.json)
  (0.16.x, `63ffef5de68b`, PR #709) with separate
  [L4](reports/forge/studies/l4-unified-v15-v16-v17-energy-benchmark.json) and
  [RTX A6000](reports/forge/studies/rtx-a6000-unified-v17-energy-benchmark.json) results.

The [selection record](configs/forge/selections/family-current-v1.json)
identifies the recipe for each family. The [inventory](reports/forge/technique-inventory.md)
keeps older measurements tied to their sources. For example,
[Axiom v6](reports/forge/families/axiom.md) has 31/77 full-suite passes and
56/110 counted requirements. [WFR-Core](reports/forge/families/wfr_core.md)
has 19/77 and 47/110 respectively. See the [Axiom v6 study](reports/axiom/axiom-v6-study.md)
and [selection history](configs/forge/selections/history/).

[Calibration](reports/forge/studies/r3-calibration-holdout.md) remains blocked.
The [November 8](reports/forge/evidence-corrections-2026-11-08.json) and
[November 26](reports/forge/evidence-corrections-2026-11-26.json) corrections
explain which conclusions the original measurements support.

</details>

### Controlled comparisons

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

The lead [`100gaussians.gif`](100gaussians.gif) preserves the **0.19.1** Unified-v21 (`get_recipe("unified_v21")`) training run on the Forge `grid100` `MoGParticlePrior(20000, σ=0.025, standardize=False)` cohort; the stripes GIF preserves the archived **0.19.x** `unified-v21` canonical rev-27 `img_stripes2` run on NVIDIA L4 (retained until HF media upload refreshes `unified-v22`, whose promoted rev-28 `img_stripes2` PASS receipt is at [`d3dc1583ea20`](reports/forge/technique-receipts/d3dc1583ea204800a140b112d309d032.json)); the third animation retains the opt-in E22 preset identity.

| Animation | Recipe | What it shows | Pass/fail metric | Result |
| --- | --- | --- | --- | --- |
| [`100gaussians.gif`](100gaussians.gif) | **Archived 0.19.1 default** (`get_recipe("unified_v21")`) with the Forge `grid100` task prior (`MoGParticlePrior(20000, σ=0.025, standardize=False)`). | 100-Gaussian grid, public deterministic initialization, protocol seed 0, 7,000 updates (live weights, clean sampling, 248.5 s on RTX A6000). | All 100 modes with ≥10 samples within 3σ, **and** `hq` (share of samples within 3σ) ≥ 0.95, at each of 5 terminal checks. | **PASS**: 100/100 modes, `hq` 98.09% (5/5 terminal checks 96.68%–98.69%), Mode TV `0.04735`, Sliced W1 `0.05678`, core width ratio `1.002` ([receipt](reports/readme-100gaussians/README.md#current-default); archived 0.11.0 `unified_v11` PASS and 0.9.0 `ParticlePrior` FAIL retained [here](reports/readme-100gaussians/README.md#archived-0110-default-mogparticleprior-cohort)) |
| [stripes GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/fb96ff38121f4789f23eed038a7448a4dba15182/media/forge/leaderboard/unified/unified-v21/img_stripes2.gif) | **Archived 0.19.x `unified-v21`** (rev-27 canonical NVIDIA L4 run at `28e07bfc8`; promoted `unified-v22` rev-28 PASS at `864a82e1744b`) | Fixed 600-update `img_stripes2` image task (live weights, clean enumerated sampling, `24` saved observations) | The task's declared Forge gate (`2/2` modes and `hq` ≥ 0.90 across 5 terminal checks) | **PASS**: 2/2 modes, `hq` 100%, `mean_rmse` `0.00414`, `21/24` passing checks, `623.5 J` to sustained pass ([v21 receipt](reports/forge/technique-receipts/d62ed0d832854039870e6f9019ef67e1.json); [v22 receipt](reports/forge/technique-receipts/d3dc1583ea204800a140b112d309d032.json); archived 0.9.1 BISPF [stripes GIF](reports/forge/bispf-throughput/media/bispf-throughput-v1/img_stripes2.gif) & [readout](reports/forge/bispf-throughput/README.md)) |
| [E22 GIF](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/496272b90f1c06483db8ff1846ca5f07186d859d/media/e22-animation/e22-100gaussians.gif) | **Not the default.** Opt-in preset `get_recipe("e22", ...)` with an identity `nn.Linear(2, 2)` generator, a 20,000-row table, batch 2,048 and seed 1234 | Grid, rotated and staggered 100-Gaussian layouts, 7,000 updates each | Native gates: worst live precision over the last 5 checks ≥ 0.97 and worst centre error ≤ 0.20σ | **PASS** on all three layouts (precision .9822–.9851); the animation draws reach `hq` 98.3–98.6% ([E22 results](docs/e22.md#results), [animation](reports/e22-animation/README.md)). In the Forge suite, E22 is 0/115: its policy cohort is blocked or incompatible with the current task definitions. |

![0.19.1 default (unified_v21, MoGParticlePrior) on the 100-Gaussian grid: particle outputs, target modes and numerical learning curves (PASS: 100/100 modes, hq 98.1%)](100gaussians.gif)

![Actual training of Unified-v21 on the Forge img_stripes2 task on NVIDIA L4, with numerical quality observations (PASS: 2/2 modes, hq 100%)](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence/resolve/fb96ff38121f4789f23eed038a7448a4dba15182/media/forge/leaderboard/unified/unified-v21/img_stripes2.gif)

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

## Support

For a bug, [open a community issue](https://github.com/HyperGAN/ParticleGAN/issues)
with your ParticleGAN version, the recipe and a minimal example that reproduces
the problem without private data.

For paid help integrating a ParticleGAN recipe into your own PyTorch loop,
[contact 255labs](https://255labs.xyz/consulting/ai/custom-ai-pipelines.html?project=particlegan#contact).
Describe your current training loop and how you measure sample quality.

## Contributors

- **Martyn Garcia** ([@martyn](https://github.com/martyn))
- **Mikkel Garcia** ([@mikkel](https://github.com/mikkel))

## Citation

```bibtex
@software{particlegan2025,
  author = {Martyn Garcia and Mikkel Garcia},
  title = {ParticleGAN: Learnable Priors for Stable GANs},
  year = {2025},
  url = {https://github.com/HyperGAN/ParticleGAN}
}
```

## License

MIT
