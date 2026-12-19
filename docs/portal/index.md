---
title: ParticleGAN Research Portal
hide:
  - navigation
  - toc
---

<section class="portal-hero">
<div class="portal-hero-grid">
  <div class="portal-hero-copy">
    <h1 class="portal-hero-title">ParticleGAN Research Portal</h1>
    <p class="portal-hero-lead">
      <strong>What lets a GAN reach stable sample quality with less energy?</strong>
    </p>
    <p class="portal-hero-sub">
      A working theory predicts when training will fail. A capability names what the
      learner needs to do. Forge experiments test that ability under controlled conditions.
      When the result surprises us, we revisit the recipe, the test, the capability
      or the theory itself.
    </p>
    <div class="portal-cta-row">
      <a class="md-button md-button--primary" href="research-loop/">Follow a critic that memorized its data</a>
      <a class="md-button" href="leaderboard/">Interactive leaderboard</a>
    </div>
  </div>
  <div class="portal-hero-media">
    <figure class="portal-hero-figure">
      <img src="assets/images/particlegan-hero.png" alt="ParticleGAN — conceptual artwork of luminous particles flowing into distinct clusters" loading="eager" />
      <figcaption>Illustration of a learnable particle prior.</figcaption>
    </figure>
  </div>
</div>
</section>

## Explore the research

<div class="portal-card-grid">
  <a class="portal-card" href="laws/theory-laws/">
    <h3>Working theory</h3>
    <p>What predicts a failure, and what observation would change the explanation?</p>
  </a>
  <a class="portal-card" href="laws/">
    <h3>Capabilities</h3>
    <p>Trace a learning demand to the theory behind it and the experiments that isolate it.</p>
  </a>
  <a class="portal-card" href="experiments/">
    <h3>Experiments</h3>
    <p>Inspect the controls, numerical gates and recorded outcomes for a particular task.</p>
  </a>
  <a class="portal-card" href="families/">
    <h3>Recipe families</h3>
    <p>See how each trainer tackles the problem and how much energy it uses to reach and sustain quality.</p>
  </a>
</div>

<span id="10-line-pytorch-quickstart"></span>

## PyTorch quickstart

Supply the generator and critic as ordinary PyTorch modules. The model family specifies what they learn. The trainer preset chooses the update rule, and `GANTrainer` runs the resolved recipe.

=== "PyTorch Training Loop"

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

=== "Install"

    ```bash
    # Core PyTorch library (Python 3.11+, PyTorch 2.13+)
    python -m pip install particlegan

    # From source with experiment & benchmark tooling
    git clone https://github.com/HyperGAN/ParticleGAN.git
    cd ParticleGAN
    python -m pip install -e '.[dev,experiments]'
    ```

=== "Named Presets"

    ```python
    from particlegan import get_recipe

    default = get_recipe()                    # Package research default (unified_v21)
    autoencoder = get_recipe("ae_gan", trainer="ka2")
    previous = get_recipe("unified_v20")      # Explicit 0.18.x Unified preset
    ```

<span id="how-the-research-ecosystem-connects"></span>

## From a surprising result to the next study

```mermaid
flowchart TD
    Result["Unexpected outcome or weak margin on a passing control"] --> Probe["Find or design a probe that isolates the demand"]
    Probe --> Theory["Check whether the working theory predicts the contrast"]
    Theory --> Study["State competing predictions and the capabilities to preserve"]
    Study --> Recipe["Test one global recipe against the controls"]
    Recipe --> Readout["Read the margins and joules to sustained quality"]
    Readout -->|Prediction misses| Probe
    Readout -->|Prediction holds| Target["Check the prediction on an untouched task"]
    Target -->|New observation| Result
```

!!! important "Scientific Governance & Provisional Evidence"
    - **Research-preview default & promoted rev-27 screening cohort, not a qualified winner:** `configs/forge/selections/family-current-v1.json` promotes `unified-v21` (`DEFAULT_RECIPE = "unified_v21"`, `28e07bfc8`, snapshot `ced38a411fcb`) for the `unified` family with `default_adoption: false`, while prior `get_recipe("unified_v20")` and `get_recipe("unified_v19")` remain explicitly available. Screening calibration under `configs/forge/calibration/criteria-v1.json` remains **`BLOCKED`**, and **no recipe in this repository is declared scientifically qualified**.
    - **Single-seed screening disclosure:** Forge screening runs use protocol `seed = 0` with deterministic orthogonal initialization across synthetic distributions, discrete visual benchmarks, and mock-noise DCGAN speed/energy workloads. Multi-seed and natural-image FID/Recall confirmation remain open.
    - **Failures and gaps remain visible:** Numerical `FAIL`, `BLOCKED`, `INCOMPATIBLE`, and `NOT MEASURED` outcomes stay distinct and are never dropped from fixed full-suite denominators. Tuning budgets and adaptive selection lineage are disclosed on every leaderboard row.
    - **Canonical source of truth:** See the [Canonical Forge Leaderboard](technique-inventory.md), [Unresolved Problems](studies/problems.md), and the [Interactive HF Leaderboard Space](https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard).
