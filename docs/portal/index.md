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
  <a class="portal-card" href="capabilities/">
    <h3>Capabilities</h3>
    <p>Choose a question, see the tests that answer it and follow each recipe’s results.</p>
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

**What does one pass out of three mean?** Unified-v21 passed the original
critic test and missed the conditional and small-batch tests.
[Compare the three results](capabilities/resist_finite_sample_critic_memorization.md#family-unified)
and [see why the small critic mattered](research-loop/index.md#how-to-read-a-capability-matrix-cell).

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

    default = get_recipe()                    # Package research default (unified_v22)
    autoencoder = get_recipe("ae_gan", trainer="ka2")
    previous = get_recipe("unified_v21")      # Explicit 0.19.x Unified preset
    ```

If the example fails, [open a community issue](https://github.com/HyperGAN/ParticleGAN/issues)
with your ParticleGAN version and a minimal example using synthetic data.
For paid help integrating a recipe into your own PyTorch loop,
[contact 255labs](https://255labs.xyz/consulting/ai/custom-ai-pipelines.html?project=particlegan#contact).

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

!!! important "What the scores establish"
    `get_recipe()` selects `unified_v22` as the research default and the
    published Forge [technique inventory](technique-inventory.md) promotes
    `unified-v22` (`864a82e1744b`, snapshot `69c58fe23b55`: `73/86`
    non-diagnostic / `74/87` total PASS, `47/48` required, `108/113` view
    requirements, `+5` wins / `0/101` regressions vs `unified-v21`, `-5.6%`
    matched rev-28 energy `762.66 kJ` vs `808.01 kJ`, `-3.2%` rev-26 energy
    `529.77 kJ` vs `547.01 kJ`, and `21/26` runnable `aligned-laws-v5` at
    `181.53 kJ` [`-3.5%`] on NVIDIA L4; `default_adoption: false`).
    **Calibration remains blocked.** No recipe has independent confirmation
    of superiority.

    These runs use seed 0 and deterministic orthogonal initialization.
    Synthetic and discrete tasks test specific failures. Timing a DCGAN
    on noise tells us about compute cost. Natural-image quality and
    transfer to other runs remain open questions.

    Only `FAIL` records a numerical failure. Blocked, incompatible and
    unmeasured tests stay in the full-suite total. Check the
    [selection and tuning budgets](technique-inventory.md#full-suite-results--failures-included)
    before comparing recipes. [Open problems](studies/problems.md) ·
    [Hugging Face Space](https://huggingface.co/spaces/HyperGAN/particlegan-leaderboard)
