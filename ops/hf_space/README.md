---
title: ParticleGAN Forge Leaderboard
emoji: ⚛️
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: Compare GAN recipes by capability, test results and energy
---

# ParticleGAN Forge Leaderboard

**Can the critic generalize beyond its training examples?** A GAN’s critic scores real and generated samples. On a small dataset it can learn to reward copies. The [research loop](https://hypergan.github.io/ParticleGAN/research-loop/#why-a-passing-control-changed-the-question) follows that prediction through the controls and the result that challenged it.

## Follow one result

1. Open the critic example at the top of the Space. You can also choose **Unified** and search `resist_finite_sample_critic_memorization` in the Task & Receipt Explorer.
2. [Unified-v21 passed one of three direct tests](https://hypergan.github.io/ParticleGAN/capabilities/resist_finite_sample_critic_memorization/#family-unified). It passed the original test and failed the conditional and small-batch tests. A fourth test uses this capability alongside others, so it adds context without changing the count.
3. Open the [conditional test](https://hypergan.github.io/ParticleGAN/experiments/cap_cond_finite_sample_memorization/). The large critic passed. The small critic missed both sample quality and generalization limits. The result leaves open why adding a condition changed the picture.

## Read the comparisons

- **Working theory and families.** Each law describes a prediction. A capability names what a learner needs to do. Select a cell to see the proposed mechanism, its limitations and the tests that isolate each capability.
- **Experiment counts.** Each law counts distinct experiments, including diagnostics. The explorer shows a row for each family and experiment. A diagnostic can help explain a failure without counting toward qualification.
- **Selected recipes.** The full suite counts each test once. Tier totals count shared tests in each applicable view. Open **Policy and budget** to check how a recipe was selected and which revision it ran under. The comparison policy can differ from the executed revision.
- **Measurements.** Open a task name to compare outcomes, limits and training GIFs across families. Select a row for its receipt. Share an experiment with `#experiment/<task_id>`. A separate diagnostic pass leaves the selected result unchanged.
- **Energy.** Select **Study records** to match the [Research Portal chart](https://hypergan.github.io/ParticleGAN/leaderboard/#pg-energy). **Receipt summaries** group runs that can overlap with those studies. Each links to one example receipt. Compare the same workload on the same GPU under the same load.

These are screening results. Unequal tuning budgets limit comparisons. Blocked, incompatible, unmeasured and error outcomes earn no pass credit and stay separate from numerical failures. A claim of superiority or a new public default requires accepted calibration and independent confirmation.

The Space reads [published evidence](https://huggingface.co/datasets/HyperGAN/particlegan-forge-evidence) from [ParticleGAN](https://github.com/HyperGAN/ParticleGAN). Browse the [Research Portal](https://hypergan.github.io/ParticleGAN/) or check the [full comparison and selection rules](https://github.com/HyperGAN/ParticleGAN/blob/develop/reports/forge/technique-inventory.md).

## Deploying updates

Run the preview from the repository root. The second command publishes the Space.

```bash
python ops/hf_space/deploy.py --dry-run
python ops/hf_space/deploy.py
```
