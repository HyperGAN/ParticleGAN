<!-- Generated Forge capability guide -->

# Can the critic generalize beyond its training examples?

[All questions](README.md) · [Finite-Sample Overcapacity Critic Generalization](../LAWS_HUB.md#cap-resist_finite_sample_critic_memorization) · [Law 2.4](../LAWS_HUB.md#law2_gen) · [Critic feedback](../../../docs/theory-laws.md#32-potential-force-potential-force-and-dissipation-geometry) · [Finite-data generalization](../../../docs/theory-laws.md#principle-c-empirical-generalization--finite-dataset-empirical-support-generalization)

**Prediction.** A large critic can learn to recognize 256 familiar examples and give fresh examples much lower scores. A flat or slow-learning critic can hide the gap.

**What the controls tell us.** The original and conditional tests compare a large critic on fresh data with large and small critics on a fixed set. A third test uses batches of four or two with the large critic. The tests check feedback strength, sample quality and novelty alongside the score gap.

**Open question.** Why might the small critic miss both quality and generalization limits when the large critic passes the same conditional test?

[How a passing control changed the next prediction](../../../docs/forge-hill-climb-process.md#why-a-passing-control-changed-the-question)

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 1 of 3 passed

[`unified-v21` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_finite_sample_critic_memorization)** · [Original critic test](../experiments/cap_finite_sample_critic_memorization.md)
- **[FAIL](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_finite_sample_memorization)** · [Conditional critic test](../experiments/cap_cond_finite_sample_memorization.md). The large critic passed. The **small critic** missed two limits at the final check. Feature FID reached **57.76** (limit 55) and the overfitting ratio reached **0.610** (limit 0.55). The test required three consecutive passing checks at the end. [What this challenges](../../../docs/forge-hill-climb-process.md#how-to-read-a-capability-matrix-cell)
- **[FAIL](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_small_batch_critic_generalization)** · [Small-batch critic test](../experiments/cap_small_batch_critic_generalization.md). All three conditions missed the feature FID limit of 45 during the last three checks. The fresh stream reached 42.68 at the final check, but one passing check was insufficient.

<a name="family-axiom"></a>

### Axiom · 0 of 3 passed

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization)** · [Original critic test](../experiments/cap_finite_sample_critic_memorization.md)
- **[UNKNOWN](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization)** · [Conditional critic test](../experiments/cap_cond_finite_sample_memorization.md)
- **[UNKNOWN](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization)** · [Small-batch critic test](../experiments/cap_small_batch_critic_generalization.md)

<a name="family-wfr_core"></a>

### WFR-Core · 0 of 3 passed

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization)** · [Original critic test](../experiments/cap_finite_sample_critic_memorization.md)
- **[UNKNOWN](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization)** · [Conditional critic test](../experiments/cap_cond_finite_sample_memorization.md)
- **[UNKNOWN](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization)** · [Small-batch critic test](../experiments/cap_small_batch_critic_generalization.md)

<a name="family-empf"></a>

### EMPF · No measured result

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization)** · [Original critic test](../experiments/cap_finite_sample_critic_memorization.md)
- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization)** · [Conditional critic test](../experiments/cap_cond_finite_sample_memorization.md)
- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization)** · [Small-batch critic test](../experiments/cap_small_batch_critic_generalization.md)

<a name="family-r1r2"></a>

### R1/R2 · No measured result

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization)** · [Original critic test](../experiments/cap_finite_sample_critic_memorization.md)
- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization)** · [Conditional critic test](../experiments/cap_cond_finite_sample_memorization.md)
- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization)** · [Small-batch critic test](../experiments/cap_small_batch_critic_generalization.md)

<a name="family-bcap-pure"></a>

### BCAP · No measured result

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization)** · [Original critic test](../experiments/cap_finite_sample_critic_memorization.md)
- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization)** · [Conditional critic test](../experiments/cap_cond_finite_sample_memorization.md)
- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization)** · [Small-batch critic test](../experiments/cap_small_batch_critic_generalization.md)

<a name="family-k3p"></a>

### K3P · No measured result

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization)** · [Original critic test](../experiments/cap_finite_sample_critic_memorization.md)
- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization)** · [Conditional critic test](../experiments/cap_cond_finite_sample_memorization.md)
- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization)** · [Small-batch critic test](../experiments/cap_small_batch_critic_generalization.md)

<a name="family-ka2"></a>

### KA2 · No measured result

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization)** · [Original critic test](../experiments/cap_finite_sample_critic_memorization.md)
- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization)** · [Conditional critic test](../experiments/cap_cond_finite_sample_memorization.md)
- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization)** · [Small-batch critic test](../experiments/cap_small_batch_critic_generalization.md)

<a name="family-bispf"></a>

### BISPF · No measured result

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization)** · [Original critic test](../experiments/cap_finite_sample_critic_memorization.md)
- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization)** · [Conditional critic test](../experiments/cap_cond_finite_sample_memorization.md)
- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization)** · [Small-batch critic test](../experiments/cap_small_batch_critic_generalization.md)

<a name="family-rhbi"></a>

### RHBI · No measured result

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization)** · [Original critic test](../experiments/cap_finite_sample_critic_memorization.md)
- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization)** · [Conditional critic test](../experiments/cap_cond_finite_sample_memorization.md)
- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization)** · [Small-batch critic test](../experiments/cap_small_batch_critic_generalization.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · No measured result

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization)** · [Original critic test](../experiments/cap_finite_sample_critic_memorization.md)
- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization)** · [Conditional critic test](../experiments/cap_cond_finite_sample_memorization.md)
- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization)** · [Small-batch critic test](../experiments/cap_small_batch_critic_generalization.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization)** · [Original critic test](../experiments/cap_finite_sample_critic_memorization.md)
- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization)** · [Conditional critic test](../experiments/cap_cond_finite_sample_memorization.md)
- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization)** · [Small-batch critic test](../experiments/cap_small_batch_critic_generalization.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_finite_sample_critic_memorization)** · [Original critic test](../experiments/cap_finite_sample_critic_memorization.md)
- **[UNKNOWN](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_finite_sample_memorization)** · [Conditional critic test](../experiments/cap_cond_finite_sample_memorization.md)
- **[UNKNOWN](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_small_batch_critic_generalization)** · [Small-batch critic test](../experiments/cap_small_batch_critic_generalization.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Combined LoRA slider test with two examples per update](../experiments/slider_adapter_combined_stretch.md)
