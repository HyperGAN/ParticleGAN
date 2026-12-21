<!-- Generated Forge capability guide -->

# How much time and memory does a useful update cost?

[All questions](README.md) · [Per-Step Compute, Memory-State & Sync Economy](../LAWS_HUB.md#cap-minimize_per_step_compute_and_memory_overhead) · [Law 5.1](../LAWS_HUB.md#law5_step) · [Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting)

**Prediction.** Extra matrix operations and temporary copies can make training expensive even when the final weights look identical. Skipping the update can make a timing result look artificially good.

**What the controls tell us.** The CPU diagnostic requires Adam to reduce mean squared error by at least 10% on a fixed regression task. It compares optimizer time and matrix work with the forward and backward passes, then measures temporary memory and stored optimizer state separately.

**Open question.** Which limit does an accurate update reach first — time, temporary memory or stored state?

<a name="family-unified"></a>
<a name="family-axiom"></a>
<a name="family-wfr_core"></a>
<a name="family-empf"></a>
<a name="family-r1r2"></a>
<a name="family-bcap-pure"></a>
<a name="family-k3p"></a>
<a name="family-ka2"></a>
<a name="family-bispf"></a>
<a name="family-rhbi"></a>
<a name="family-release07-gan-v3"></a>
<a name="family-atlas"></a>
<a name="family-e22"></a>

## Direct tests by family

**No active test isolates this capability.** Diagnostic work can inform the question. There is no family score in the [matrix](../technique-inventory.md#capability-matrix).

## Direct tests outside the active matrix

These tests isolate the capability but do not contribute to the family counts.

- [Compute and memory cost of a warmed CPU optimizer update](../experiments/cpu_update_overhead.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [DCGAN quality and speed with batch normalization and batches of 256](../experiments/bn_dcgan_rgb32_b256_diagnostic.md)
- [DCGAN Throughput Benchmark: 64x64 Large Batch (B=64, W=64)](../experiments/dcgan_performance_b64.md)
- [DCGAN Throughput Benchmark: 256x256 RGB (B=16, W=64)](../experiments/dcgan_performance_r256.md)
- [DCGAN Throughput Benchmark: 64x64 RGB (B=16, W=64)](../experiments/dcgan_performance_r64.md)
- [DCGAN Throughput Benchmark: 64x64 Wide Channels (B=16, W=128)](../experiments/dcgan_performance_w128.md)
- [Law 5 tests of convergence, optimizer memory and energy to reach quality](../experiments/fl_law5_energy_action_frontier.md)
