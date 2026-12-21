<!-- Generated Forge capability guide -->

# How much time, dispatch work, and memory does a useful update cost?

[All questions](README.md) · [Per-Step Compute, Memory-State & Sync Economy](../LAWS_HUB.md#cap-minimize_per_step_compute_and_memory_overhead) · [Law 5.1](../LAWS_HUB.md#law5_step) · [Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting)

**Prediction.** Extra matrix operations, discontinuous probe cliffs, per-stratum CPU loops under mixed high-cardinality conditioning, and temporary copies can make training slow or grow cost monotonically even when the final weights look identical. Skipping the update can make a timing result look artificially good.

**What the controls tell us.** The CPU diagnostic checks optimizer time, matrix work, temporary memory, and stored state on a regression step, while the sequence probes pair attention forward-count cliffs and high-vs-low-cardinality mixed-conditioning ATen dispatch scaling against non-trivial quality gates.

**Open question.** Which limit does an accurate update reach first — time, per-stratum compute growth, temporary memory or stored state?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · No measured result

[`unified-v21` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[UNKNOWN](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_3d_mixed_cond_stratum_scaling)** · [Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling](../experiments/cap_3d_mixed_cond_stratum_scaling.md)
- **[UNKNOWN](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_3d_seq_probe_efficiency)** · [Attention-Bound 3D Sequence Transformer Probe-Count Efficiency](../experiments/cap_3d_seq_probe_efficiency.md)

<a name="family-axiom"></a>

### Axiom · No measured result

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling)** · [Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling](../experiments/cap_3d_mixed_cond_stratum_scaling.md)
- **[UNKNOWN](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency)** · [Attention-Bound 3D Sequence Transformer Probe-Count Efficiency](../experiments/cap_3d_seq_probe_efficiency.md)

<a name="family-wfr_core"></a>

### WFR-Core · No measured result

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling)** · [Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling](../experiments/cap_3d_mixed_cond_stratum_scaling.md)
- **[UNKNOWN](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency)** · [Attention-Bound 3D Sequence Transformer Probe-Count Efficiency](../experiments/cap_3d_seq_probe_efficiency.md)

<a name="family-empf"></a>

### EMPF · No measured result

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling)** · [Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling](../experiments/cap_3d_mixed_cond_stratum_scaling.md)
- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency)** · [Attention-Bound 3D Sequence Transformer Probe-Count Efficiency](../experiments/cap_3d_seq_probe_efficiency.md)

<a name="family-r1r2"></a>

### R1/R2 · No measured result

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling)** · [Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling](../experiments/cap_3d_mixed_cond_stratum_scaling.md)
- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency)** · [Attention-Bound 3D Sequence Transformer Probe-Count Efficiency](../experiments/cap_3d_seq_probe_efficiency.md)

<a name="family-bcap-pure"></a>

### BCAP · No measured result

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling)** · [Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling](../experiments/cap_3d_mixed_cond_stratum_scaling.md)
- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency)** · [Attention-Bound 3D Sequence Transformer Probe-Count Efficiency](../experiments/cap_3d_seq_probe_efficiency.md)

<a name="family-k3p"></a>

### K3P · No measured result

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling)** · [Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling](../experiments/cap_3d_mixed_cond_stratum_scaling.md)
- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency)** · [Attention-Bound 3D Sequence Transformer Probe-Count Efficiency](../experiments/cap_3d_seq_probe_efficiency.md)

<a name="family-ka2"></a>

### KA2 · No measured result

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling)** · [Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling](../experiments/cap_3d_mixed_cond_stratum_scaling.md)
- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency)** · [Attention-Bound 3D Sequence Transformer Probe-Count Efficiency](../experiments/cap_3d_seq_probe_efficiency.md)

<a name="family-bispf"></a>

### BISPF · No measured result

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling)** · [Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling](../experiments/cap_3d_mixed_cond_stratum_scaling.md)
- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency)** · [Attention-Bound 3D Sequence Transformer Probe-Count Efficiency](../experiments/cap_3d_seq_probe_efficiency.md)

<a name="family-rhbi"></a>

### RHBI · No measured result

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling)** · [Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling](../experiments/cap_3d_mixed_cond_stratum_scaling.md)
- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency)** · [Attention-Bound 3D Sequence Transformer Probe-Count Efficiency](../experiments/cap_3d_seq_probe_efficiency.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · No measured result

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling)** · [Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling](../experiments/cap_3d_mixed_cond_stratum_scaling.md)
- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency)** · [Attention-Bound 3D Sequence Transformer Probe-Count Efficiency](../experiments/cap_3d_seq_probe_efficiency.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling)** · [Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling](../experiments/cap_3d_mixed_cond_stratum_scaling.md)
- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency)** · [Attention-Bound 3D Sequence Transformer Probe-Count Efficiency](../experiments/cap_3d_seq_probe_efficiency.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_mixed_cond_stratum_scaling)** · [Mixed Continuous + High-Cardinality Discrete 3D Stratum Compute Scaling](../experiments/cap_3d_mixed_cond_stratum_scaling.md)
- **[UNKNOWN](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_3d_seq_probe_efficiency)** · [Attention-Bound 3D Sequence Transformer Probe-Count Efficiency](../experiments/cap_3d_seq_probe_efficiency.md)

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
- [Stretch: Compound 3D &#91;B,32,16&#93; Zero-Norm 1D-RoPE Transformer Sequence ByteGAN](../experiments/seq3d_bytegan_transformer_stretch.md)
