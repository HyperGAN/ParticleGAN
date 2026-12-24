<!-- Generated Forge capability guide -->

# Can a model learn with four-bit or eight-bit numbers?

[All questions](README.md) · [Low-Precision Quantized Training Tolerance](../LAWS_HUB.md#cap-tolerate_low_precision_quantization_noise) · [Law 4.2](../LAWS_HUB.md#law4_cond) · [Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)

**Prediction.** Rounding can erase small changes, leaving the model near the right average but with the wrong spread.

**What the controls tell us.** The tests emulate four-bit and eight-bit linear layers in forward and backward calculations. They check the mean, spread and distribution of generated samples against the same Gaussian target. Agreement with native hardware kernels remains unverified.

**Open question.** If the mean is right, does either format lose the target spread or distort the shape of the distribution?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 2 of 2 passed

[`unified-v22` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_mxfp8)** · [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-precision_gaussian_nvfp4)** · [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)

<a name="family-axiom"></a>

### Axiom · 1 of 2 passed

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8)** · [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- **[FAIL](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4)** · [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)

<a name="family-wfr_core"></a>

### WFR-Core · 0 of 2 passed

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8)** · [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4)** · [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)

<a name="family-empf"></a>

### EMPF · No measured result

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8)** · [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4)** · [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)

<a name="family-r1r2"></a>

### R1/R2 · No measured result

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8)** · [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4)** · [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)

<a name="family-bcap-pure"></a>

### BCAP · No measured result

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8)** · [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4)** · [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)

<a name="family-k3p"></a>

### K3P · No measured result

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8)** · [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4)** · [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)

<a name="family-ka2"></a>

### KA2 · No measured result

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8)** · [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4)** · [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)

<a name="family-bispf"></a>

### BISPF · No measured result

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8)** · [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4)** · [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)

<a name="family-rhbi"></a>

### RHBI · No measured result

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8)** · [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4)** · [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · No measured result

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8)** · [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4)** · [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8)** · [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4)** · [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_mxfp8)** · [Scalar Gaussian MXFP8 Quantized Training](../experiments/precision_gaussian_mxfp8.md)
- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-precision_gaussian_nvfp4)** · [Scalar Gaussian NVFP4 Quantized Training](../experiments/precision_gaussian_nvfp4.md)

## Direct tests outside the active matrix

These tests isolate the capability but do not contribute to the family counts.

- [Aligned Law 4.2 Probe: Scale-Matched 1e-4 vs 1e+3 Twins & 4-Bit NVFP4 Software Quantization](../experiments/fl_law4_cond_scale_shock_and_nvfp4.md)
