<!-- Generated Forge capability guide -->

# Can every byte get its own distinct code?

[All questions](README.md) · [Exact Discrete Codebook Recovery](../LAWS_HUB.md#cap-recover_exact_discrete_codebook) · [Law 1.2](../LAWS_HUB.md#law1_chart) · [Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)

**Prediction.** With exactly 256 codes for 256 possible bytes, decoding two codes to the same byte leaves another byte missing. Average bit error can stay low.

**What the controls tell us.** The noiseless byte test counts distinct valid bytes and measures bit error across all 256 particles. The dictionary test also checks that encoding and decoding each byte returns the original.

**Open question.** If the generator covers all 256 bytes, does the encoder route each input back to a code for that byte?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 2 of 2 passed

[`unified-v22` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_bigan_dictionary)** · [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-bytegan_hypercube8)** · [ByteGAN: 256-Mode 8D Binary Hypercube Codebook](../experiments/bytegan_hypercube8.md)

<a name="family-axiom"></a>

### Axiom · 2 of 2 passed

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary)** · [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- **[PASS](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8)** · [ByteGAN: 256-Mode 8D Binary Hypercube Codebook](../experiments/bytegan_hypercube8.md)

<a name="family-wfr_core"></a>

### WFR-Core · 0 of 2 passed

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary)** · [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8)** · [ByteGAN: 256-Mode 8D Binary Hypercube Codebook](../experiments/bytegan_hypercube8.md)

<a name="family-empf"></a>

### EMPF · No measured result

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary)** · [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8)** · [ByteGAN: 256-Mode 8D Binary Hypercube Codebook](../experiments/bytegan_hypercube8.md)

<a name="family-r1r2"></a>

### R1/R2 · No measured result

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary)** · [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8)** · [ByteGAN: 256-Mode 8D Binary Hypercube Codebook](../experiments/bytegan_hypercube8.md)

<a name="family-bcap-pure"></a>

### BCAP · No measured result

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary)** · [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8)** · [ByteGAN: 256-Mode 8D Binary Hypercube Codebook](../experiments/bytegan_hypercube8.md)

<a name="family-k3p"></a>

### K3P · No measured result

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary)** · [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8)** · [ByteGAN: 256-Mode 8D Binary Hypercube Codebook](../experiments/bytegan_hypercube8.md)

<a name="family-ka2"></a>

### KA2 · No measured result

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary)** · [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8)** · [ByteGAN: 256-Mode 8D Binary Hypercube Codebook](../experiments/bytegan_hypercube8.md)

<a name="family-bispf"></a>

### BISPF · No measured result

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary)** · [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8)** · [ByteGAN: 256-Mode 8D Binary Hypercube Codebook](../experiments/bytegan_hypercube8.md)

<a name="family-rhbi"></a>

### RHBI · No measured result

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary)** · [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8)** · [ByteGAN: 256-Mode 8D Binary Hypercube Codebook](../experiments/bytegan_hypercube8.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · No measured result

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary)** · [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8)** · [ByteGAN: 256-Mode 8D Binary Hypercube Codebook](../experiments/bytegan_hypercube8.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary)** · [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8)** · [ByteGAN: 256-Mode 8D Binary Hypercube Codebook](../experiments/bytegan_hypercube8.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-bytegan_bigan_dictionary)** · [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-bytegan_hypercube8)** · [ByteGAN: 256-Mode 8D Binary Hypercube Codebook](../experiments/bytegan_hypercube8.md)
