<!-- Generated Forge capability guide -->

# Does the training path depend on the clock or a restart?

[All questions](README.md) · [Horizon-Free & Checkpoint-Restart Invariance](../LAWS_HUB.md#cap-preserve_clockfree_restart_invariance) · [Law 4.2](../LAWS_HUB.md#law4_cond) · [Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)

**Prediction.** A recipe may depend on the step number or planned run length. A checkpoint that omits a running estimate can also change the next update.

**What the controls tell us.** The audit compares updates and saved state across four separate changes. It shifts step labels, changes the planned run length, varies evaluation frequency and resumes from a checkpoint. It also checks the recipe for clock dependencies a short run could miss.

**Open question.** Does the path change only on restart, or can changing a step label alone reproduce the difference?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 1 of 1 passed

[`unified-v22` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-clockfree_audit_measurement_v1)** · [Clock-Free & Restart Invariance Measurement](../experiments/clockfree_audit_measurement_v1.md)

<a name="family-axiom"></a>

### Axiom · 1 of 1 passed

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1)** · [Clock-Free & Restart Invariance Measurement](../experiments/clockfree_audit_measurement_v1.md)

<a name="family-wfr_core"></a>

### WFR-Core · 1 of 1 passed

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1)** · [Clock-Free & Restart Invariance Measurement](../experiments/clockfree_audit_measurement_v1.md)

<a name="family-empf"></a>

### EMPF · 1 of 1 passed

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1)** · [Clock-Free & Restart Invariance Measurement](../experiments/clockfree_audit_measurement_v1.md)

<a name="family-r1r2"></a>

### R1/R2 · 0 of 1 passed

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1)** · [Clock-Free & Restart Invariance Measurement](../experiments/clockfree_audit_measurement_v1.md)

<a name="family-bcap-pure"></a>

### BCAP · 1 of 1 passed

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1)** · [Clock-Free & Restart Invariance Measurement](../experiments/clockfree_audit_measurement_v1.md)

<a name="family-k3p"></a>

### K3P · 0 of 1 passed

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1)** · [Clock-Free & Restart Invariance Measurement](../experiments/clockfree_audit_measurement_v1.md)

<a name="family-ka2"></a>

### KA2 · 0 of 1 passed

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1)** · [Clock-Free & Restart Invariance Measurement](../experiments/clockfree_audit_measurement_v1.md)

<a name="family-bispf"></a>

### BISPF · 1 of 1 passed

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1)** · [Clock-Free & Restart Invariance Measurement](../experiments/clockfree_audit_measurement_v1.md)

<a name="family-rhbi"></a>

### RHBI · 1 of 1 passed

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1)** · [Clock-Free & Restart Invariance Measurement](../experiments/clockfree_audit_measurement_v1.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · 0 of 1 passed

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1)** · [Clock-Free & Restart Invariance Measurement](../experiments/clockfree_audit_measurement_v1.md)

<a name="family-atlas"></a>

### Atlas · 1 of 1 passed

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[PASS](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1)** · [Clock-Free & Restart Invariance Measurement](../experiments/clockfree_audit_measurement_v1.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-clockfree_audit_measurement_v1)** · [Clock-Free & Restart Invariance Measurement](../experiments/clockfree_audit_measurement_v1.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Five-Word Joint BiGAN 4k Retention Hold (v2, 600s Cap)](../experiments/five_word_joint_hold_v2.md)
- [100-Mode Grid 14k Endurance Continuation](../experiments/grid100_14k.md)
- [8-Mode Ring Standalone Long-Horizon Endurance (200+1200+300)](../experiments/ring_extension_v2.md)
