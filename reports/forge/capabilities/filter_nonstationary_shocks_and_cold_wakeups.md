<!-- Generated Forge capability guide -->

# Can training adapt when the signal suddenly changes?

[All questions](README.md) · [Non-Stationary Scale-Shock, Ramp vs. Spike & Cold-Wakeup Filtering](../LAWS_HUB.md#cap-filter_nonstationary_shocks_and_cold_wakeups) · [Law 4.2](../LAWS_HUB.md#law4_cond) · [Time and memory](../../../docs/theory-laws.md#35-temporal-filtering-online-temporal-filtering-and-scale-memory)

**Prediction.** Past gradients can keep updates too small after a sudden drop in scale. A coordinate with no recent activity can take an oversized first step when it becomes useful.

**What the controls tell us.** After 400 updates, one target shrinks by a factor of 1,000. In a separate run a silent coordinate becomes active. The test checks recovery and tracks the largest root mean square output on that coordinate over the next 25 updates. Another test checks for premature slowing when a small edit is hidden in a large input.

**Open question.** Does learning stall after the scale drop, or does the newly active coordinate move too far?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 2 of 2 passed

[`unified-v22` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_cond_carrier_lockdown)** · [High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)](../experiments/cap_cond_carrier_lockdown.md)
- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_temporal_shock_and_cold_wakeup)** · [Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup](../experiments/cap_temporal_shock_and_cold_wakeup.md)

<a name="family-axiom"></a>

### Axiom · 0 of 2 passed

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown)** · [High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)](../experiments/cap_cond_carrier_lockdown.md)
- **[FAIL](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup)** · [Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup](../experiments/cap_temporal_shock_and_cold_wakeup.md)

<a name="family-wfr_core"></a>

### WFR-Core · 0 of 2 passed

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown)** · [High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)](../experiments/cap_cond_carrier_lockdown.md)
- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup)** · [Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup](../experiments/cap_temporal_shock_and_cold_wakeup.md)

<a name="family-empf"></a>

### EMPF · 0 of 2 passed

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown)** · [High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)](../experiments/cap_cond_carrier_lockdown.md)
- **[FAIL](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup)** · [Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup](../experiments/cap_temporal_shock_and_cold_wakeup.md)

<a name="family-r1r2"></a>

### R1/R2 · 0 of 2 passed

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown)** · [High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)](../experiments/cap_cond_carrier_lockdown.md)
- **[FAIL](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup)** · [Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup](../experiments/cap_temporal_shock_and_cold_wakeup.md)

<a name="family-bcap-pure"></a>

### BCAP · 0 of 2 passed

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown)** · [High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)](../experiments/cap_cond_carrier_lockdown.md)
- **[FAIL](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup)** · [Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup](../experiments/cap_temporal_shock_and_cold_wakeup.md)

<a name="family-k3p"></a>

### K3P · 0 of 2 passed

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown)** · [High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)](../experiments/cap_cond_carrier_lockdown.md)
- **[FAIL](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup)** · [Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup](../experiments/cap_temporal_shock_and_cold_wakeup.md)

<a name="family-ka2"></a>

### KA2 · 0 of 2 passed

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown)** · [High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)](../experiments/cap_cond_carrier_lockdown.md)
- **[FAIL](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup)** · [Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup](../experiments/cap_temporal_shock_and_cold_wakeup.md)

<a name="family-bispf"></a>

### BISPF · 0 of 2 passed

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown)** · [High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)](../experiments/cap_cond_carrier_lockdown.md)
- **[FAIL](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup)** · [Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup](../experiments/cap_temporal_shock_and_cold_wakeup.md)

<a name="family-rhbi"></a>

### RHBI · 0 of 2 passed

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown)** · [High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)](../experiments/cap_cond_carrier_lockdown.md)
- **[FAIL](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup)** · [Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup](../experiments/cap_temporal_shock_and_cold_wakeup.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · 0 of 2 passed

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[UNKNOWN](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown)** · [High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)](../experiments/cap_cond_carrier_lockdown.md)
- **[FAIL](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup)** · [Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup](../experiments/cap_temporal_shock_and_cold_wakeup.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown)** · [High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)](../experiments/cap_cond_carrier_lockdown.md)
- **[BLOCKED](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup)** · [Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup](../experiments/cap_temporal_shock_and_cold_wakeup.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[UNKNOWN](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_cond_carrier_lockdown)** · [High-SNR Conditional Carrier Lockdown (Direct vs Residual 64D)](../experiments/cap_cond_carrier_lockdown.md)
- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_temporal_shock_and_cold_wakeup)** · [Non-Stationary 1000x Scale Shock & Late Cold-Coordinate Wakeup](../experiments/cap_temporal_shock_and_cold_wakeup.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Discrete-Conditioned 3D &#91;B,16,8&#93; (128D) Equilibrium Settling](../experiments/cap_3d_discrete_thermal_settling.md)
- [Combined LoRA slider test with two examples per update](../experiments/slider_adapter_combined_stretch.md)
