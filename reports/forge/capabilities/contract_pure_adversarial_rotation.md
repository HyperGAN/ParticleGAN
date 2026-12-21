<!-- Generated Forge capability guide -->

# Do the generator and critic settle or keep circling?

[All questions](README.md) · [Pure Adversarial Symplectic Rotational Contraction](../LAWS_HUB.md#cap-contract_pure_adversarial_rotation) · [Law 4.3](../LAWS_HUB.md#law4_game) · [Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)

**Prediction.** Each player can react to the other’s last move and repeatedly overshoot. A good sample at one checkpoint can hide a persistent cycle.

**What the controls tell us.** The test pairs ordinary Gaussian training with a simple game where the generator learns only through the critic. It checks whether the orbit shrinks and whether oscillations persist near the end.

**Open question.** If ordinary training settles, does the cycle also shrink when the critic supplies the only feedback?

## Direct tests by family

The [matrix](../technique-inventory.md#capability-matrix) counts whole tests. Select a verdict for its measurements, limits and source. Only FAIL marks a numerical failure. UNKNOWN means no recorded result. These are screening results. Calibration and independent confirmation remain open.

[Unified](#family-unified) · [Axiom](#family-axiom) · [WFR-Core](#family-wfr_core) · [EMPF](#family-empf) · [R1/R2](#family-r1r2) · [BCAP](#family-bcap-pure) · [K3P](#family-k3p) · [KA2](#family-ka2) · [BISPF](#family-bispf) · [RHBI](#family-rhbi) · [GAN v3 release 0.7](#family-release07-gan-v3) · [Atlas](#family-atlas) · [E22](#family-e22)

<a name="family-unified"></a>

### Unified · 1 of 1 passed

[`unified-v21` · NVIDIA L4](../families/unified.md#cohort-cuda-9d2bdbde1716)

- **[PASS](../families/unified.md#cohort-cuda-9d2bdbde1716-experiment-cap_pure_adversarial_rotation)** · [Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](../experiments/cap_pure_adversarial_rotation.md)

<a name="family-axiom"></a>

### Axiom · 0 of 1 passed

[`axiom-v6` · NVIDIA L4](../families/axiom.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/axiom.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation)** · [Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](../experiments/cap_pure_adversarial_rotation.md)

<a name="family-wfr_core"></a>

### WFR-Core · 0 of 1 passed

[`wfr-core` · NVIDIA L4](../families/wfr_core.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/wfr_core.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation)** · [Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](../experiments/cap_pure_adversarial_rotation.md)

<a name="family-empf"></a>

### EMPF · 0 of 1 passed

[`empf-v8` · NVIDIA L4](../families/empf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/empf.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation)** · [Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](../experiments/cap_pure_adversarial_rotation.md)

<a name="family-r1r2"></a>

### R1/R2 · 1 of 1 passed

[`recipe-prior-refactor-r1r2-v1` · NVIDIA L4](../families/r1r2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/r1r2.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation)** · [Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](../experiments/cap_pure_adversarial_rotation.md)

<a name="family-bcap-pure"></a>

### BCAP · 0 of 1 passed

[`recipe-prior-refactor-bcap-pure-v1` · NVIDIA L4](../families/bcap-pure.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/bcap-pure.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation)** · [Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](../experiments/cap_pure_adversarial_rotation.md)

<a name="family-k3p"></a>

### K3P · 1 of 1 passed

[`recipe-prior-refactor-k3p-v1` · NVIDIA L4](../families/k3p.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/k3p.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation)** · [Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](../experiments/cap_pure_adversarial_rotation.md)

<a name="family-ka2"></a>

### KA2 · 1 of 1 passed

[`recipe-prior-refactor-ka2-v1` · NVIDIA L4](../families/ka2.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[PASS](../families/ka2.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation)** · [Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](../experiments/cap_pure_adversarial_rotation.md)

<a name="family-bispf"></a>

### BISPF · 0 of 1 passed

[`bispf-optimized-quintic-v1` · NVIDIA L4](../families/bispf.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/bispf.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation)** · [Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](../experiments/cap_pure_adversarial_rotation.md)

<a name="family-rhbi"></a>

### RHBI · 0 of 1 passed

[`rhbi-v12` · NVIDIA L4](../families/rhbi.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/rhbi.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation)** · [Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](../experiments/cap_pure_adversarial_rotation.md)

<a name="family-release07-gan-v3"></a>

### GAN v3 release 0.7 · 0 of 1 passed

[`recipe-prior-refactor-release07-gan-v3-v1` · NVIDIA L4](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0) · Measurements retained from an earlier revision

- **[FAIL](../families/release07-gan-v3.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation)** · [Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](../experiments/cap_pure_adversarial_rotation.md)

<a name="family-atlas"></a>

### Atlas · No measured result

[`atlas-particle-normal-v4` · NVIDIA L4](../families/atlas.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/atlas.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation)** · [Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](../experiments/cap_pure_adversarial_rotation.md)

<a name="family-e22"></a>

### E22 · No measured result

[`e22` · NVIDIA L4](../families/e22.md#cohort-cuda-09ccd56831f0)

- **[BLOCKED](../families/e22.md#cohort-cuda-09ccd56831f0-experiment-cap_pure_adversarial_rotation)** · [Pure Adversarial Symplectic Rotational Contraction (Zero-OT)](../experiments/cap_pure_adversarial_rotation.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Five-Word Joint BiGAN 4k Retention Hold (v2, 600s Cap)](../experiments/five_word_joint_hold_v2.md)
- [Aligned Law 2.2 Probe (v2): Codim-1 Pure-Adversarial Circle with Non-Canceling Normal Dissipation](../experiments/fl_law2_dissip_codim1_v2.md)
- [Law 2 intersect 4.5 Probe: Codimension-1 Thin Circle Normal Orbits](../experiments/fl_law2_pure_adversarial_codim1.md)
- [1D Gaussian Sustained Acquisition & Settling (5-Check Terminal KS)](../experiments/gaussian1d_smoke_v2.md)
- [100-Mode Grid 14k Endurance Continuation](../experiments/grid100_14k.md)
- [Extreme Nash Imbalance: >600x Overpowered Tilted Critic (D >> G)](../experiments/nash_overpowered_critic_ring16.md)
- [Extreme Nash Imbalance: >600x Overpowered Generator (G >> D)](../experiments/nash_overpowered_generator_ring16.md)
- [8-Mode Ring Standalone Long-Horizon Endurance (200+1200+300)](../experiments/ring_extension_v2.md)
- [Overlapping Bimodal Cloud (Unidentifiable Components)](../experiments/vector_overlap.md)
