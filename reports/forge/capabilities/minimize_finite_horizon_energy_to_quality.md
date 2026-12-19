<!-- Generated Forge capability guide -->

# How much energy does it take to reach and sustain quality?

[All questions](README.md) · [Finite-Horizon Energy-to-Quality (J-to-Q) & Suite Yield](../LAWS_HUB.md#cap-minimize_finite_horizon_energy_to_quality) · [Law 5.2](../LAWS_HUB.md#law5_action) · [Energy objective](../../../docs/theory-laws.md#41-formal-variational-objective-energy-action) · [Measuring energy](../../../docs/theory-laws.md#43-cohort-isolated-j-to-q-amortized-yield-and-per-step-resource-accounting)

**Prediction.** A cheap update can cost more overall if training takes longer to settle. A single early pass can make energy use look deceptively low.

**What the controls tell us.** The 25-cluster diagnostic counts GPU energy through the fifth passing check of the final uninterrupted streak on an RTX A6000. It measures idle power separately and includes idle energy in the 6,000-joule limit.

**Open question.** On the same GPU and task, can extra steps to sustain quality erase a saving in joules per update?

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

- [Physical GPU energy through confirmed 25-mode quality](../experiments/grid25_energy_to_quality.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Five-Word Discrete Vocabulary Joint BiGAN Smoke (1800s Wall Cap)](../experiments/five_word_joint_smoke_1800s.md)
- [Law 5 tests of convergence, optimizer memory and energy to reach quality](../experiments/fl_law5_energy_action_frontier.md)
- [100-Mode 10x10 Gaussian Grid](../experiments/grid100.md)
- [Updates to sustained 25-mode grid quality on RTX A6000](../experiments/grid25_convergence_efficiency.md)
