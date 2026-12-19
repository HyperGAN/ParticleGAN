<!-- Generated Forge capability guide -->

# Which symbols survive when the same codebook gets noisier?

[All questions](README.md) · [Codebook Recovery Across Noise Scales](../LAWS_HUB.md#cap-preserve_codebook_recovery_across_noise_scales) · [Law 1.2](../LAWS_HUB.md#law1_chart) · [Representing the target](../../../docs/theory-laws.md#31-representational-chart-representational-and-chart-economy)

**Prediction.** A model can recover the same number of symbols at two noise levels while losing different symbols at each level.

**What the controls tell us.** The paired diagnostic keeps the same 64 symbols and target frequencies. One run uses exact observations. The other adds noise with a standard deviation of 2% of the symbol spacing. Clean samples reveal which symbols both runs recover and how their frequencies change.

**Open question.** If the same symbols survive, does noise still shift probability toward the common ones?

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

- [Matched hexagonal codebook recovery at zero and positive jitter](../experiments/matched_hex_codebook_noise.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- [ByteGAN: 256-Mode 8D Binary Hypercube Codebook](../experiments/bytegan_hypercube8.md)
- [Aligned Law 1.2 Probe: Smooth Curved Arc, 3D Saddle Barycentric & Noisy Hexagonal Codebook](../experiments/fl_law1_chart_smooth_and_atomic.md)
- [Law 1 Probe v2: 64-Atom Noisy Zipf Hexagonal Codebook (P=160, matched prior sigma)](../experiments/fl_law1_noisy_atomic_codebook_v2.md)
