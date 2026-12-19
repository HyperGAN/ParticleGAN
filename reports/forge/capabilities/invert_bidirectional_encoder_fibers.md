<!-- Generated Forge capability guide -->

# Can the encoder tell which hidden code likely produced a sample?

[All questions](README.md) · [Bidirectional Encoder Fiber Inversion & Posterior Preservation](../LAWS_HUB.md#cap-invert_bidirectional_encoder_fibers) · [Law 3.3b](../LAWS_HUB.md#law3_bigan_inv) · [What observations reveal](../../../docs/theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)

**Prediction.** An encoder can reconstruct a sample well while giving the wrong odds to two codes that could both have produced it.

**What the controls tell us.** The diagnostic chooses one of two codes with equal probability, decodes it and adds noise. It compares the encoder’s odds with the odds implied by that noisy observation. For two variations of the same particle this encoder always gives equal odds, even when the decoder favors one.

**Open question.** Do the odds go wrong when choosing between particles, or even for two variations of the same particle?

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

- [Categorical encoder posterior odds on two latent causes](../experiments/cap_encoder_posterior_odds.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Clean Oracle-Free v2 AE + 4-Step DDGAN Bimodal Chain](../experiments/ae_ddgan_bimodal_chain_v2.md)
- [Clean Oracle-Free v2 AE + 4-Step DDGAN Gaussian Chain](../experiments/ae_ddgan_gaussian_chain_v2.md)
- [ByteGAN BiGAN: 256-Byte Bidirectional 1-to-1 Dictionary](../experiments/bytegan_bigan_dictionary.md)
- [Five-Word Joint BiGAN 4k Retention Hold (v2, 600s Cap)](../experiments/five_word_joint_hold_v2.md)
- [Five-Word Discrete Vocabulary Joint BiGAN Smoke (1800s Wall Cap)](../experiments/five_word_joint_smoke_1800s.md)
- [Aligned Law 3.3b Probe: Continuous 4-Mode Joint BiGAN Round-Trip Inversion](../experiments/fl_law3_bigan_continuous_inv.md)
- [Aligned Law 3.3 Probe: Drifting Outer-5% Conditional Fibers & Continuous Joint BiGAN Inversion](../experiments/fl_law3_fiber_cond_and_bigan.md)
- [Particle AE-GAN Multimodal Reconstruction & Generation](../experiments/model_ae_gan_multimodal.md)
- [Particle Autoencoder 4-Corner Reconstruction](../experiments/model_ae_reconstruction.md)
- [Particle VAE (Categorical Posterior) Fidelity & KL Identity](../experiments/model_vae_categorical.md)
- [Particle VAE (Hard-Assigned Posterior) Fidelity & KL Identity](../experiments/model_vae_hard.md)
- [16-Mode Ring Continuous Joint BiGAN](../experiments/ring16_bigan_continuous.md)
