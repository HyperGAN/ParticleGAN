<!-- Generated Forge capability guide -->

# Do both players still influence the game when one is much larger?

[All questions](README.md) · [Closed-Loop Two-Player Timescale & Capacity Balance](../LAWS_HUB.md#cap-maintain_two_player_timescale_balance) · [Law 4.3](../LAWS_HUB.md#law4_game) · [Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)

**Prediction.** When the networks differ greatly in size, one player may dominate the score gap. Averaging over a long run can hide stretches where the other barely contributes.

**What the controls tell us.** The diagnostic swaps which player is larger and tracks the first 32 updates. In each four-update window it measures how much the critic widens the score gap and the generator closes it. A replay removes the critic’s contribution to the generator gradient.

**Open question.** When the generator moves toward the data, how much of that motion actually depends on the critic?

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

- [Coupled player balance in early hostile-ring acquisition](../experiments/two_player_balance_windows.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [DCGAN quality and speed with batch normalization and batches of 256](../experiments/bn_dcgan_rgb32_b256_diagnostic.md)
- [Original critic test](../experiments/cap_finite_sample_critic_memorization.md)
- [Small-batch critic test](../experiments/cap_small_batch_critic_generalization.md)
- [Five-Word Joint BiGAN 4k Retention Hold (v2, 600s Cap)](../experiments/five_word_joint_hold_v2.md)
- [Law 4.2/4.5 Probe v2: 8-Block ResBN & Isomorphic 4D Conv2d 1x1 Twin (Absolute Parity)](../experiments/fl_law42_deep_resbn_and_conv1x1_v2.md)
- [Aligned Law 4.1b Probe: Compact 16x16x3 Radford BN-DCGAN Operator Stability](../experiments/fl_law4_bn_conv_stability.md)
- [Aligned Law 4.2 Probe (v3): Precision-Isomorphic 8-Block ResBN Linear vs Conv2d 1x1 Twins (width=32)](../experiments/fl_law4_cond_resbn_conv1x1_v3.md)
- [Aligned Law 4.1a Probe: Narrow-vs-Wide 16x Kreiss Rare-1% Saturated Tanh Rail](../experiments/fl_law4_narrow_trust_kreiss.md)
- [Aligned Law 4.1/4.3 Probe: Narrow-vs-Wide 16x Kreiss Rare-Rail Twin & 16x16 Radford BN-DCGAN](../experiments/fl_law4_realize_width_trust_kreiss.md)
- [100-Mode Grid 14k Endurance Continuation](../experiments/grid100_14k.md)
- [Public-API 3-Pair MisGAN on 4-Mode 8D Block-Masked Data](../experiments/model_misgan_four_mode.md)
- [Public-API 3-Pair MisGAN v2 on 4-Mode 8D Block-Masked Data (Recipe-Owned prior_lr_mult)](../experiments/model_misgan_four_mode_v2.md)
- [Extreme Nash Imbalance: >600x Overpowered Tilted Critic (D >> G)](../experiments/nash_overpowered_critic_ring16.md)
- [Extreme Nash Imbalance: >600x Overpowered Generator (G >> D)](../experiments/nash_overpowered_generator_ring16.md)
- [Extreme Nash Imbalance on Unequal-Width 4-Mode Mixture](../experiments/nash_unequal_width_hostile_imbalance.md)
- [8-Mode Ring Standalone Long-Horizon Endurance (200+1200+300)](../experiments/ring_extension_v2.md)
