<!-- Generated Forge capability guide -->

# Can a deep critic recover directions it barely responds to?

[All questions](README.md) · [Deep-Network Rotated Spectral Conditioning](../LAWS_HUB.md#cap-recover_deep_spectral_conditioning) · [Law 4.2](../LAWS_HUB.md#law4_cond) · [Update geometry](../../../docs/theory-laws.md#34-pullback-geometry-pullback-geometry-and-operator-conditioning) · [Changes of coordinates](../../../docs/theory-laws.md#principle-a-gauge-invariance--coordinate-representation--gauge-invariance)

**Prediction.** A layer can grow stronger overall while still ignoring two specific input directions. It can also amplify those directions with the wrong sign.

**What the controls tell us.** The diagnostic weakens two rotated directions in the eighth hidden layer. It tracks their signed responses and compares changes in the rest of the layer with a matched healthy critic.

**Open question.** Has the layer recovered both original responses, or has it simply increased its gain in every direction?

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

- [Recovery of two rotated weak modes in a 16-layer critic](../experiments/rotated_critic_mode_recovery.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Law 4.2/4.5 Probe v2: 8-Block ResBN & Isomorphic 4D Conv2d 1x1 Twin (Absolute Parity)](../experiments/fl_law42_deep_resbn_and_conv1x1_v2.md)
- [Law 4.2 Probe: Swapped Depth Asymmetry (Shallow G vs Deep 16L Critic)](../experiments/fl_law42_swap_deep_critic_16l.md)
- [Aligned Law 4.2 Probe (v3): Precision-Isomorphic 8-Block ResBN Linear vs Conv2d 1x1 Twins (width=32)](../experiments/fl_law4_cond_resbn_conv1x1_v3.md)
- [Aligned Law 4.2 Probe (v2): 16-Layer Skip-Free Deep Critic with Trajectory Peak Valley ROC-AUC](../experiments/fl_law4_cond_swap_deep_critic_v2.md)
- [Aligned Law 4.2 Probe (v3): 16-Layer Skip-Free Deep Critic with Paired Standalone Valley Arm](../experiments/fl_law4_cond_swap_deep_critic_v3.md)
- [100-Mode Grid with Deep 16-Layer Skip-Free MLP (10,000-Step Steady-State Budget)](../experiments/grid100_mlp16_10k.md)
- [100-Mode Grid with Clean Un-Neutered 16-Block ResNet + Scaled Tanh (v2)](../experiments/grid100_res16_scaled_tanh_v2.md)
- [100-Mode Grid with 16-Block ResNet + Tanh](../experiments/grid100_res16_tanh.md)
