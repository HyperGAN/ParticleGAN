<!-- Generated Forge capability guide -->

# Can one update improve two nearly opposing objectives?

[All questions](README.md) · [Multi-Objective Pareto Conflict Resolution](../LAWS_HUB.md#cap-resolve_multi_objective_pareto_conflict) · [Law 4.3](../LAWS_HUB.md#law4_game) · [Game dynamics](../../../docs/theory-laws.md#36-symplectic-game-symplectic-multi-player-and-multi-objective-game-dynamics)

**Prediction.** When two losses favor nearly opposite moves, following the larger one can worsen the other. A tiny compromise step can improve both by too little to matter.

**What the controls tell us.** The optimizer diagnostic swaps which loss gets four times the weight. It checks the direction of each of eight updates and the drop in both losses. Exact opposition serves as a control where strict improvement on both is impossible.

**Open question.** Does either loss stop improving when its weight becomes the smaller one?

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

- [Pareto progress under opposing protected losses](../experiments/cap_pareto_conflict.md)

## Contextual tests

These tasks exercise the capability. A recipe can pass through other behavior, so they cannot independently demonstrate it.

- [Clean Oracle-Free v2 AE + 4-Step DDGAN Bimodal Chain](../experiments/ae_ddgan_bimodal_chain_v2.md)
- [Clean Oracle-Free v2 AE + 4-Step DDGAN Gaussian Chain](../experiments/ae_ddgan_gaussian_chain_v2.md)
- [Particle AE-GAN Multimodal Reconstruction & Generation](../experiments/model_ae_gan_multimodal.md)
- [Particle VAE (Categorical Posterior) Fidelity & KL Identity](../experiments/model_vae_categorical.md)
- [Particle VAE (Hard-Assigned Posterior) Fidelity & KL Identity](../experiments/model_vae_hard.md)
