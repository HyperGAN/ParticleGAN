<!-- Generated Forge capability guide -->

# Capabilities by question

What does a learner have to do to avoid a particular failure? Choose a question to see the prediction, the controls and the individual results behind each family’s count.

**Start with the critic.** [Can the critic generalize beyond its training examples?](resist_finite_sample_critic_memorization.md) [Compare the three results](resist_finite_sample_critic_memorization.md#family-unified) for the same recipe.

A direct test isolates an ability by checking for shortcuts. A contextual test uses it but leaves other explanations open. The counts below tell you how many direct tests are in the active suite. Each question links to the results.

[Working theory](../../../docs/theory-laws.md) · [Laws and coverage](../LAWS_HUB.md) · [Capability matrix](../technique-inventory.md#capability-matrix)

## Generating samples

- [Can the generator cover every cluster in the right proportions?](represent_disconnected_multimodal_support.md) · 6 direct tests
- [Can the generator learn the shape and tilt of each cluster?](recover_anisotropic_local_covariance.md) · 1 direct test
- [Does each cluster keep its spread in all 32 dimensions?](preserve_highd_full_rank_covariance.md) · 1 direct test
- [Does the path between two samples follow the curve?](interpolate_smooth_curved_manifold.md) · No active direct test
- [Can every byte get its own distinct code?](recover_exact_discrete_codebook.md) · 2 direct tests
- [Can the model recover rare symbols from noisy examples?](resolve_noisy_discrete_atomic_support.md) · 1 direct test
- [Which symbols survive when the same codebook gets noisier?](preserve_codebook_recovery_across_noise_scales.md) · No active direct test
- [Can the generator learn the whole pattern from incomplete data?](recover_partially_observed_distribution.md) · 1 direct test
- [Can the model recover both the width and frequency of each cluster?](resolve_multiscale_and_intrinsic_subspace_metric.md) · 1 direct test
- [Can particles reach clusters across a wide empty gap?](transport_across_beyond_horizon_valleys.md) · 1 direct test
- [Does each condition get the right range of outputs?](deconfound_conditional_fiber_and_tails.md) · 4 direct tests
- [Does each unique or small-stratum discrete prompt keep genuine multimodal diversity and dispersion?](preserve_high_cardinality_discrete_conditional_diversity.md) · 2 direct tests
- [Can the encoder tell which hidden code likely produced a sample?](invert_bidirectional_encoder_fibers.md) · No active direct test
- [Does each generated solution minimize its own cost?](recover_cost_conditioned_optima.md) · 1 direct test

## Critic feedback and interactions

- [Can the critic give useful feedback without extreme scores?](bound_critic_slope_and_logit_gauge.md) · 2 direct tests
- [Does changing units alter the critic’s feedback?](maintain_scale_equivariant_critic_slope.md) · 1 direct test
- [Can the critic stay active and escape a background-mean trap on sparse sequences?](prevent_sparse_highd_critic_collapse.md) · 1 direct test
- [Can the critic stop pushing samples off the target curve?](sustain_manifold_normal_dissipation.md) · 1 direct test
- [Does the critic’s slope penalty give a gradient of the right size and direction?](preserve_mixed_derivative_faithfulness.md) · No active direct test
- [Can the critic generalize beyond its training examples?](resist_finite_sample_critic_memorization.md) · 3 direct tests
- [Do the generator and critic settle or keep circling?](contract_pure_adversarial_rotation.md) · 1 direct test
- [Do both players still influence the game when one is much larger?](maintain_two_player_timescale_balance.md) · No active direct test
- [Can one update improve two nearly opposing objectives?](resolve_multi_objective_pareto_conflict.md) · No active direct test

## How models learn

- [Can a small update cause a large jump in the output?](control_functional_trust_and_kreiss_transients.md) · 1 direct test
- [Do equivalent layers learn the same way?](preserve_operator_and_norm_realization_parity.md) · 1 direct test
- [Can a deep critic recover directions it barely responds to?](recover_deep_spectral_conditioning.md) · No active direct test
- [Can one recipe learn the same pattern at vastly different scales?](preserve_multi_decade_scale_homogeneity.md) · 1 direct test
- [Can training adapt when the signal suddenly changes?](filter_nonstationary_shocks_and_cold_wakeups.md) · 2 direct tests
- [Does the training path depend on the clock or a restart?](preserve_clockfree_restart_invariance.md) · 1 direct test
- [Can a model learn with four-bit or eight-bit numbers?](tolerate_low_precision_quantization_noise.md) · 2 direct tests
- [Does late-stage chatter cool down on discrete-conditioned sequences just as on unconditional runs?](sustain_conditioned_equilibrium_settling.md) · 1 direct test

## Time, memory and energy

- [How much time, dispatch work, and memory does a useful update cost?](minimize_per_step_compute_and_memory_overhead.md) · 2 direct tests
- [How much energy does it take to reach and sustain quality?](minimize_finite_horizon_energy_to_quality.md) · No active direct test
