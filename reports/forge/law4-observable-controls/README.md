# What the Law 4 probes can measure

Four diagnostics checked whether a scorer detects damage to the specific property named by its capability. The direct measurements uncovered a transient that a one-step approximation missed, an internal critic direction that valley discrimination could lose, and a learning-rate sensitivity that changed with player capacity. The Linear and 1×1 convolution experiment also produced a reproducible positive result for corresponding layer updates under Axiom.

| Question | Measured result | What the control establishes |
| --- | --- | --- |
| Do equivalent operators make corresponding updates? | Over eight updates, the largest relative RMS difference across paired Linear and 1×1 Conv2d layers was 0.0000678 under Axiom, below the 0.05 gate. | Permuting query correspondence preserved the sample marginals but raised the error to 1.342. This supports update parity for these width-32 residual RMSNorm networks. [Operator parity readout](operator_parity.md) |
| Does a locally accurate parameter-step approximation bound subsequent perturbation growth? | On the narrow-generator BCap fixture, measured steps agreed with their linear predictions within 0.6%, yet an impulse after update two grew 3.15× three updates later, exceeding the 2× bound. | A stable diagonal system and a stable shear with the same eigenvalues gave distinct peak gains. The measured recipe result covers two output-bias directions over four updates. [Functional trust readout](functional_trust.md) |
| Can a trained deep critic lose an internal direction while retaining valley discrimination? | Removing singular mode 48 from layer eight reduced gain along its original direction to 3.11 × 10⁻⁸ of baseline. Valley ROC-AUC stayed at 1.000. | Removing the leading mode preserved gain along direction 48. The archived Unified-v17 checkpoint distinguishes these interventions at the terminal layer weights. Recovery during training remains open. [Deep critic replay](deep_spectral.md) |
| Do changes to critic learning rate have comparable functional effects on both hostile ring hosts? | At a critic multiplier of 0.1, T4-Nash’s first-update critic-to-generator response relative to its within-host reference was 0.623 with the larger critic and 0.080 with the larger generator. One of four interventions met the local bounds. | Rewinding only the critic gave zero critic response while all 4,096 clean samples stayed identical on each host. The comparison identifies local sensitivity. Sustained game balance remains open. [Two-player response readout](two_player_readout.md) |

## Registered operator measurement

The new Forge task `operator_parity_residual_rmsnorm_v1` belongs to the research-diagnostic view `operator_realization_diagnostic`. Its first `axiom-v1` run on Forge’s named initialization passed. The largest relative error was **0.001371** across 144 player, layer and update combinations. Shuffling the queries raised it to **1.360**. The peaks of the generator and critic reference steps were 0.164 and 1.209 RMS. Each player and each trainable prior took eight updates in each arm. A fresh process restored the midpoint, reproduced the remaining 72 measurements, and matched the final paired trainer state and all consumed context RNG states. [Registered task](../../../configs/forge/tasks/operator_parity_residual_rmsnorm_v1.json) · [Receipt](registered_operator_parity_result.json) · [Actual training GIF](../../../docs/media/law4-observable-controls/registered_operator_parity.gif)

The measurement used the normal Forge adapter and independent grader directly on CPU with protocol seed 0. The earlier standalone Axiom preset used its fixture’s initialization streams. Each result has its own source and state identities. The 500-update distribution-quality study retains its original measurement. The new binding covers corresponding Linear and 1×1 Conv2d updates on residual RMSNorm networks. Strided ConvTranspose2d, BatchNorm running statistics and isolated affine parameters remain open. [Standalone operator protocol](operator_parity_protocol.json)

An independent regrade compared the original raw receipt with the externally published candidate hash for both arms and recovered the same PASS with zero new training updates. [Regrade receipt](registered_operator_parity_regrade.json)

The `axiom-operator-parity-reproduction-v1` study binds `axiom-v1` to the paired eight-update task on CPU. Its sole job reserves 120 seconds. The older 500-update task supplies the comparison contract. The earlier receipt supplies source-bound motivation. A queued run gets its own evidence identity. [Study declaration](../../../configs/forge/studies/axiom-operator-parity-reproduction-v1.json)

```sh
python -m experiments.forge plan axiom-v1 --study axiom-operator-parity-reproduction-v1
python -m experiments.forge run axiom-v1 --study axiom-operator-parity-reproduction-v1 --gpus cpu
```

Reproduce the registered run, checkpoint replay and grading controls with `python -m pytest -q --basetemp=/tmp/forge-operator-parity-check tests/test_operator_parity_forge.py`. The temporary directory contains the paired midpoint and terminal checkpoints, actual training GIF and raw grading receipt. A tampering control reports the exact bound for a measured error one floating-point unit above it. The independent grader rejects the inconsistent receipt and grades the truthful value as a numerical FAIL. [Executable checks](../../../tests/test_operator_parity_forge.py)

## Next experiment

Track a weak critic direction chosen at initialization through training. Freeze the layer, input basis and held-out functional query before the first update. Measure gain along that same direction at each checkpoint, and rerun the terminal direction-removal control on the held-out query. That comparison can distinguish learned recovery from a direction that stayed healthy throughout, or one the trained function can discard. The current terminal replay supplies the damage control and a starting architecture. [Deep critic protocol](deep_spectral_protocol.json)
