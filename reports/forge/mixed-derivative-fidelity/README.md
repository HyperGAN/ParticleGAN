# The parameter gradient of the live R1/R2 critic penalty

## Result

**The corrected diagnostic grade is PASS on all three terminal checks.** At update 32 the relative error across all 18,497 critic parameter derivatives was **4.05 × 10⁻⁷**, against a limit of 0.005. An independent replay from the saved full vectors reproduced all four metrics across all six observations to within 8.9 × 10⁻¹⁶ in absolute difference. [Compact receipt](receipt.json) · [Six-frame actual-training GIF](../../../docs/media/mixed_derivative_r1r2/goal.gif)

| Measurement | Required | Update 22 | Update 27 | Update 32 |
| --- | ---: | ---: | ---: | ---: |
| Gradient cosine | ≥ 0.999 | 0.999999999999877 | 0.999999999999817 | 0.999999999999917 |
| Measured/reference gradient norm | 0.99 to 1.01 | 0.999999936 | 1.000000012 | 1.000000050 |
| Relative full-vector error | ≤ 0.005 | 4.95 × 10⁻⁷ | 6.01 × 10⁻⁷ | 4.05 × 10⁻⁷ |
| Relative error of the independent reference check | ≤ 0.0001 | 1.13 × 10⁻¹⁰ | 1.96 × 10⁻¹⁰ | 1.63 × 10⁻¹⁰ |

**The original study decision is INCOMPLETE.** The first grader expected two default penalty weights in its compact serialized recipe. The public encoder omits both neutral weights. The immutable worker receipt independently records both effective values as 1.0 in `field_ownership.recipe_fields` and on each measured comparison. The corrected grade restores the public recipe at read time, verifies those recorded values, and passes the same observations through the frozen evaluator. The original attempt, study decision and grade are retained. This is one training run and one corrected interpretation. [Original Forge study readout](../records/readout-8982433cf28cd4ec8f041716.json) · [Replay](regrade.py)

Increasing the measured gradients by 100 in the archived vectors preserved the angle and failed the norm ratio and relative error bounds. Sign reversal preserved the norm and failed angle and relative error. Detaching the measured derivative failed all three metrics. The public-call controls also applied all three defects to the scalar returned by the live critic penalty before training backpropagation. The analytic control checked unequal real/fake weights on a quadratic model. Generator, discriminator and learned MoG prior each completed 32 updates. All six derivative observations preserved every named and global RNG position. The single CPU worker used 11.81 seconds against a 180-second reservation. [Semantic controls](../../../tests/test_mixed_derivative.py)

R1/R2 uses a direct squared-gradient penalty, and its full derivative agrees with its declared formula on this smooth FP32 critic. There is one candidate and no between-trainer ranking. The next comparison should use a separately registered stochastic penalty with its own mathematical target, probing variability as well as magnitude and direction. The earlier smooth-ViT result measures a different object and remains under its original grade.

## Frozen protocol

The earlier smooth-ViT probe checks the angle between two gradients. A hundredfold error in gain preserves that angle. Here the measured object is the full parameter derivative of the scalar returned by the public R1/R2 penalty inside a critic update, before the optimizer consumes its graph. The critic, scheduler and training pairs are the ones used in that update. The selected candidate is `recipe-prior-refactor-r1r2-v1`. [Predecessor control](../../../tests/test_forge_law123_isolation_controls.py)

The new diagnostic runs 32 public updates at protocol seed 0 with the deterministic orthogonal initializer, 64 MoG particles, latent dimension 8, batch size 8, and the smooth ResNet/GroupNorm/ViT sprite critic. The run uses CPU FP32 with the math attention backend. It measures updates 6, 11, 16, 22, 27 and 32 and requires the last three to pass. The 180-second study budget covers training and instrumentation. [Protocol](../../../configs/forge/tasks/mixed_derivative_r1r2.json) · [Preregistered study](../../../configs/forge/studies/r1r2-mixed-derivative-fidelity-v1.json)

For the same weights and real and fake batches, a double-precision copy evaluates the squared input-gradient norm separately on real and fake data, including the recipe's weights, factor of one half, and scheduled coefficient. Reverse-over-reverse gives the reference parameter gradient. A central difference of first parameter derivatives in the input-gradient direction checks that reference independently to relative error at most 0.0001. Unused parameter derivatives count as zero. Every parameter enters each gate. The gates require cosine at least 0.999, norm ratio in [0.99, 1.01], and relative vector error at most 0.005.

Controls cover sign reversal, hundredfold amplification, a detached scalar, and an analytic gradient with unequal real/fake weights. A matched checkpoint/control run checks that the observer leaves the public update and random streams unchanged. The question concerns this squared-L2 R1/R2 formula on one deterministic smooth critic. Nonsmooth operators, stochastic finite-difference penalties, other numerical backends, learned quality and ordinary qualification require separate evidence.


## Reproduction

Source commit `b9aa2691c5e8629989278eba7511e77953322623` froze the task and study before the only training attempt. At that revision, from the repository root, the following commands plan and execute it. Run logs are available under `runs/forge/r1r2-mixed-derivative-fidelity-v1/<attempt>/run.log` and progress events under `runs/forge/events.jsonl`.

```sh
python -m experiments.forge plan recipe-prior-refactor-r1r2-v1 --study r1r2-mixed-derivative-fidelity-v1
python -m experiments.forge --queue-root runs/forge run recipe-prior-refactor-r1r2-v1 --study r1r2-mixed-derivative-fidelity-v1 --gpus cpu
```

The compact receipt and the following command replay the corrected gate without training. With the original attempt directory available, the second command also verifies the original artifact hashes and reconstructs the destructive controls directly from the archived vectors. Grader correction commit `6b6f2c2d36a264becff33133d7f86d290733ff4e` identifies the recipe reader used for the correction.

```sh
PYTHONPATH=. python reports/forge/mixed-derivative-fidelity/regrade.py
PYTHONPATH=. python reports/forge/mixed-derivative-fidelity/regrade.py --attempt runs/forge/r1r2-mixed-derivative-fidelity-v1/7d4990053f8248c4a490b3d046290f4e
```
