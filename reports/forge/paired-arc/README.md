# Ordered interpolation on a curved arc

The existing sparse arc task trains 16 zero-width particles on a noisy 270° arc. Its marginal scorer can accept reflected chord interiors with all endpoints intact. This diagnostic keeps the public GAN trainer, target, prior, architecture and 900-update budget. It asks whether the actual generator follows the oriented circular arc between each pair of its learned endpoints at equally spaced latent interpolation times. The predeclared candidate is the existing global BISPF recipe `bispf-optimized-v1`. [Source task](../../../configs/forge/tasks/interp_sparse_arc.json) · [Audit of the earlier scorer](../isolation-claim-audit-2026-12-05.json) · [Study](../../../configs/forge/studies/bispf-paired-arc-v1.json)

## Result

**Numerical FAIL on all five terminal checks.** After 900 updates, the largest path-position error was **1.460 radii** and the largest error on one adjacent displacement was **0.563 radii**. Each bound was 0.16. At update 863 every endpoint coverage gate passed, while 42 of the 46 well-separated pairs with on-arc endpoints exceeded the position limit. The learned endpoints alone therefore cannot account for the paired-path failure. [Forge study readout](../records/readout-a837c7fe96f531daef047541.json) · [Metrics and worst final path](receipt.json) · [Training GIF](../../../docs/media/interp_paired_arc/goal.gif)

| Update | On-arc endpoints | Bins / 16 | Wide on-arc pairs | Pairs over position limit among them | Max position error / radius | Max step error / radius |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 750 | 9/16 | 8 | 20 | 18 | 1.567 | 0.605 |
| 788 | 10/16 | 9 | 17 | 17 | 1.514 | 0.611 |
| 825 | 10/16 | 10 | 22 | 20 | 1.556 | 0.598 |
| 863 | 14/16 | 14 | 46 | 42 | 1.523 | 0.589 |
| 900 | 13/16 | 9 | 27 | 21 | 1.460 | 0.563 |

All 21 failing, well-separated pairs at update 900 had a generated midpoint inside the circle, undershooting the target radius by 14% to 92%. Fourteen of those pairs’ interiors were closer in RMS distance to the straight chord between their observed endpoints than to the desired constant-speed arc. These post-run comparisons characterize the location and shape of the error. A subsequent probe could hold arc length fixed while varying curvature to isolate chord cutting.

The CPU study took 22.25 seconds of its 300-second reservation. A fresh fixture loaded the final checkpoint and exactly reproduced all 120 ordered paths and their six scalar metrics. Results concern this one recipe on the sparse 270° arc and the declared time grid.

## Frozen measurement

At each of 24 observations, enumerate the 16 clean live particle outputs. For every one of the 120 unordered row pairs, pass the two latent locations and seven evenly spaced interior points through the public live generation path. Unwrap the endpoint angles on the connected target arc. The reference at time *t* is the radius-2 point at the angle interpolated between that pair’s projected endpoints. A reversal of the entire chart is a valid orientation. Swapping only interior observations changes the measured path.

| Gate | Bound |
| --- | ---: |
| Finite fraction of endpoint and path outputs | 1 |
| Endpoints within 0.09 units of the arc | ≥ 85% |
| Covered angular bins among 16 equal bins, counted using those endpoints | ≥ 10 |
| Endpoint pairs on the arc with angular span ≥ 90° | ≥ 24 |
| Largest interior distance to its own reference, divided by radius | ≤ 0.16 |
| Largest error of any adjacent output displacement against its reference displacement, divided by radius | ≤ 0.16 |

Each curve contributes seven interior comparisons and eight vector-displacement comparisons. Undefined comparisons from a nonfinite point or endpoint incur a two-radius error. Both position and step gates use maxima over the entire panel. These are tolerances for a finite grid of sampled positions on one target with an explicit constant-angular-speed reference. Analytic smoothness between grid points and other time parameterizations remain open. The last five observations must all pass. [Task declaration](../../../configs/forge/tasks/interp_paired_arc.json) · [Scorer and controls](../../../benchmarks/toy_audit/api_paired_arc.py)

## Reproduction

At the [frozen source commit](https://github.com/HyperGAN/ParticleGAN/commit/c7b80e5997cd9e426c031a05b219b9db1df2d859), from the repository root in the project Python environment, use a repo-local diagnostic queue and CPU worker. The log command follows its progress in a second terminal.

~~~sh
export PARTICLEGAN_FORGE_QUEUE="$PWD/runs/forge"
python -m experiments.forge plan bispf-optimized-v1 --study bispf-paired-arc-v1
python -m experiments.forge run bispf-optimized-v1 --study bispf-paired-arc-v1 --gpus cpu
python -m experiments.forge logs --follow
~~~
