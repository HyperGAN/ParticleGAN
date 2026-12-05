# Ordered interpolation on a curved arc

The existing sparse arc task trains 16 zero-width particles on a noisy 270° arc. Its marginal scorer can accept reflected chord interiors with all endpoints intact. This diagnostic keeps the public GAN trainer, target, prior, architecture and 900-update budget. It asks whether the actual generator follows the oriented circular arc between each pair of its learned endpoints at equally spaced latent interpolation times. The predeclared candidate is the existing global BISPF recipe `bispf-optimized-v1`. [Source task](../../../configs/forge/tasks/interp_sparse_arc.json) · [Audit of the earlier scorer](../isolation-claim-audit-2026-12-05.json) · [Study](../../../configs/forge/studies/bispf-paired-arc-v1.json)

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

From the repository root in the project Python environment, use a repo-local diagnostic queue and CPU worker. The log command follows its progress in a second terminal.

~~~sh
export PARTICLEGAN_FORGE_QUEUE="$PWD/runs/forge"
python -m experiments.forge plan bispf-optimized-v1 --study bispf-paired-arc-v1
python -m experiments.forge run bispf-optimized-v1 --study bispf-paired-arc-v1 --gpus cpu
python -m experiments.forge logs --follow
~~~
