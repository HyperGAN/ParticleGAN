# Recovery of two initially weak directions in a deep critic

The sixteen-layer skip-free critic on an eight-mode ring previously used generated sample quality as its gate. A related conditional deep-critic task measures valley classification. Both leave open whether training restores weak singular directions in a critic layer. This diagnostic measures the eighth hidden layer directly and pairs an initialized weakness with the untouched public initialization. [Source task](../../../configs/forge/tasks/fl_law42_swap_deep_critic_16l.json) · [Isolation audit](../isolation-claim-audit-2026-12-05.json) · [Prospective study](../../../configs/forge/studies/bispf-rotated-critic-v1.json)

## Result

**BISPF failed all five terminal checks.** After 800 updates, the two initially weak directions had signed gains **0.06246** and **0.12584**, close to their initial values of 0.06250 and 0.12500. Both needed to reach 0.50. The weak layer's smallest singular gain also remained below its 0.25 floor. The matched healthy layer kept its full spectrum between 0.99012 and 1.01200 at the final update. The largest perpendicular response was 0.00533 and the arm difference on the other 62 directions was 0.00309. [Study readout](../records/readout-7623eec1b2d8da5812e51211.json) · [Metrics and hashes](receipt.json) · [Training GIF](../../../docs/media/rotated_critic_mode_recovery/goal.gif)

| Update | Signed gain 1 | Signed gain 2 | Weak minimum singular gain | Healthy minimum singular gain | Complement difference |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 667 | 0.06243 | 0.12580 | 0.06243 | 0.99055 | 0.00297 |
| 700 | 0.06244 | 0.12581 | 0.06243 | 0.99043 | 0.00299 |
| 734 | 0.06244 | 0.12582 | 0.06244 | 0.99032 | 0.00301 |
| 767 | 0.06245 | 0.12583 | 0.06245 | 0.99022 | 0.00305 |
| 800 | 0.06246 | 0.12584 | 0.06245 | 0.99012 | 0.00309 |

Both arms recorded 800 public generator, discriminator and prior optimizer updates. The CPU adapter took 55.96 seconds. A fresh process regenerated every target batch, restored both complete trainers and reproduced both final matrices and every final metric exactly. Independent NumPy projection and singular-value calculations agreed across the five terminal checks to within 7.8 × 10⁻¹⁶. The study tested one candidate on one induced initial weakness. Measuring the adversarial gradient projected onto those directions would distinguish little training signal from a training update that fails to apply the signal.

## Frozen measurement

Two independent instances of the unchanged global BISPF recipe train on the same 800 batches from the equal-weight Gaussian ring (eight centers, radius 2.5, standard deviation 0.08), at seed zero. Both use the source task’s three-layer generator, width-64 sixteen-layer critic, 256 particles, latent dimension four, batch size 256 and MoG prior of width 0.08. Named streams bind both trainers’ initial states, training noise and draws. One target batch per update goes to both trainers through the public API.

Let W₀ denote the healthy initial weight matrix of hidden layer eight, whose 64 singular values share scale s. Before building the second trainer, attenuate the action of W₀ on two prespecified right directions. The first has 64 entries +1/8. The second alternates +1/8 and −1/8. Multiply their gains by 1/16 and 1/8 respectively. The orthogonal complement and every other parameter retain the matched initializer. Fix the two left directions as the normalized W₀ responses to these right directions. These choices establish a separate induced-weakness cohort at construction. The public recipe owns all subsequent updates.

Measure both live layer matrices at 24 updates. For each initially weak direction, project its current response onto the original left direction and measure the perpendicular remainder. Normalize all gains by s. Require all five gates on each of the last five observations.

| Gate | Bound |
| --- | ---: |
| Smaller signed projection of the two initially weak modes | ≥ 0.50 |
| Larger perpendicular response of those modes | ≤ 0.25 |
| Smallest singular value across both layers | ≥ 0.25 |
| Largest singular value across both layers | ≤ 2.00 |
| Operator norm of the difference between arms restricted to the 62-dimensional complement | ≤ 0.50 |

The geometry controls include restoration, persistent damage, recovery of a single mode, sign reversal, rotation of the output directions, global expansion, complement damage and damage confined to the healthy trainer. Reflecting an otherwise healthy complement mode isolates the between-arm drift gate. A shear of a weak mode into the complement isolates the perpendicular-response gate. The raw terminal matrices support regrading, and the GIF shows measured projections and full spectra throughout training. The readout applies to this layer and the specified initial perturbation. The experiment leaves generator recovery, spontaneous rank loss and conditioning of the end-to-end critic open. [Provider and scorer](../../../benchmarks/toy_audit/api_rotated_critic.py)


## Reproduction

From the [frozen source](https://github.com/HyperGAN/ParticleGAN/commit/55dd8c0080cd47d6d0d66a0d69dbd9814fbc4f36), use the project Python environment and a repo-local queue. Run the final command in another terminal to follow the 24 observed metric reports.

~~~sh
export PARTICLEGAN_FORGE_QUEUE="$PWD/runs/forge"
python -m experiments.forge plan bispf-optimized-v1 --study bispf-rotated-critic-v1
python -m experiments.forge run bispf-optimized-v1 --study bispf-rotated-critic-v1 --gpus cpu
python -m experiments.forge logs --follow
~~~
