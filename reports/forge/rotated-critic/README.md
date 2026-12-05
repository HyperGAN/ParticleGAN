# Recovery of two initially weak directions in a deep critic

The sixteen-layer skip-free critic on an eight-mode ring previously used generated sample quality as its gate. A related conditional deep-critic task measures valley classification. Both leave open whether training restores weak singular directions in a critic layer. This diagnostic measures the eighth hidden layer directly and pairs an initialized weakness with the untouched public initialization. [Source task](../../../configs/forge/tasks/fl_law42_swap_deep_critic_16l.json) · [Isolation audit](../isolation-claim-audit-2026-12-05.json) · [Prospective study](../../../configs/forge/studies/bispf-rotated-critic-v1.json)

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
