# Critic slope and logit gauge under a change of coordinate units

**BISPF failed the paired-scale diagnostic.** Two independently trained pointwise MLP critics saw the same four-corner Gaussian-mixture batches in units 1 and 8. Both used the existing `bispf-optimized-v1` candidate, the same initial parameter values and one 96-update budget per arm. At corresponding grid points, the 90th percentile discrepancy in dimensionless slope was **4.44 log₂ units** after training. The bound was 1, or a factor of two. The independently graded study classified its prespecified prediction as observed. [Forge readout](../records/readout-965e916bf485a22dd889cbb8.json) · [Actual-training GIF](../../../docs/media/cap_paired_scale_critic/goal.gif)

For a unit-grid point `u`, the scorer differentiates each live critic at the physical point `s u` and compares the dimensionless slope `s · ‖∇D(s u)‖₂` across arms. All 289 corresponding points contribute. The gauge uses the signed mean logit on the same grid. All five bounds must pass at updates 72, 84 and 96. The first measurement below is a diagnostic taken before training. [Task and thresholds](../../../configs/forge/tasks/cap_paired_scale_critic.json) · [Study contract](../../../configs/forge/studies/bispf-paired-scale-critic-v1.json)

| Metric | Gate | Initial | 72 | 84 | 96 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Smaller arm median scaled slope | ≥ 0.05 | 0.089 | 0.776 | 0.301 | 0.224 |
| Larger arm p99 scaled slope | ≤ 4 | 1.644 | 4.635 | 4.479 | 4.246 |
| p90 absolute paired log₂ slope error | ≤ 1 | 3.679 | 4.101 | 4.689 | 4.437 |
| Larger absolute arm mean logit | ≤ 0.50 | 0.702 | 0.635 | 0.619 | 0.631 |
| Absolute gap between mean logits | ≤ 0.25 | 0.622 | 1.012 | 0.939 | 0.749 |

The slope mismatch was present at initialization and persisted through update 96. In the high-scale arm its final median scaled slope was 2.279, compared with 0.224 at unit scale. The study measures whether this training system restores agreement within its budget. Its single recipe and architecture leave causal attribution to a specific recipe component open.

An analytic critic transformed by the inverse coordinate factor passed. Multiplying only its high-scale output gain by four failed the paired slope bound. Adding a constant failed both gauge bounds and preserved the slopes. In the trained arm, zeroing the measured high-scale output gain drove its median slope to zero. Its sampled tensor had the identical digest and identical mean nearest-center distance (1.04644) before and after this damage. [Controls and compact receipt](receipt.json)

Both arms executed 96 optimizer updates for each of the generator, discriminator and learned MoG prior. The 256 clean samples per arm at each observation came from the live public sampler. Initial parameter digests and final named RNG positions matched. The single CPU attempt took 9.95 seconds against its 120-second reservation. This research-diagnostic result covers coordinate rescaling for this pointwise 2D MLP. Other architectures, normalization layers, attention critics and tensor reshapes remain unmeasured. There is one measured candidate and no between-recipe ranking.

## Reproduction

The receipt identifies frozen commit `15d37f9e8f6b372d4c7da6b8083f7f3809cb544b`, the resolved recipe and runtime, both checkpoint digests, the original attempt directory, and the GIF digest. From that revision in the project Python environment:

```sh
python -m experiments.forge plan bispf-optimized-v1 --study bispf-paired-scale-critic-v1
python -m experiments.forge --queue-root runs/forge run bispf-optimized-v1 --study bispf-paired-scale-critic-v1 --gpus cpu
```

During execution, `tail -f runs/forge/events.jsonl` follows each worker observation. The run stores both complete checkpoints and the original GIF in its attempt directory. Use this existing probe to measure a prespecified independently motivated recipe change before using larger-scale convergence as evidence for critic-force equivariance.
