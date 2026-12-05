# Common descent under conflicting losses

The generator optimizer in `bispf-optimized-v1` improved **both losses on all 16 eligible updates**. The prediction that it would miss at least one progress gate was falsified. Each arm trained the same two scalar weights from identical initialization. Swapping the loss scales exchanged which term had more influence on the loss sum. [Frozen protocol](protocol.md) · [Actual-training GIF](../../../docs/media/cap_pareto_conflict/goal.gif) · [Forge readout](../records/readout-a1db161d3dea70f079403fdd.json)

| Gradient cosine | Loss scales | Smallest fraction of attainable margin (gate ≥ 0.5) | Smallest finite decrease per unit gradient (gate ≥ 0.0001) | Graded updates |
| ---: | --- | ---: | ---: | --- |
| −0.98 | 1, 4 | 0.756 | 0.000600 | 8/8 PASS |
| −0.98 | 4, 1 | 0.810 | 0.000600 | 8/8 PASS |
| −1 | 1, 4 | Undefined | 0 | Ineligible for strict common descent |

Each loss is a scaled softplus of a different linear output on the **same** weight vector. For unit gradients with cosine −0.98, the best unit step has worst first-order improvement 0.10. The first gate measures alignment with the feasible direction using the actual parameter displacement. The second measures each actual finite loss decrease relative to its pre-update gradient norm. Optimizing just one loss fails the first gate. An arbitrarily small bisector step has nearly perfect alignment and fails the second. At exact opposition, these two monotone functions of opposite logits admit no simultaneous finite decrease. The optimizer took zero-length steps on all eight updates in that arm. [Scorer and controls](../../../benchmarks/toy_audit/pareto_conflict.py)

This result isolates a two-loss optimizer component with fixed input directions, eight updates per arm, and no sampled prior or critic. In the separate four-mode AE-GAN run, the shared decoder gradients reached the prespecified near-opposition band on zero of 1,200 updates. Whether ordinary training makes common progress under sustained near-opposition remains open. [Shared-decoder trajectory](../ae-objective-conflict/README.md) · [Task declaration](../../../configs/forge/tasks/cap_pareto_conflict.json) · [Study](../../../configs/forge/studies/bispf-pareto-conflict-v1.json)

The fully witnessed Forge replay took 15.10 CPU wall seconds against its 60-second cap. Its worker recorded the public-components path, protocol seed, live weights and parameter-only measurement. The first replay omitted the executed-weight field and its outer envelope inherited the candidate’s public-trainer label. Its measurements agree with the witnessed replay. The duplicate captures describe one deterministic trajectory per arm. [Original replay](../records/readout-d9505dd61e70e7be8c5ed457.json) · [Source identities](receipt.json)

The original 8/8 Forge grade also reproduced when the independent evaluator reconstructed the optimizer class from the applied public recipe, checked every reported arm summary, and verified all three checkpoint files, their deserialized state digests, and the training GIF against the saved attempt. The current task reserves one CPU thread and zero GPUs. The original attempt ran on one CPU thread. [Original receipt](receipt.json)

## Reproduction

The standalone run applies the candidate's public generator optimizer at its factory rate. The Forge path resolves the same component under the explicit unsampled-prior task contract and independently reconstructs the direction and each finite loss change from the two live coordinates before and after every update. Both paths produced the same measured losses, margins and GIF. [Compact receipt](receipt.json)

```sh
mkdir -p runs
python -m benchmarks.toy_audit.pareto_conflict --output runs/pareto-conflict > runs/pareto-conflict.log
python -m experiments.forge --queue-root runs/pareto-forge run bispf-optimized-v1 --study bispf-pareto-conflict-v1 --gpus cpu
tail -f runs/pareto-forge/events.jsonl
```
