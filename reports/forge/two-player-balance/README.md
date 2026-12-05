# Coupled player progress under reversed capacity

**T4-Nash v2 failed the signed two-player balance test in all eight windows.** The final generator updates remained sensitive to the critic on both hosts. Suppressing the critic-logit derivative changed the generator's update by 48.54% of its ordinary movement on the large-critic host and 22.24% on the large-generator host. The preregistered prediction that one of these final ratios would fall below 5% was falsified. In that same window the critic's held-out signed work was negative on both hosts. [Forge readout](../records/readout-9a740c32f75e8dd502d5f7c2.json) · [Compact measurements and hashes](receipt.json) · [Actual training GIF](../../../docs/media/two_player_balance_windows/goal.gif)

| Host | Windows passing per-player work floor | Windows passing signed-work share | Windows passing critic influence | Final critic work | Final generator work | Final smaller share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Larger critic | 4/8 | 2/8 | 1/8 | −0.17069 | +0.15425 | −0.5211 |
| Larger generator | 1/8 | 0/8 | 6/8 | −0.18692 | −1.44567 | −0.8586 |

Each window contains four actual public alternating updates. The work columns sum signed changes in the held-out real-minus-fake logit margin across those updates. We measure the critic's change with the old generator outputs and then the generator's response with the updated critic. The two effects have the same units. Each player must average at least 0.0001 logits/update and contribute at least 10% of total absolute work in the window on each host. The task separately requires a relative generator response of at least 5% to the measured critic pathway. All 16 counterfactual denominators were resolved. [Frozen numerical contract](protocol.md)

On the larger-critic host, muting the critic backward path changed the generator's movement by only 0.013%–0.171% on the first seven probes. Its fixed-code mean distance to the nearest target mode still fell from 2.702 at update 4 to 1.164 at update 32. This exposes a route by which improving generated locations can coexist with very weak direct critic-logit influence. The intervention preserves the recipe's forward logits and spatial transport terms. It leaves other possible critic-to-generator pathways open. The experiment covers early acquisition on the two declared architectures. Longer-horizon equilibrium, complete ring coverage and learned-prior movement have separate measurements. [Earlier first-update study](../law4-observable-controls/two_player_readout.md) · [Host training and quality study](../studies/t4-imbalance-nash.md)

## Validation

Both seeds were the protocol seed 0. Each host used the same 32 training batches, an unmodified global recipe, the public deterministic initializer and its original 1,600-update recipe horizon. Both live trajectories recorded 32 generator, 32 critic and 32 prior optimizer updates. Each fourth step compared the ordinary generator with a disposable restored trainer that suppressed the fake critic-logit derivative only during generator backward. Every intact fork reproduced its complete live trainer and named streams. Every muted fork matched the ordinary critic state and consumed streams. A separate process restored both midpoint checkpoints and reproduced the terminal states and batch hashes exactly. The two-host Forge job took 17.50 seconds against its 300-second CPU allowance.

The independent evaluator checked all 64 updates' held-out logits, the 16 scratch panels and both hosts' checkpoints. Regrading the existing artifacts with the subsequent live-checkpoint verification reproduced the original FAIL. The controls reject a frozen critic, a generator moving against its payoff, overwhelming one-player work, cancellation over a window and generator movement independent of the critic signal. A constant shift in critic logits preserves the measured work. [Scorer tests](../../../tests/test_two_player_balance_windows.py) · [Independent grader](../../../experiments/forge/two_player_balance_grading.py)

## Reproduction

The study was run at commit `2e7383156b41462c2cc53889aaa3f0bd64f86d11`. The following commands run the registered experiment and replay its second half in a fresh process. Use the completed local attempt directory that contains `request.json` and both midpoint checkpoints.

```sh
python -m experiments.forge plan t4-nash-v2 --study t4-nash-coupled-balance-v1
python -m experiments.forge --queue-root runs/final-player-balance run t4-nash-v2 --study t4-nash-coupled-balance-v1 --gpus cpu
tail -F runs/final-player-balance/events.jsonl
python -m benchmarks.toy_audit.two_player_balance_replay /path/to/completed/attempt
```
