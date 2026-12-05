# Functional trust after a signed impulse

**BISPF exceeded both finite-response bounds.** A +0.001 impulse to the critic output bias at update two produced a **26.17×** joint function displacement eight updates later on the width-64 critic host. The largest one-step displacement on either host was 0.0992 RMS against a limit of 0.5. The largest realized-to-linearized step ratio was 1.479 against a limit of 2. Local step sizes and predictions therefore passed throughout both trajectories, while the impulse response failed. [Original study readout](../records/readout-2c787678a510c110f045eb8a.json) · [Training GIF](../../../docs/media/functional_trust_trajectory/goal.gif)

| Critic width | Critic query stratum | Peak gain | Impulse at peak | Updates after impulse | Largest gain at horizon eight |
| ---: | --- | ---: | --- | ---: | ---: |
| 64 | Common modes | 26.167 | Positive critic bias | 8 | 26.167 |
| 64 | Rare rail | 26.162 | Positive critic bias | 8 | 26.162 |
| 256 | Common modes | 6.869 | Negative second generator bias | 7 | 6.628 |
| 256 | Rare rail | 6.910 | Negative second generator bias | 7 | 6.773 |

Each ratio compares the function distance between a perturbed trajectory and its unperturbed twin at the same update to their distance immediately after injection. Fixed queries measure the generator and critic with equal RMS weight. The peak cap was 2 and the horizon-eight cap was 1.5. On the width-64 host, the generator accounted for 99.96% of the squared joint distance at the common-mode peak even though the initial perturbation was on the critic. Both matched-width and imbalanced-width cohorts crossed the peak cap at horizon two. The larger peak in the matched-width cohort leaves a width-only explanation insufficient for this trajectory. An interpretation in terms of a global Kreiss constant would require other perturbation directions and horizons. [Frozen design](protocol.md) · [Metrics, per-horizon curves and hashes](receipt.json)

The single seed-zero CPU job trained two reference trajectories and twelve signed perturbation forks with unchanged `bispf-optimized-v1`. It consumed 116 public updates and 16.82 worker seconds of its 300-second reservation. The generator, initial prior, training data and training stochastic streams matched between the width cohorts. Each signed fork shared a complete warmed trainer checkpoint with its reference. The earlier BCap result used a separate recipe and initialization contract. [Earlier experiment](../law4-observable-controls/functional_trust.md) · [Forge study](../../../configs/forge/studies/bispf-functional-trust-v1.json)

The independent evaluator reconstructed all 126 observed live model states on the fixed inputs and all 16 unperturbed JVPs from adjacent saved weights. It checked the exact sign, coordinate and magnitude of each injected perturbation. Seven scorer controls distinguish a stable contraction, matched-endpoint shear, rare-only excursion, delayed recovery, oversized accurately predicted step, underprediction and a frozen critic. A fresh process reproduced the strongest fork's final trainer state, optimizer histories, named RNG states and eight batches after starting from update two. A subsequent integrity check rejected a changed worker-observed recipe and an EMA serving label, detected missing execution evidence and recovered the original numerical FAIL. [Replay](replay.py) · [Scorer tests](../../../tests/test_functional_trust_trajectory.py)

## Reproduction

The original study used source commit `0ec68b09cd351114c1a6f624573a1865c802f4db`. Run the registered study from the project environment. A terminal grade of FAIL is an expected outcome of these gates. The queue retains the checkpoints, full response arrays, GIF and raw receipts locally.

```sh
python -m experiments.forge plan bispf-optimized-v1 --study bispf-functional-trust-v1
python -u -m experiments.forge --queue-root runs/trust-research run bispf-optimized-v1 --study bispf-functional-trust-v1 --gpus cpu
tail -F runs/trust-research/events.jsonl
python reports/forge/functional-trust/replay.py runs/trust-research/bispf-functional-trust-v1/<attempt-id>
```
