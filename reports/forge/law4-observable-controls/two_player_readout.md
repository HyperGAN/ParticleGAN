# First-update response under reversed player capacity

**One of four interventions kept both players within the preregistered functional-response bounds.** On the overpowered-critic host, reducing the critic learning-rate multiplier from 1.25 to 0.1 produced a relative critic-to-generator response of 0.623. On the overpowered-generator host, the same change produced 0.080. All four interventions used the same initial weights, MoG, training draw and random streams as the nominal arm of their respective host. The frozen D-then-G update ran through the public GANTrainer. [Protocol](two_player_protocol.json) · [Results and source hashes](two_player_results.json) · [Actual update GIF](../../../docs/media/law4-observable-controls/two_player_training.gif)

| Host | D LR multiplier | G response | D response | Relative D/G | Local gate |
| --- | ---: | ---: | ---: | ---: | --- |
| Overpowered critic | 1.25 | 1.000 | 1.000 | 1.000 | Nominal reference |
| Overpowered critic | 10.0 | 1.000 | 2.044 | 2.044 | FAIL |
| Overpowered critic | 0.1 | 1.000 | 0.623 | 0.623 | PASS |
| Overpowered generator | 1.25 | 1.000 | 1.000 | 1.000 | Nominal reference |
| Overpowered generator | 10.0 | 1.000 | 3.517 | 3.517 | FAIL |
| Overpowered generator | 0.1 | 1.000 | 0.080 | 0.080 | FAIL |

Each response is the signed projection of the observed role's update onto that role's nominal update, divided by the squared norm of the nominal update. The G panel uses 256 fixed initial MoG codes. The D panel uses the same 128 held-out real and 128 initial fake inputs on every observation within a host. The nominal critic update moved its logits by RMS 2.378 on the large-critic host and 0.0155 on the small-critic host. Separate references preserve this difference in the raw measurements and allow comparison of sensitivity to the LR change. Every intervention retained cosine alignment above 0.9998. The registered role-ratio interval was [0.5, 2]; the minimum signed role response was 0.25.

On each host, restoring only the nominal live critic to its pre-update parameters gave a zero critic response and failed the gate. All 4,096 clean live generator samples and every original sample-only gate metric were identical before and after that intervention. The scorer also rejects a directionally rotated response and treats an unresolved nominal update as indeterminate. [Executable controls](../../../tests/test_two_player_functional_response.py)

The comparison measures sensitivity to a single learning-rate change at the common initial state. The nominal value is a unit of measurement, so its value of 1 supplies no evidence of equilibrium. A large logit movement can accompany margin inversion or benign rapid adaptation. These six observations do not distinguish them. Direct data-space transport in T4-Nash can also move G while D responds weakly. Earlier T4 runs measured full-budget quality, P5 documented losses attributable to depth and conditioning, and P3 exhibits rotational dynamics despite bounded displacements. Together these leave sustained two-player balance open. A stronger follow-up would measure matched local responses over an independently fixed trajectory while separately checking the signed game margin, critic influence on the generator and held-out sample recovery. [T4 study](../studies/t4-imbalance-nash.md) · [P5 asymmetry audit](../../four-laws-audit/p5-optimizer-asymmetry.md) · [P3 dynamics audit](../../four-laws-audit/p3-game-dynamics-counterexample.md)

Reproduce from the repository root. The runner writes a complete local context checkpoint per arm, reports each result immediately and renders the goal GIF. It retains the original 1,600-update schedule and stops the diagnostic after its first update. The protocol was frozen as Git blob `280811d0f41051443080d2cdd0bec16428d1b7ec` before execution.

```sh
python -u -m benchmarks.toy_audit.two_player_response --output runs/law4-observable-controls/two-player
```
