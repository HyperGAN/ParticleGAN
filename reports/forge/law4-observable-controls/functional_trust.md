# Functional steps and finite-horizon impulse gain

**BCap failed the prespecified 2× impulse-gain bound on the public narrow-generator, wide-critic fixture.** A small perturbation applied after update 2 amplified by 3.15× after three more updates. Over those same updates the realized joint function displacement stayed within 0.6% of the first-order prediction along the actual parameter step. A one-update linearization check would have missed the amplification. [Frozen protocol](functional_trust_protocol.json) · [Numerical receipt](functional_trust_result.json) · [Five-frame training GIF](../../../docs/media/law4-observable-controls/functional_trust.gif)

| Update | Realized joint step | Linearized joint step | Realized / linearized | Impulse gain at 0.001 | Impulse gain at 0.0005 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2, impulse applied | — | — | — | 1.000 | 1.000 |
| 3 | 0.06410 | 0.06387 | 1.004 | 0.978 | 0.952 |
| 4 | 0.06625 | 0.06604 | 1.003 | 0.769 | 0.800 |
| 5 | 0.07464 | 0.07423 | 1.006 | 3.133 | 3.147 |
| 6 | 0.07141 | 0.07124 | 1.002 | 2.902 | 3.037 |

The observer evaluates the live generator at 32 fixed latent points and the live critic at 32 fixed target points, assigning each player equal weight in the joint RMS norm. For each realized parameter change, automatic differentiation computes the directional derivative at the preceding weights. The impulse measurement instead restarts from the common checkpoint with a positive or negative perturbation to one generator or critic output bias. The two central differences form a response matrix. Its largest singular value, in coordinates normalized to the initial functional response, gives the largest gain over linear combinations of these two measured response columns. The peak changed by 0.44% on halving the impulse magnitude. [Observer and replay](../../../benchmarks/toy_audit/functional_trust.py)

The stable diagonal control peaks at 0.50× after the initial perturbation. The stable shear control reaches 4.06× despite having the same eigenvalues and the same terminal response after reset. A separate control adds an intermediate excursion to copies of the actual terminal draw. Its realized/linearized ratio reaches 9× and both control trajectories end with byte-identical clean samples. These controls test the scorer. The learned trajectory above supplies the BCap measurement. [Controls and numerical results](functional_trust_result.json)

The registered task scores generated mode recall and mass. The archived game audit measures exact matrix powers in an analytic alternating game, including 381.42× gain, and the function-space audit demonstrates nonlinear jumps in other architectures. This diagnostic measures a short response of the actual recipe-owned update at one checkpoint. Resolving the broader capability still requires a matched width or output-gain comparison, separate rare-region response and recovery measurements, and evidence about the remaining perturbation directions. The four-update horizon leaves long-run stability and the full-state Kreiss constant open. [Registered task](../experiments/fl_law4_narrow_trust_kreiss.md) · [Analytic game](../../four-laws-audit/p3-game-dynamics-counterexample.md) · [Function-space audit](../../four-laws-audit/p4-function-space-generality.md)

The CPU diagnostic used protocol seed 0 and the public deterministic initializer with the fixture's BCap recipe, 64-wide generator, 256-wide critic, 256-component MoG prior, batch size 128 and 600-update schedule. It observed updates 3–6 without changing the schedule. Eight finite-impulse replays matched the unperturbed target batches and trainer RNGs throughout, consuming 38 updates including warmup and baseline. A four-update replay from the saved checkpoint independently reproduced the terminal sample digest. The frozen cap was 42 total updates. The receipt includes the resolved recipe, warm-state digest, per-step stream digests and source hashes. The single diagnostic gives no family ranking or ordinary task score.

Run from the repository root. The runner writes the warm checkpoint under `runs/functional_trust/` and emits progress after each baseline update and impulse size.

```sh
python -u -m benchmarks.toy_audit.functional_trust --output /tmp/functional-trust-reproduction
python -m pytest -q tests/test_functional_trust_observables.py
```
