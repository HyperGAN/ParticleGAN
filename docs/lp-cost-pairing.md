# Where should a trained LP generator pair a cost with the wrong vertex?

The LP generator emits a joint sample $(c,x)$ from its prior. Each cost direction selects a single optimal vertex except at the six ties on the unit cost circle. Shuffling exact vertices among costs preserves feasibility and both marginal distributions, but the paired scorer rejects it. The open question is where an actual generator loses the pairing. [LP task and gates](../reports/forge/experiments/global_minima_lp_polytope.md) · [Scorer and shuffled control](../benchmarks/toy_audit/api_global_minima.py)

## Two predictions on the same polygon

Consider joint outputs that are close to feasible vertices. Fix an angular half-width $h=0.10$ radians and an objective tolerance $g=0.12$ in unit-cost LP units. These are prospective diagnostic parameters. An edge of length 1.2 at angle 0.10 gives about 0.12 regret, so the two accounts nearly agree at that length. The registered polygon has edge lengths from 1.063 to 1.389. The runner-up is a vertex with the second-lowest objective for that cost. The angular-only band contains directions within $h$ of a boundary whose runner-up costs more than $g$ above the optimum. The regret-only band contains directions farther from a boundary whose runner-up lies within $g$ of the optimum.

| Account | Proposed error mechanism | Prediction |
| --- | --- | --- |
| Local context mixing | Costs within angular distance $h$ of a cone boundary can be confused with a nearby context across that boundary. | Wrong runner-up vertices should be more frequent in the angular-only band than in the regret-only band. |
| Small objective difference | A model can select the feasible runner-up when its cost is within $g$ of the optimum. This describes errors as a function of LP regret, even though the GAN trains on joint samples. | Wrong runner-up vertices should be more frequent in the regret-only band than in the angular-only band. |

The first account extends the idea of mixing nearby contexts to a piecewise-constant optimizer. The conditional-fiber result derives drift and apparent covariance for a locally smoothed conditional law. It supplies neither this angular width nor a prediction that a joint GAN performs such smoothing. Both accounts are hypotheses about the trained outputs. [Conditional-fiber assumptions](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)

For an edge of length $L$, let $d$ be the absolute angle from its inward normal. The difference between the two endpoint objectives for a unit cost is $L\sin d$. Near this boundary the endpoints are the best and second-best vertices. A fixed angular window has width $h$ on either side. A fixed regret tolerance has width $\arcsin(g/L)$. At the longest edge a displacement of 0.095 radians falls inside the angular window only. At the shortest edge a displacement of 0.105 falls inside the regret window only.

## Evaluator controls

From each of the six edge normals, place a cost at each signed offset $\pm0.06$, $\pm0.095$, $\pm0.105$, and $\pm0.18$ radians. The exact control returns the correct endpoint. Each damage control swaps endpoints across a boundary on both sides when its own rule holds. Every arm preserves all 48 costs, the multiplicity of each vertex, and primal feasibility. This fixed panel oversamples boundaries to exercise the scorer. The entries below count wrong runner-up vertices among the available rows in each band.

| Scorer input | Angular only | Regret only | Both | Neither |
| --- | ---: | ---: | ---: | ---: |
| Exact endpoint | 0/2 | 0/6 | 0/22 | 0/18 |
| Swap within angular window | 2/2 | 0/6 | 22/22 | 0/18 |
| Swap within objective tolerance | 0/2 | 6/6 | 22/22 | 0/18 |

Reproduce the table or score a saved batch of clean joint draws. Each NumPy row has columns `c1,c2,x1,x2`. The command prints band denominators, all error counts, and the angular-only rate minus the regret-only rate. A missing band yields a null difference. [Diagnostic and controls](../benchmarks/toy_audit/lp_error_localization.py)

```sh
python -m benchmarks.toy_audit.lp_error_localization
python -m benchmarks.toy_audit.lp_error_localization --samples /path/to/live.npy
```

## Prospective trained readout

1. Use the registered LP task, protocol seed 0, the unchanged resolved global recipe, task prior and deterministic initializer. Retain the 3,000-update budget and the 4,096 clean live joint draws from each of the five final scheduled observations. Record the source, recipe and attempt identity with the raw local draws and canonical metrics. The scorer reads the cost produced in the same draw as the vertex. Replacing it with a supplied cost would change the measured object.
2. In each observation, require the registered cost norm, angle coverage and primal feasibility gates to pass before interpreting a paired error. The diagnostic normalizes each nonzero cost and computes the two lowest objectives over the six actual vertices. A gap at most $10^{-7}$ counts as an ambiguous optimum. For each band, divide the number of feasible hits on a wrong runner-up by all rows with unique optima in that band. The task hit radius 0.25 and feasibility tolerance 0.15 define a feasible endpoint hit. Inspect off-vertex outputs, infeasible rows and more distant wrong vertices separately.
3. Before inspecting trained results, require at least ten rows in each disagreement band per observation. A rate difference of at least 0.20 in the same direction across all five checks supports that directional prediction for this cohort. An opposite difference of that size falsifies it. Sparse bands, poor prerequisite metrics, a small or changing difference, or a majority of misses in the two disagreement bands falling outside the runner-up category leave the mechanism unresolved. Report the denominators and all five differences. Repeated observations of one training trajectory do not supply independent confirmation.
4. A directional match would justify a separately frozen geometry intervention. For example, uniform rescaling of the polygon by two preserves its normal cones and doubles its endpoint objective gaps. The angular hypothesis predicts unchanged confusion widths in radians. The fixed-regret hypothesis predicts widths of $\arcsin(g/(2L))$. Freeze the output metric, matched controls and sampling contract first, since rescaling also changes the joint data seen by the trainer.

Only the scorer controls have been measured here. Assigning a law to `recover_cost_conditioned_optima` remains open. Historical training grades and the current leaderboard use the task's registered paired scorer. [Capability mapping](forge-capabilities.md#5-audit-the-mapping)
