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

At the initial review, scorer controls supplied the only discriminating observations. The structural observation-channel result and the later trained acquisition appear below. Historical training grades and the current leaderboard use the registered paired scorer. [Capability mapping](forge-capabilities.md#5-audit-the-mapping)

## Retained-run eligibility review

After freezing the readout in `d75eca6c4`, we checked all three retained baseline attempts and the separate smoke attempt. **Zero of four had the required five clean joint panels.** The two completed CUDA baselines evaluated 4,096 draws at each of steps 2,500, 2,625, 2,750, 2,875 and 3,000. Each NPZ stores only the first 512 points as two display projections per observation. One contains clipped vertex coordinates. The other contains cost angle and clipped objective. The final checkpoint contains only the trainer state at update 3,000. The bytes of every listed artifact matched its receipt SHA-256.

| Attempt | Original status and budget | Independent prerequisite check over the five observations |
| --- | --- | --- |
| Axiom, RTX A6000 | Complete, numerical FAIL, 3,000 updates | Cost-angle KS 0.1111–0.1312 and cost-norm RMS 0.0818–0.1642 each exceed 0.08 at every check. Both feasibility gates pass at every check. |
| Unified v17, RTX A6000 | Complete, numerical FAIL, 3,000 updates | Cost-angle KS 0.1482–0.1508 exceeds 0.08 at every check. Cost-norm RMS and both feasibility gates pass at every check. |
| `r1r2`, baseline directory | Execution ERROR, zero updates | The recipe selector rejected this name. The receipt contains zero observations. |
| Unified v17, CPU smoke | Complete short diagnostic, 16 updates | 128 draws per observation and 128-point display projections. |

The receipts record protocol seed 0 and source HEAD `aaade39933e1d6ad0c3ac9efbe4e887c1b79331a`. The LP scorer was absent from that commit's tree. Its recorded file SHA-256, `63452914548caccf94a0256725cddb7b83675f4e690f569972d8dc9d77c65fe7`, matches Git blob `236dca227c703c2b1b32da0c7060b5b5757e8d4c` in the subsequent task registration. The original metrics retain that source identity. [Matching scorer and capture limits](https://github.com/HyperGAN/ParticleGAN/blob/829b1432941b1ac7277ee3a8c5f157d4936bcad7/benchmarks/toy_audit/api_global_minima.py#L783-L816)

Each local path below is relative to `runs/` and contains the `api-global-minima-lp-polytope/` case directory. The hashes identify the exact inputs checked.

| Attempt directory | Receipt SHA-256 | Observations NPZ SHA-256 |
| --- | --- | --- |
| `global-minima-baseline/axiom` | `67e605075adee3a8919b15971bf85de87a6301ddd385ca44506d25927d85aef7` | `90a1172a269e79f08da541bf06a01a581112f2812c96a829ef2b841e55e4cf7b` |
| `global-minima-baseline/unified_v17` | `c74a402420fc75a6cd473c7771418d2f6f605d2ca4916e5bccc0f576b68b7df2` | `bf63fd5d1dc7690913aec6e78094e6ea4b472e0864c0ccdcf97d685e8731e71c` |
| `global-minima-baseline/r1r2` | `b3566be22ecfc8f30034c55939b04af8b62da07a59738b05b3c2a238ae80459f` | No artifacts |
| `global-minima-smoke` | `9c2011bef908ab1cefaff77a6380cb255705991d8a038a63ba256e2bed353cb6` | `ff2e4d3f834bd11d9e3d7bc57819c436af57777262dc89a12ad704a094156c3f` |

The band counts and directional differences for these archived attempts remain unmeasured.

## Frozen trained acquisition

Use the opt-in public `unified_v18` preset, the registered successor to Unified v17. The previous baseline directory contains no v18 LP run. This choice fixes a single global recipe before acquiring any new joint panels. The diagnostic uses the registered public-API toy fixture and its seed-0 deterministic initializer, clean live sampler, 3,000 updates, 24 post-update observations and 300-second execution cap on one RTX A6000. The trainer receives the case-owned dimensions and prior and the original recipe update policy. Capture the exact return value of the public sampler at terminal steps 2,500 through 3,000 at intervals of 125. Replay all nine canonical gate metrics from each saved array before computing the frozen directional differences. Record one acquisition and terminate at the declared budget. [Capture and replay](../benchmarks/toy_audit/lp_trained_readout.py)

### What the observation channel identifies

Let $`C`$ be uniform on the cost circle. Consider the joint laws of $`(C,x^*(C))`$ and $`(C,x^*(-C))`$. Since $`C`$ and $`-C`$ have the same law, both experiments expose the same cost marginal and the same feasible-vertex marginal. Yet the second law maximizes the objective at the original cost. Its excess over the minimum is the directional width of the full-dimensional polygon, strictly positive for every unit cost. Thus the operator that reports only the two marginals is noninjective on these joint laws. Observing the paired objective distinguishes them. This gives a structural instance of the population-injectivity condition of `law3_obs` with an explicit observation operator. The registered GAN already receives paired rows. Which training error pattern it produces remains a separate empirical question. [Observation identifiability](theory-laws.md#33-identifiability-observation-metric-and-fiber-identifiability)

The CUDA acquisition shares its device with another compute process. Before the first terminal observation, at 1,750 updates in 182 seconds, we specified a resource recovery if and only if it expires before completing 3,000 updates. Retain the partial CUDA result, then use the task's allowed one-thread CPU cohort for one fresh 300-second acquisition with the same seed, initialization, recipe, target, cadence and capture. Adjudicate each cohort independently. A completed acquisition, including a numerical FAIL or an unresolved hypothesis, terminates acquisition.

## Trained result

**Unified v18 completed 3,000 updates on one CPU thread in 88.0 seconds. At each final check it recovered six vertices and passed eight of the nine registered gates. Cost-angle KS ranged from 0.1390 to 0.1437 against the 0.08 maximum.** The canonical task grade is numerical FAIL. The prior was a 128-particle MoG with four latent dimensions, sigma 0.1, and the preset's learned-prior policy. The original CPU receipt contains the initialization, batch-sequence and full resolved-recipe identities. Each archived panel exactly reproduces its nine original gate metrics. [CPU receipt and panel hashes](../reports/forge/lp-cost-pairing/unified-v18-cpu.json) · [Actual-training GIF](media/global-minima-lp/unified-v18-cpu.gif)

| CPU step | Cost-angle KS | Cost-norm RMS | Mean / p95 feasibility violation | Angular-only wrong / rows | Regret-only wrong / rows | Rate difference |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 2,500 | 0.1437 | 0.0756 | 0.00135 / 0.00574 | 0/0 | 0/0 | Undefined |
| 2,625 | 0.1427 | 0.0766 | 0.00137 / 0.00583 | 0/0 | 0/1 | Undefined |
| 2,750 | 0.1412 | 0.0756 | 0.00148 / 0.00572 | 0/0 | 0/3 | Undefined |
| 2,875 | 0.1402 | 0.0756 | 0.00126 / 0.00541 | 0/0 | 0/0 | Undefined |
| 3,000 | 0.1390 | 0.0759 | 0.00125 / 0.00561 | 0/0 | 0/3 | Undefined |

The scored joint draws satisfy both primal-feasibility prerequisites and the cost-norm prerequisite throughout. Their cost directions leave the angular-only band empty in all five panels. Under uniform cost angles, the declared polygon and band widths imply expected counts of 18.1 angular-only and 36.8 regret-only per 4,096 draws. Each observed disagreement band falls below the frozen minimum of ten. **Neither localization hypothesis can be adjudicated.** A further geometry intervention would still need a generator that covers the disagreement bands under the registered joint sampling contract.

The shared RTX A6000 reached the 300-second cap at update 2,966. Its execution status is INCOMPLETE. It retained the four scheduled 4,096-row panels at steps 2,500, 2,625, 2,750 and 2,875. All four fail the cost-angle gate (KS 0.1484, 0.1508, 0.1505 and 0.1486), pass cost norm and both feasibility gates, and contain zero rows in **both** disagreement bands. The fifth scheduled observation is missing. Its four measured points have undefined rate differences and supply no full-budget task grade. [CUDA receipt and panel hashes](../reports/forge/lp-cost-pairing/unified-v18-cuda.json)

The CPU and CUDA acquisitions are separate diagnostic cohorts for one recipe. The JSON receipts include the exact per-step band breakdowns, SHA-256 identities of the original receipts and arrays, and acquisition source hashes. The panel arrays, raw event output and final trainer states are local artifacts. To verify these original local artifacts or reproduce the complete CPU acquisition in a fresh directory, run the corresponding command.

```sh
python -m benchmarks.toy_audit.lp_trained_readout runs/lp-trained/unified-v18 --replay --expected reports/forge/lp-cost-pairing/unified-v18-cuda.json
python -m benchmarks.toy_audit.lp_trained_readout runs/lp-trained/unified-v18-cpu --replay --expected reports/forge/lp-cost-pairing/unified-v18-cpu.json
python -u -m benchmarks.toy_audit.lp_trained_readout runs/lp-trained/fresh-cpu --device cpu
```
