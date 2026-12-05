# Matched codebook recovery at two observation-noise endpoints

Does Unified v17 recover the same atoms and masses when observation jitter changes from zero to 2% of the atom spacing? A prior Unified v17 run passed the positive-jitter task on an NVIDIA L4. Its score motivates this probe. The probe trains both endpoints together on an RTX A6000 and measures both directly. [Prior receipt](../technique-receipts/5341430d23604357a91f5e9fa0fa17b4.json) · [Frozen study](../../../configs/forge/studies/unified-v17-matched-hex-noise.json)

## Result

**Numerical FAIL.** Across all five terminal observations, the zero-jitter arm captured 0/64 atoms and the positive-jitter arm captured 64/64. At update 1,600, all 4,096 samples from the zero-jitter arm landed in the nearest cell of atom 27 (zero-based index). Every one was farther than 0.20 spacings from its center and the arm failed the capture gate. [Forge study readout](../records/readout-d71eb9d3ef14a33d57b3cf32.json) · [Per-atom counts, mass errors and terminal metrics](receipt.json) · [24-frame training GIF](../../../docs/media/matched-hex-codebook-noise/goal.gif)

| Final measurement | Zero jitter | 2% jitter |
| --- | ---: | ---: |
| Atoms captured | 0/64 | 64/64 |
| Mass TV against target | 0.9889 | 0.0793 |
| RMS nearest-center distance, in spacings | 0.3976 | 0.0476 |
| Outliers | 100% | 0% |

The generated mass distributions differed by 0.9854 TV, against the predeclared 0.10 limit. The positive-jitter arm met all of the original single-arm bounds at each terminal check. Both arms remained finite and completed 1,600 generator, discriminator and prior updates apiece in 292.0 seconds for the pair. This observation locates the failure at zero jitter on this matched fixture. It leaves the jitter level at which recovery changes open.

The worker verified live clean sampling calls on both arms. A fresh GPU checkpoint replay reproduced the final atom arrays and metrics exactly, and replay of both training data streams reproduced the recorded batch digests. The frozen worker omitted the optional `executed_scoring_weights` field expected by the generic provenance observer, which recorded a gap. Later adapter receipts export the observed field. The compact receipt preserves the original gap and numerical grade.

Before testing another recipe or jitter level, inspect the exact and jittered batches around the loss of exact-arm coverage. Replay the existing atomic detector and quota assignment on matched batches and check whether the two branches diverge before collapse. The terminal grades alone cannot identify the mechanism.

## Protocol

The 64 two-dimensional hexagonal centers have spacing 0.65 and permuted Zipf masses with 8:1 skew. Both trainers receive the same atom IDs in the same order on their discriminator and generator batches. The second arm alone adds isotropic Gaussian observation noise with standard deviation 0.013. Each trainer starts with the same initialized networks, 160-component MoG prior of width 0.010, and independent copies of the same named training and evaluation RNG streams. The task rejects divergent trainer RNG streams. Both arms use the global Unified v17 recipe, including its prior updates. Recipe rankings and cross-task comparisons are outside this single-recipe diagnostic. The predeclared budget is 1,600 updates per arm, batch size 128, and 1,200 seconds for the pair. The 24 evaluations each draw 4,096 clean, live samples per arm. [Task](../../../configs/forge/tasks/matched_hex_codebook_noise.json) · [Evaluator](../../../benchmarks/toy_audit/api_matched_codebook.py)

All six gates must pass at each of the last five checks.

| Measurement | Required value | Interpretation |
| --- | --- | --- |
| Fraction finite | 1 in both arms | Every draw yields a valid coordinate. |
| Shared atom recall | ≥ 0.96 | At least 62 of the same 64 atoms are captured in both arms. Capture needs at least two draws and at least a quarter of the expected atom count within 0.25 spacings. |
| Worst endpoint mass TV | ≤ 0.15 | Sum the absolute errors against all 64 Zipf masses and divide by two. |
| Mass TV between endpoints | ≤ 0.10 | Bound the change in the generated mass distribution more tightly than the allowed error against target. |
| Worst endpoint RMS distance | ≤ 0.08 spacings | Measure the nearest-center distance on every finite draw. |
| Worst endpoint outlier rate | ≤ 0.10 | Count draws farther than 0.20 spacings from their nearest center. |

The absolute gates reuse the positive-jitter task's bounds. The two paired gates distinguish different missing atoms and opposite mass shifts that both pass the individual recall and mass limits. Their thresholds were fixed before training. Passing covers the two stated endpoints on this geometry, weight distribution, recipe and budget. The response at intermediate or larger jitter remains unmeasured.

## Reproduction

Use the frozen [protocol commit](https://github.com/HyperGAN/ParticleGAN/commit/8a86388051d9bca246d942dc0faa312adbd68d1e), the project Python environment and an RTX A6000 to reproduce this receipt. The final command tails the Forge event stream while the study runs in another terminal.

~~~sh
python -m experiments.forge plan unified-v17 --study unified-v17-matched-hex-noise
python -m experiments.forge run unified-v17 --study unified-v17-matched-hex-noise --gpus 1
python -m experiments.forge logs --follow
~~~
