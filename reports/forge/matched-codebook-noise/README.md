# Matched codebook recovery at two observation-noise endpoints

Does Unified v17 recover the same atoms and masses when observation jitter changes from zero to 2% of the atom spacing? A prior Unified v17 run passed the positive-jitter task on an NVIDIA L4. Its score motivates this probe. The probe trains both endpoints together on an RTX A6000 and measures both directly. [Prior receipt](../technique-receipts/5341430d23604357a91f5e9fa0fa17b4.json) · [Frozen study](../../../configs/forge/studies/unified-v17-matched-hex-noise.json)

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

Run from the repository root with the project Python environment and an RTX A6000. The final command tails the Forge event stream while the study runs in another terminal.

~~~sh
python -m experiments.forge plan unified-v17 --study unified-v17-matched-hex-noise
python -m experiments.forge run unified-v17 --study unified-v17-matched-hex-noise --gpus 1
python -m experiments.forge logs --follow
~~~
