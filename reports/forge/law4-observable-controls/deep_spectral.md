# A lost direction in a trained 16-layer critic

The valley critic kept ROC-AUC **1.000** after removing a rotated singular direction from its eighth hidden layer. Its gain along that direction fell from **0.52687** to **1.64 × 10⁻⁸**. The test uses the terminal live weights from Unified-v17’s 800-update `fl_law4_cond_swap_deep_critic_v3` run, with zero new training updates. [Frozen protocol](deep_spectral_protocol.json) · [Numerical receipt](deep_spectral_result.json) · [Original 24-frame training GIF](../../../docs/media/law4-observable-controls/deep_spectral.gif)

| Valley critic on the same held-out panel | Gain along original right singular vector 48, relative to baseline | Valley ROC-AUC | Clean HQ | Mass TV |
| --- | ---: | ---: | ---: | ---: |
| Original | 1.00000 | 1.000 | 0.99658 | 0.01660 |
| Remove singular mode 48 | 3.11 × 10⁻⁸ | 1.000 | 0.99658 | 0.01660 |
| Remove singular mode 1 | 1.00000 | 1.000 | 0.99658 | 0.01660 |

The diagnostic froze the layer and singular-value rank before replay. It evaluated the same original right singular vector throughout. Its largest squared coordinate was 0.113, and its singular value was 42.8% of the leading value. Removing mode 48 changed the operator on the orthogonal complement by only 2.48 × 10⁻⁸ of the original Frobenius norm. Removing the leading mode preserved the measured direction. The task’s clean sample scores come from its separate generator arm. The table uses one fixed CPU draw of 4,096 samples across arms. The original RTX A6000 run reached HQ 0.99268 and passed five of five terminal checks. [Original study readout](../records/readout-4073c1be2458b0743355360e.json)

**Learned recovery remains open.** This replay measures one terminal linear operator. A recovery probe needs a weak direction measured before training, its gain along the original basis across updates, and a held-out probe of the resulting function. Symmetry across deep generators and critics also requires a matched deep-generator arm and a shallow-critic force-jitter control. The earlier P0 gradient-spectrum measurements and P5 force-field perturbations apply to their own fixtures. [P0 rank audit](../../four-laws-audit/p0-law43-rank-audit.md) · [P5 optimizer asymmetry](../../four-laws-audit/p5-optimizer-asymmetry.md)

## Replay

Use the retained Forge run store or copy the four files listed under `file_sha256` in the protocol from that store. The attempt directory is `unified-v17-aligned-laws-v5-rtx-final-study/99e31f9e1e7c45b3afc392f13b37ab07` relative to `runs/forge`. The required terminal checkpoint is `state.pt` with SHA-256 `5ab0b1908b2832ed4caed7956ec4448148061bca074c566a73f8af944bc4599e`. The retained run store supplies the checkpoint and request. Git supplies the original Python source.

```bash
run_store=/path/to/retained/runs/forge
attempt="$run_store/unified-v17-aligned-laws-v5-rtx-final-study/99e31f9e1e7c45b3afc392f13b37ab07"
original_src="$run_store/snapshots/3d49b745edf1deb20408e7be9be20f0e01c60005aac8c41f29affb466124c857"
python benchmarks/toy_audit/deep_spectral.py --attempt-dir "$attempt" --source-root "$original_src"
```

An original-source checkout at `8c7ef2d2ad47677bf6102fb1577228c494ffbd00` can also provide `--source-root`. The evaluator checks the imported Python files against the archived source manifest and validates the attempt artifact hashes, recipe, task and training budget. [Replay code](../../../benchmarks/toy_audit/deep_spectral.py)
