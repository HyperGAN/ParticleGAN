# Can a particle encoder recover the conditional odds of two latent causes?

The RHBI custom-COT-145 categorical particle VAE passed its original reconstruction, generation and ELBO gates. Its encoder nevertheless missed the posterior odds of different latent particles by **0.260 mean total variation** at update 1,200. All five terminal checks exceeded 0.10. The measured object was the learned encoder and the target was the live decoder’s own Gaussian likelihood. This exposes an inverse error even when that model generates the two target modes. [Frozen protocol](protocol.md) · [RHBI receipt](rhbi-v7/receipt.json) · [Actual training GIF](../../../docs/media/encoder-posterior-odds/rhbi-v7/goal.gif)

## Exact target

Draw two possible causes from the trained MoG prior. A cause contains both its row identity and its locally perturbed code. Choose one fairly, pass it through the live decoder, and add the observation noise of the declared Gaussian likelihood. Given the two codes and the resulting observation, the equal prior odds cancel. The exact probability that the first code generated the observation is

$$
 p(a\mid x,a,b) =
 \mathrm{sigmoid}\left(
 \frac{\lVert x-G(b)\rVert^2-\lVert x-G(a)\rVert^2}{2\sigma_x^2}
 \right),\qquad \sigma_x=0.03.
$$

The public categorical encoder supplies a routing probability for every row. Within each row it copies the prior's local Gaussian with standard deviation 0.025. Its posterior-to-prior density ratio at a candidate thus depends only on its row. For rows $i,j$, its predicted first-candidate probability is $q_i(x)/(q_i(x)+q_j(x))$. For two codes from the same row it always gives one half. As soon as two such codes have different decoder means, some observations give unequal likelihoods. The discrepancy can be small when the means are close relative to observation noise. This is a restriction of the posterior family under its actual likelihood. It does not require assigning a unique latent label to an observation or assuming a particular learned row ordering. [Executable scorer](../../../benchmarks/toy_audit/encoder_posterior_odds.py) · [Public categorical encoding](../../../particlegan/autoencoder.py)

A deterministic control assigns posterior mass 0.99/0.01 to two labels with the same decoder output, reversing the assignment with the sign of an independent nuisance coordinate. The correct odds are 0.50/0.50. Aggregate label frequencies and posterior reconstructions are identical in the two controls. The paired probability error rises from 0 to 0.49. A simultaneous permutation of row labels leaves the error unchanged. [Semantic controls](../../../tests/test_encoder_posterior_odds.py)

## Archived training states

Each cell below is from update 1,200. The decision uses all five final observations and 4,096 trials per arm per observation. Each arm requires mean binary total variation at most 0.10. Eligibility requires at least 128 ambiguous different-row trials and a mean oracle departure from one half of at least 0.20 at each of the five checks. Original API grades, and the posterior measurements made later on their training states, retain separate source identities.

| Original local run | Original API grade | Original generation suffix | Different-row TV | Same-row TV | Ambiguous different-row trials | Posterior result |
| --- | --- | --- | ---: | ---: | ---: | --- |
| RHBI v7 custom-COT-145 | PASS | PASS | 0.260 | 0.044 | 1,002 | FAIL · [receipt](rhbi-v7/receipt.json) · [GIF](../../../docs/media/encoder-posterior-odds/rhbi-v7/goal.gif) |
| Axiom v7 stage 4 | FAIL | FAIL | 0.286 | 0.101 | 734 | FAIL · [receipt](axiom-v7/receipt.json) · [GIF](../../../docs/media/encoder-posterior-odds/axiom-v7/goal.gif) |
| WFR-Core M22 | FAIL | FAIL | 0.278 | 0.187 | 189 | FAIL · [receipt](wfr-m22/receipt.json) · [GIF](../../../docs/media/encoder-posterior-odds/wfr-m22/goal.gif) |
| WFR-Core M3 | FAIL | FAIL | 0.261 | 0.227 | 10 | INCONCLUSIVE · [receipt](wfr-m3/receipt.json) · [GIF](../../../docs/media/encoder-posterior-odds/wfr-m3/goal.gif) |

Zeroing the trained encoder's weights after the final measurement increased the different-row error to 0.474, 0.484, 0.494 and 0.496 respectively. The same latent candidates, decoder calls and likelihood noise were replayed. Within-row encoder predictions remained exactly one half. The four selected historical runs have different training sources and recipe configurations. These results establish no trainer ranking. The sharper BiGAN question of injective continuous round trips and the VAE's KL identity remain separate claims.

## Current-source worker result

The bounded CPU Forge job trained the categorical host with its existing `bispf-optimized-quintic-v1` candidate and then evaluated all 25 checkpoints. The native VAE case passed. The posterior diagnostic failed at all five terminal observations on different-row odds, ending at **0.2215** against 0.10. Within-row error was **0.0559**, with 1,107 ambiguous different-row trials. The job recorded 1,200 updates each for the encoder, generator, discriminator and prior, and 28.13 seconds total worker wall time. A subsequent audit verified all 25 original checkpoint hashes, measured the saved states again and recomputed the same failed bound under the stricter receipt checks. [Concluded Forge study](../records/readout-95c72b1e3c87e9cec0afa3cc.json) · [Current-source receipt](bispf-quintic/receipt.json) · [Training GIF](../../../docs/media/encoder-posterior-odds/bispf-quintic/goal.gif) · [Worker binding](bispf-quintic/worker.json)

A preliminary local integration attempt completed 1,200 CPU updates before receipt assembly errored on a missing CUDA model field. Its posterior result was ungraded. The published worker run used CPU-aware provenance.

## Reproduction and Forge registration

The archive replay restored live model weights from all 100 original checkpoints and performed zero updates. It checks the original API receipt and individual checkpoint SHA-256 values against their adapter receipt, then checks source bytes against the recorded execution. The RHBI run included local changes at training time. Its replay reconstructs seven source files from retained Git blobs matching the recorded hashes. Raw checkpoints remain in the original local run directories. The committed receipts and the nine-frame GIFs retain measured summaries and provenance. [Replay driver and source blobs](replay_archive.py)

Run from the repository root in the project Python environment. Supply the directory containing the original runs and a fresh output directory.

```sh
python reports/forge/encoder-posterior-odds/replay_archive.py rhbi-v7 /path/to/runs runs/posterior-rhbi-replay
```

The prospective Forge worker trains the original categorical VAE task with the selected global recipe, evaluates its complete checkpoint sequence through the same scorer, and regrades both posterior errors. Its sampling, budget, updates and encoder implementation come from that task. Insufficient contrast or too few ambiguous pairs yields a blocked diagnostic with the reason recorded. To regrade an exported worker result, point its evidence `artifact_root` at the directory containing the byte-identical `goal.gif`. Grading validates the GIF digest against the compact posterior readout. Archived measurements supply no prospective qualification. [Research task](../../../configs/forge/tasks/cap_encoder_posterior_odds.json) · [Diagnostic view](../../../configs/forge/views/encoder_posterior_odds.json) · [CPU study](../../../configs/forge/studies/bispf-categorical-posterior-odds-v1.json)

```sh
python -m experiments.forge plan bispf-optimized-quintic-v1 --study bispf-categorical-posterior-odds-v1
python -m experiments.forge run bispf-optimized-quintic-v1 --study bispf-categorical-posterior-odds-v1 --gpus cpu
```
