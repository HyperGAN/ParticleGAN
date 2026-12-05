# Does four-mode AE-GAN training produce near-opposing decoder gradients?

**Zero of 1,200 updates reached the prespecified conflict band.** Reconstruction and adversarial gradients on the shared decoder had negative cosine on 79 updates. The smallest cosine was −0.771 and the median was +0.667. Both gradients were nonzero at every update. Each 300-update quarter had zero opportunities at the frozen −0.90 threshold. The outcome is **insufficient exposure**. The realized progress fraction in that band is undefined. [Frozen decision rule](protocol.md) · [Actual decoder measurements over training](../../../docs/media/ae_objective_conflict/conflict.gif)

On the original four-mode task, BISPF optimized quintic received a numerical **FAIL**. At update 1,200 it reconstructed the correct mode on 99.80% of held-out rows, generated four modes with 99.19% precision, and reached mass TV 0.0437. Its smallest within-mode covariance eigenvalue ratio was 0.0796 against a minimum of 0.10. This run gives no basis for attributing the missed spread to near-opposing shared-decoder gradients. Other parameter blocks and recipes remain open. [Source-bound results and replay hashes](receipt.json)

The original public host supplied both differentiable loss terms and applied every update. We observed their exact gradients on the generator parameter block and its actual displacement. The uninstrumented run reproduced the measured run's initial and final checkpoint digests, seen batches, resolved recipe and every scheduled held-out score. An earlier instrumentation attempt received duplicate post-step notifications from nested optimizer calls and stopped on update 1. The completed pair observes the outer optimizer call.

To reproduce, run the command below in the project environment. Each arm has a 600-second cap. The raw checkpoints, per-update measurements and complete API receipts are local. The GIF displays one point per actual update and the common threshold on fixed axes.

```sh
python -u -m benchmarks.toy_audit.ae_objective_conflict runs/ae-conflict/reproduction > ae-conflict.log 2>&1
tail -F ae-conflict.log
```
