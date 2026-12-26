# Working on ParticleGAN

Start with the [two-step example](../README.md#install) to check your setup or
the [first CPU tests](testing.md#first-cpu-check) to check a code change.
For research work, first read [EXPERIMENTATION.md](../EXPERIMENTATION.md) and
the [repository instructions](../AGENTS.md).

## Find the implementation

The installed library lives in [`particlegan/`](../particlegan/).
Historical studies include snapshots with the same filenames and class names.
From the repository root, these searches stay inside the current package.

```sh
git grep -nE '^class GANTrainer|^def get_recipe\(' -- particlegan/
git grep -n 'def make_prior_regularizer' -- particlegan/
```

| Change | Start here | Focused check |
| --- | --- | --- |
| Verify editable install / venv hygiene | [`particlegan/install_hygiene.py`](../particlegan/install_hygiene.py) (`particlegan-doctor`) and [editable install guide](editable-install-hygiene.md). | [Install hygiene tests](../tests/test_editable_install_hygiene.py) |
| Resolve a preset | [`get_recipe` and `get_recipe_fields`](../particlegan/recipes.py) select a model family and trainer, then apply explicit overrides. Use [`Recipe.from_dict`](api.md#recipes-and-defaults) for saved settings. | [Defaults](../tests/test_recipe_defaults.py) and [restoration](../tests/test_recipe_entrypoint.py) |
| Trace an update | [`GANTrainer`](../particlegan/training.py) assembles the recipe components. Follow `step` → `_execute_step` → `_step` and the [policy hooks](../particlegan/policy.py). | [Trainer tests](../tests/test_training.py) and [Unified-v20 contracts](../tests/test_unified_v20_contracts.py) |
| Change sampling or checkpoints | Read [`GANTrainer.sample`](api.md#gantrainer), `state_dict` and `load_state_dict` together. Check live versus averaged weights, output noise and evaluation randomness. | [Fresh-process continuation](../tests/test_unified_v20_contracts.py) and [inference export](../tests/test_pytorch_loop_inference.py) |
| Add a recipe field | Check [field ownership](forge-field-boundaries.md) and [`validate_registry`](../experiments/forge/boundaries.py). The task fixes architecture, initialization, initial prior and sampling. The recipe owns the updates and regularization. | [Field coverage](../tests/test_forge_boundaries.py) |
| Change the published score summary | Follow the [inventory generator](../reports/forge/regenerate_technique_inventory.py) to [family report rendering](../experiments/forge/family_reports.py). Preserve the original receipts. | [Inventory tests](../tests/test_forge_current_technique_inventory.py) |

## Trace a Unified-v20 update

Follow the [trainer example](../examples/quickstart_gan.py) into
[`GANTrainer._step`](../particlegan/training.py#L1021). The
[component example](../examples/pytorch_loop.py) reuses one fake batch for
both players. The trainer makes two draws.

1. Check the step budget and batch, then get noise scales from `begin_step`.
2. Draw from the training prior and run the generator under `no_grad` for
   the critic update.
3. Freeze the critic and draw again for the generator using `latent_generator`
   and, when configured, `prior_noise_generator`. Follow
   [`should_use_unified_v20_pullback`](../particlegan/_unified_v20/prior.py#L1697)
   to see when a specialized update handles the generator and prior. On the
   shared path, trace `get_recipe().prior_regularizer` through
   `Recipe.make_prior_regularizer`.
4. `finish_step` updates averages, applies enabled row moves and advances the
   counter before optional serving and detached diagnostics.

The critic optimizer owns the step record. At the
[optimizer binding](../particlegan/recipes.py#L3157), even
`_unified_v11_record` points to `opt_d.record` on both optimizers. The models
and prior share that object. [`bind_formulation_records`](../particlegan/training.py#L370)
connects the loss and prior regularizer. Restore the record **in place** from
`trainer.state_dict()["optimizers"][1]["regularizer"]["record"]` so every
consumer sees the restored history. The [continuation test](../tests/test_unified_v20_contracts.py)
checks object identity in a fresh process.

The [mixed-derivative task](../configs/forge/tasks/mixed_derivative_r1r2.json)
pins the exact bytes of `training.py`, including comments. Keep walkthroughs
here and run [the source checks](../tests/test_mixed_derivative.py) when
changing the trainer. Preserve historical source pins.

## Trace an experiment result

The [Forge quickstart](../EXPERIMENTATION.md#quickstart) uses
`python -m experiments.forge` with [repository declarations](../configs/forge/).
The wheel also ships [`particlegan_forge`](../particlegan_forge/) for external
projects with their own registries.

1. Start with the [current inventory](../reports/forge/technique-inventory.md)
   and the [problem list](../reports/forge/problems.md). Distinct tests and
   counted view requirements have different denominators.
2. Follow the [selection](../configs/forge/selections/family-current-v1.json)
   to the candidate. For example, Forge ID [`unified-v20`](../configs/forge/ideas/unified-v20.json)
   corresponds to Python preset `unified_v20`. Compare the resolved fields,
   source and hardware cohort before attributing a result.
3. Use [recall](../EXPERIMENTATION.md#quickstart) for prior work. For a declared
   candidate, read `candidate_lookup` first. Check the candidate ID and evidence
   scope before citing a match. [The glossary](../RESEARCH_GLOSSARY.md)
   defines these terms. Archive copies and diagnostic results retain their
   original scope.

If you edit a report renderer, follow the
[publication refresh instructions](../EXPERIMENTATION.md#maintain-history-and-coverage).
The inventory records the renderer hash, and several reports record the
inventory digest. Check the complete set in a clean checkout with
`python ops/refresh_forge_readouts.py --check --reports-only`.

Run the [relevant CPU checks](testing.md) before submitting a change. Software
checks verify behavior. Learned quality requires the declared task, sampling
law, budget and numerical gates.
