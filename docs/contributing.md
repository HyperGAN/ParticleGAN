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
| Resolve a preset | [`get_recipe` and `get_recipe_fields`](../particlegan/recipes.py) select a model family and trainer, then apply explicit overrides. Use [`Recipe.from_dict`](api.md#recipes-and-defaults) for saved settings. | [Defaults](../tests/test_recipe_defaults.py) and [restoration](../tests/test_recipe_entrypoint.py) |
| Trace an update | [`GANTrainer`](../particlegan/training.py) assembles the recipe components. Follow `step` → `_execute_step` → `_step` and the [policy hooks](../particlegan/policy.py). | [Trainer tests](../tests/test_training.py) and [Unified-v20 contracts](../tests/test_unified_v20_contracts.py) |
| Change sampling or checkpoints | Read [`GANTrainer.sample`](api.md#gantrainer), `state_dict` and `load_state_dict` together. Check live versus averaged weights, output noise and evaluation randomness. | [Fresh-process continuation](../tests/test_unified_v20_contracts.py) and [inference export](../tests/test_pytorch_loop_inference.py) |
| Add a recipe field | Check [field ownership](forge-field-boundaries.md) and [`validate_registry`](../experiments/forge/boundaries.py). The task fixes architecture, initialization, initial prior and sampling. The recipe owns the updates and regularization. | [Field coverage](../tests/test_forge_boundaries.py) |
| Change the published score summary | Follow the [inventory generator](../reports/forge/regenerate_technique_inventory.py) to [family report rendering](../experiments/forge/family_reports.py). Preserve the original receipts. | [Inventory tests](../tests/test_forge_current_technique_inventory.py) |

For example, to trace a prior update, inspect `get_recipe().prior_regularizer`.
For `unified_v20`, follow `Recipe.make_prior_regularizer` to
[`_unified_v20/prior.py`](../particlegan/_unified_v20/prior.py). In the trainer,
`should_use_unified_v20_pullback` helps decide whether that batch takes a
specialized update. The [component example](../examples/pytorch_loop.py)
reuses one fake batch for both players. Use the [trainer example](../examples/quickstart_gan.py)
to trace the fresh draw after the critic update.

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

Run the [relevant CPU checks](testing.md) before submitting a change. Software
checks verify behavior. Learned quality requires the declared task, sampling
law, budget and numerical gates.
