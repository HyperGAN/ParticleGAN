# Editable Installs and Environment Hygiene

This guide documents the clean editable-install workflow for `particlegan`
(`develop` / `0.20.2+`), how `unified_v22` and downstream trainers resolve
symbols without manual `PYTHONPATH` overrides, and how to diagnose and eliminate
shadow-import collisions in shared virtual environments.

## Branch status: `develop` vs. legacy `wt-particlegan-pr765`

`develop` (starting with `0.20.1`) is a strict descendant of the legacy
`wt-particlegan-pr765` worktree (`v0.20.0`, commit `a331118b5`, PR #765). It
contains every commit from `wt-particlegan-pr765` plus subsequent `unified_v22`
fixes, including:

- L4 rev-28 `unified-v22` promotion (PR #768),
- GPU-native zero-D2H `laguerre_hard_commitment`,
- conditional and atomic primitives (`PMI` contrast, `JointFiberLaguerreCritic`,
  support rebalancer, EMA-D + Median-Gap Gumbel),
- exact MST persistence and smooth Born-Infeld horizon controls, and
- PR #775 (`fp64` chart halo precision, `fwAD` parity probe fix, opt-in
  conditional discrete engine, and public re-exports).

Downstream repositories do **not** need a separate `wt-particlegan-pr765`
worktree or a multi-repo manual `PYTHONPATH`. Install `develop` in editable mode
(or install `particlegan>=0.20.1` from PyPI).

## Downstream `DualCriticRLTrainer` boundary

`DualCriticRLTrainer` is defined **downstream** in `rtsgame-autobalance`
(`rtsgame_autobalance.models.policy.DualCriticRLTrainer`, evolving from
`rogue.rl.dual_critic.DualCriticPosttrainEngine`); it is not part of the
`particlegan` package.

An editable or wheel install of `particlegan` (`0.20.1+`) cleanly exposes every
ParticleGAN API that `DualCriticRLTrainer` and sibling `unified_v22` downstream
balancers import:

| Import path | Symbols / methods used downstream |
| --- | --- |
| `particlegan` | `DEFAULT_RECIPE` (`"unified_v22"`), `get_recipe("unified_v22", ...)`, `Recipe`, `GANTrainer`, `ParticlePrior`, `bind_formulation_records`, `bind_unified_v22_record` |
| `Recipe` instance | `make_prior`, `apply_prior_policy`, `make_optimizers`, `make_critic_optimizer`, `make_loss`, `make_critic_penalty`, `make_prior_regularizer` |
| `particlegan._unified_v22` | `UnifiedV22GANLoss`, `UnifiedV22CriticPenalty`, `UnifiedV22CriticAdam`, `UnifiedV22Optimizer`, `UnifiedV22PriorRegularizer`, `bind_unified_v22_record`, `_attach_unified_v22_critic_hook` |
| `particlegan.optim.constraint_geometry` | `constraint_geometry_backward` |

> [!NOTE]
> If a downstream repository pins `"particlegan>=0.19.0,<0.20"` in an optional
> dependency extra, running `pip install -e '.[stack]'` against PyPI will
> downgrade `particlegan` to `0.19.x` (which predates `unified_v22`). Update
> downstream version constraints to `particlegan>=0.20.1` or install the
> ParticleGAN checkout editable with `--no-deps`.

## Clean editable install

### 1. Remove stale installations and stray checkout metadata

Inside the target virtual environment, uninstall any previous wheel or editable
copy first, and remove any leftover `particlegan.egg-info/` directory in the
checkout:

```sh
python -m pip uninstall -y particlegan
rm -rf /path/to/ParticleGAN/particlegan.egg-info
```

### 2. Install editable from the `develop` checkout

In a fresh virtual environment (installs base dependencies):

```sh
python -m pip install -e /path/to/ParticleGAN
```

In a pre-provisioned or multi-repo virtual environment where PyTorch/CUDA and
`setuptools` are already installed (avoids network build isolation and preserves
pinned CUDA builds):

```sh
python -m pip install --no-build-isolation --no-deps -e /path/to/ParticleGAN
```

### 3. Verify from outside the checkout without `PYTHONPATH`

The diagnostic CLI and Python checks require ParticleGAN 0.20.2 or later.
Run the bundled `particlegan-doctor` CLI (or `python -m particlegan.install_hygiene`)
from `/tmp` with `PYTHONPATH` unset so current-working-directory imports cannot
mask a misconfigured environment:

```sh
cd /tmp
env -u PYTHONPATH particlegan-doctor \
  --expected-root /path/to/ParticleGAN \
  --require-recipe unified_v22 \
  --min-version 0.20.2 \
  --strict
```

Machine-readable JSON output is available via `--json`. Downstream Python
launchers can enforce the same fail-closed check at startup:

```python
from particlegan.install_hygiene import assert_clean_install

assert_clean_install(
    expected_root="/path/to/ParticleGAN",
    required_recipe="unified_v22",
    min_version="0.20.2",
)
```

## Why shadow-import collisions happen (and how to fix them)

Setuptools' default PEP 660 editable install creates
`__editable__.particlegan-<ver>.pth` and
`__editable___particlegan_<ver>_finder.py`, registering a `MetaPathFinder`
(`_EditableFinder`) that maps only `particlegan` and `particlegan_forge` to the
checkout.

Default PEP 660 mode is strongly preferred over `--config-settings editable_mode=compat`
in multi-repo environments because `compat` adds the entire repository root to
`sys.path`, leaking non-package directories (`ops/`, `scripts/`, `lib/`,
`tests/`, `experiments/`) into downstream projects that define their own `ops/`
or `tests/` packages.

Because setuptools appends `_EditableFinder` to the **end** of `sys.meta_path`
(after `PathFinder`), shadow-import collisions occur in four predictable ways:

| Symptom / finding code | Root cause | Fix |
| --- | --- | --- |
| `shadow_import_collision` | A non-editable `site-packages/particlegan` wheel, `--target` directory, user site-packages copy, `cwd`, or `PYTHONPATH` entry is found by `PathFinder` before `_EditableFinder` runs. | Run `python -m pip uninstall -y particlegan`, remove any leftover `particlegan` directory in `site-packages` or `~/.local/lib/python*/site-packages`, drop manual `PYTHONPATH` entries, and reinstall editable. |
| `editable_target_mismatch` | `particlegan-*.dist-info/direct_url.json` points to an older checkout (e.g. an older `ParticleGAN` clone before PR #765) while `PYTHONPATH` or `cwd` resolves a different tree. | Uninstall and reinstall editable against the intended `develop` checkout; unset `PYTHONPATH`. |
| `multiple_distributions` / `duplicate_editable_finders` | A second `particlegan-*.dist-info` and `_EditableFinder` leak in from the base Python interpreter (e.g. a `uv`-managed interpreter's `site-packages` when a venv inherits system site-packages) or from a stale `particlegan.egg-info/` inside a `PYTHONPATH` checkout. | Uninstall `particlegan` from the base interpreter, delete stray `particlegan.egg-info/` directories, and use isolated virtual environments (`python -m venv` without `--system-site-packages`). |
| `stale_distribution_metadata` | Switching Git branches or pulling `develop` updated `pyproject.toml` (e.g. `0.19.0` to `0.20.1`), leaving older static `particlegan-*.dist-info` metadata in `site-packages`. | Re-run `python -m pip install --no-build-isolation --no-deps -e /path/to/ParticleGAN` so `importlib.metadata` and entrypoints refresh cleanly. |
