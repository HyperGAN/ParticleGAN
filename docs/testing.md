# Running the tests

## First CPU check

From the repository root, use Python 3.11 or newer. In a fresh Linux checkout,
set up a virtual environment and check recipe selection and restoration.
Skip the setup commands if you already have a working development environment.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install 'torch>=2.13,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,experiments]'
python -m pip check
particlegan-doctor --require-recipe unified_v22
```

For shared or multi-repo virtual environments (upgrading an existing editable
install with `--no-build-isolation --no-deps -e .` and resolving shadow-import
collisions without manual `PYTHONPATH`), see
[editable install hygiene](editable-install-hygiene.md).

```sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m pytest -q tests/test_recipe_defaults.py tests/test_recipe_entrypoint.py
```

## Full CPU suite

Use a checkout with Git history for the ancestor tests. In the same environment,
add the image, Lunar and Hugging Face dependencies used by CI. Even the
[offline artifact tests](../tests/test_forge_artifact_resolver.py) import
`huggingface_hub`. The [package manifest](../pyproject.toml) defines the extras.

```sh
python -m pip install 'torch>=2.13,<3' 'torchvision>=0.28,<1' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev,experiments,images,lunar,hf]'
python -m pip check
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg
python -m pytest -q
```

- **CPU threads.** A session fixture in `tests/conftest.py` pins
  `torch.set_num_threads` to `OMP_NUM_THREADS`/`MKL_NUM_THREADS` (the smaller
  one when both are set). It also restores that count after any test that
  changes it. Without either variable, torch keeps its own default.
- **End-to-end tests** in [`tests/e2e/`](../tests/e2e/) exercise the production
  Forge view validator, the public-API toy contract and the Git index on the
  real configuration.

## CUDA tests

Pytest deselects `@pytest.mark.cuda` by default to avoid competing with GPU
experiments. In an environment with CUDA-enabled PyTorch and torchvision,
choose an available GPU and explicitly select that marker.

```sh
CUDA_VISIBLE_DEVICES=0 python -m pytest -q -m cuda tests/test_dualnorm_smoothing.py
CUDA_VISIBLE_DEVICES=0 python -m pytest -q -m cuda
```

The command-line `-m` replaces the default selection. Use `-m "cuda or not cuda"`
to run both groups. [Suite policy](../tests/test_suite_policy.py) checks that
tests which skip on CUDA availability carry the marker.

## CI

The [Tests workflow](../.github/workflows/tests.yml) defines the triggers,
job conditions, dependency commands and shard assignments.

- Pushes to `develop` and manual dispatches run the checks. On pull requests
  targeting `develop` or `master`, the test jobs run only when the source is
  `develop` or `master` in this repository. For a feature branch, run local
  checks or dispatch the workflow manually. A skipped job gives no test result.
- The [release workflow](../.github/workflows/release.yml) calls Tests with
  the exact commit for a `master` push or published release.
- The CPU suite runs in eight Python 3.11 shards. Shard 7 handles the
  [history tests](../scripts/ci_history_tests.txt) with a full checkout.
  Shard 0 runs the bounded late-phase renderer separately in a fresh process.
  The distribution job checks the shard receipts for complete, nonoverlapping
  coverage of the sharded collection.
- Separate installed-wheel jobs check base imports on Python 3.12 and exact
  checkpoint continuation with the minimum base dependencies on Python 3.11.
