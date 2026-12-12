# CI, PyPI, and GitHub releases

ParticleGAN is published as `particlegan`, separately from HyperGAN. The package
version is declared in [`pyproject.toml`](../pyproject.toml).
Explicit presets and saved recipe restoration retain their documented
contracts. A software release does not requalify archived scientific results.

`develop` always holds the next release. Keep upcoming work there rather than
on a version-specific release branch. Prepare the version, changelog and release
notes on `develop` once the release scope is chosen.

## CI

Check the [Tests runs](https://github.com/HyperGAN/ParticleGAN/actions/workflows/tests.yml)
for the final `develop` commit and the release pull request. Feature-branch PRs
skip the test jobs. The [testing guide](testing.md#ci) explains when each job
runs and how to check changes locally. The [Tests workflow](../.github/workflows/tests.yml)
defines the branch conditions, shard matrix and wheel checks.

The [release workflow](../.github/workflows/release.yml) calls Tests on the
exact `master` or tagged commit. After the CPU and installed-wheel jobs pass,
the distribution job verifies shard coverage, builds the source archive and
wheel, checks their contents and validates the metadata and README with Twine.
The publisher uses those saved distributions.

CUDA optimizer contracts and real-data tests require local GPU verification;
CPU CI does not establish their numerical or training-quality results. Record
focused API and end-to-end HyperGAN smoke/resume checks for the changed paths
before publishing. Preserve archived Forge results instead of rerunning
unchanged scientific studies merely to merge or release.

## Trusted Publishing

The existing publisher uses GitHub identity credentials rather than a stored
PyPI password or token. Its configuration is:

| Field | Value |
| --- | --- |
| PyPI project | `particlegan` |
| GitHub owner/repository | `HyperGAN/ParticleGAN` (formerly `255BITS/ParticleGAN`) |
| Workflow filename | `release.yml` |
| GitHub environment | `pypi` |

The repository's `pypi` environment permits `master` and release tags matching `v*`. Its
name must match the PyPI publisher. Repository Actions must be enabled, the
publishing job must retain `id-token: write`, and the GitHub actor must be able
to create a release. If environment rules require review, resolve that actual
Actions gate before considering publication complete. The
[PyPI publisher settings](https://pypi.org/manage/account/publishing/) are
managed through the existing PyPI account associated with 255labs.xyz.

## Publishing

1. Merge the reviewed changes into `develop`, including the version, README,
   dated `CHANGELOG.md` entry and release notes. Finish the exact HyperGAN
   integration smoke locally before committing its dependency to a release.
2. Wait for CI on the final `develop` commit, then merge the reviewed release
   PR into `master`. The push starts `release.yml`. If PyPI has no files for
   the version in `pyproject.toml`, the workflow builds and tests that exact
   `master` revision before publishing. HyperGAN integration stays on HyperGAN's
   `develop`.
3. After PyPI publishes, the workflow verifies the distribution hashes against
   the tested files from the same run. It then publishes `v<version>` on GitHub
   at the exact tested commit, with links to the PyPI package and changelog.
   If the source release job fails after PyPI succeeds, rerun that job in the
   original workflow run.

   A manually published release can still retry an incomplete PyPI upload.
   The following example uses `RELEASE_SHA` set to the verified commit.

   ```sh
   gh release create v0.11.0 --repo HyperGAN/ParticleGAN \
     --target "$RELEASE_SHA" --title "ParticleGAN 0.11.0" \
     --notes-file /tmp/particlegan-0.11.0-release-notes.md
   ```

   Publishing the release triggers `release.yml`; a draft or tag push alone
   does not publish to PyPI. The version check resolves the tag to a commit,
   and all test/build jobs check out that same commit. Release checks run
   regardless of whether GitHub describes the target as a branch or a SHA.
4. Monitor the release Actions run through its test, distribution and publish
   jobs. The publisher downloads the tested distributions and does not rebuild
   them. Confirm that **all** jobs ran and passed; skipped tests are not a
   successful release gate.
5. Verify the version and distribution hashes on
   [PyPI](https://pypi.org/project/particlegan/), then install the release in an
   isolated environment outside the source checkout:

   ```sh
   python -m venv /tmp/particlegan-release-smoke
   /tmp/particlegan-release-smoke/bin/python -m pip install particlegan==0.18.0
   cd /tmp
   /tmp/particlegan-release-smoke/bin/python -c 'from particlegan import DEFAULT_RECIPE, get_recipe, Recipe; r = get_recipe(); assert DEFAULT_RECIPE == "unified_v20"; assert Recipe.from_dict(r.to_dict()) == r'
   ```

   Also run the prepared HyperGAN training/resume smoke using the released
   package, verifying its import path and distribution version rather than an
   editable checkout. Only then launch the long run with a frozen config.

Local package checks can use `python -m build --outdir /tmp/particlegan-dist`
and `python -m twine check --strict /tmp/particlegan-dist/*`. Keep raw logs,
checkpoints and other bulk artifacts outside Git. Actions retains the tested
package distributions and job logs for the release receipt.
