"""Regression tests for editable install packaging, unified_v22 exposure, and shadow-import hygiene."""
from __future__ import annotations

import json
import os
import shutil
import site
import subprocess
import sys
import sysconfig
import textwrap
import tomllib
import venv
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from setuptools.config import expand as setuptools_expand

from particlegan.install_hygiene import (
    DistributionInfo,
    InstallHygieneError,
    assert_clean_install,
    format_report,
    inspect_particlegan_environment,
)

ROOT = Path(__file__).resolve().parents[1]


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _create_isolated_offline_venv(venv_dir: Path) -> tuple[Path, Path]:
    """Create a clean venv with host runtime deps symlinked, excluding any host particlegan."""
    venv.EnvBuilder(system_site_packages=False, symlinks=(os.name != "nt"), with_pip=False).create(venv_dir)
    bin_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    python_exe = bin_dir / ("python.exe" if os.name == "nt" else "python")

    venv_site = Path(
        subprocess.check_output(
            [str(python_exe), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
    )

    host_site_dirs: list[Path] = []
    seen_dirs: set[Path] = set()
    candidates = [
        sysconfig.get_path("purelib"),
        sysconfig.get_path("platlib"),
        *site.getsitepackages(),
    ]
    user_site = site.getusersitepackages()
    if user_site:
        candidates.append(user_site)
    for raw in candidates:
        if not raw:
            continue
        p = Path(raw)
        if p.is_dir():
            resolved = p.resolve()
            if resolved not in seen_dirs:
                seen_dirs.add(resolved)
                host_site_dirs.append(resolved)

    for src_dir in host_site_dirs:
        for entry in src_dir.iterdir():
            low = entry.name.lower()
            if "particlegan" in low:
                continue
            if entry.suffix == ".pth":
                try:
                    if "particlegan" in entry.read_text(encoding="utf-8", errors="ignore").lower():
                        continue
                except OSError:
                    continue
            dst = venv_site / entry.name
            if dst.exists() or dst.is_symlink():
                continue
            dst.symlink_to(entry, target_is_directory=entry.is_dir())

    return python_exe, venv_site


def _clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    if extra:
        env.update(extra)
    return env


def test_pyproject_package_discovery_includes_unified_v22_and_hygiene_entrypoint(tmp_path):
    cfg = _pyproject()
    find_cfg = cfg["tool"]["setuptools"]["packages"]["find"]
    discovered = set(
        setuptools_expand.find_packages(
            where=find_cfg["where"],
            include=find_cfg["include"],
            exclude=find_cfg.get("exclude", ()),
            namespaces=find_cfg.get("namespaces", False),
            root_dir=ROOT,
        )
    )

    # Every directory under particlegan/ with __init__.py must be discovered.
    expected_subpackages = {
        ".".join(init_file.parent.relative_to(ROOT).parts)
        for init_file in (ROOT / "particlegan").rglob("__init__.py")
    }
    assert expected_subpackages <= discovered
    assert {
        "particlegan",
        "particlegan._unified_v22",
        "particlegan.optim",
        "particlegan_forge",
    } <= discovered
    for excluded in ("tests", "experiments", "reports", "docs", "ops", "scripts", "benchmarks"):
        assert excluded not in discovered
        assert not any(pkg.startswith(f"{excluded}.") for pkg in discovered)

    scripts = cfg["project"].get("scripts", {})
    assert scripts.get("particlegan-doctor") == "particlegan.install_hygiene:main"

    # Build a wheel from a staged copy in tmp_path (never mutating ROOT) and inspect entries.
    stage = tmp_path / "stage"
    dist = tmp_path / "dist"
    stage.mkdir()
    dist.mkdir()
    for name in ("pyproject.toml", "MANIFEST.in", "README.md", "LICENSE"):
        shutil.copy2(ROOT / name, stage / name)
    for pkg in ("particlegan", "particlegan_forge"):
        shutil.copytree(ROOT / pkg, stage / pkg)

    wheel_name = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                "import os, sys, setuptools.build_meta as bm; "
                "os.chdir(sys.argv[1]); "
                "print(bm.build_wheel(sys.argv[2]))"
            ),
            str(stage),
            str(dist),
        ],
        text=True,
    ).strip().splitlines()[-1]
    wheel_path = dist / wheel_name
    assert wheel_path.is_file()

    with zipfile.ZipFile(wheel_path) as zf:
        names = set(zf.namelist())
        wheel_roots = {name.split("/")[0] for name in names}
        assert all(
            root in {"particlegan", "particlegan_forge"} or root.endswith(".dist-info")
            for root in wheel_roots
        ), wheel_roots
        assert "particlegan/install_hygiene.py" in names
        assert "particlegan/_unified_v22/__init__.py" in names
        assert "particlegan/optim/constraint_geometry.py" in names
        entry_points_member = next(n for n in names if n.endswith(".dist-info/entry_points.txt"))
        entry_points_text = zf.read(entry_points_member).decode("utf-8")
        assert "particlegan-doctor = particlegan.install_hygiene:main" in entry_points_text


def test_isolated_editable_install_resolves_checkout_exposes_unified_v22_and_downstream_apis(tmp_path):
    cfg = _pyproject()
    expected_version = cfg["project"]["version"]
    venv_dir = tmp_path / "venv"
    python_exe, venv_site = _create_isolated_offline_venv(venv_dir)
    env = _clean_env()

    install = subprocess.run(
        [str(python_exe), "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", str(ROOT)],
        check=False,
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert install.returncode == 0, install.stdout + install.stderr

    # Verify PEP 660 editable install files and metadata without leaking repo root onto sys.path.
    direct_url_files = list(venv_site.glob("particlegan-*.dist-info/direct_url.json"))
    assert len(direct_url_files) == 1, direct_url_files
    direct_url = json.loads(direct_url_files[0].read_text(encoding="utf-8"))
    assert direct_url["dir_info"]["editable"] is True
    assert Path(direct_url["url"].removeprefix("file://")).resolve() == ROOT.resolve()

    probe_script = textwrap.dedent(
        """
        import importlib.metadata
        import importlib.util
        from pathlib import Path
        import sys
        import torch
        from torch import nn

        expected_root = Path(sys.argv[1]).resolve()
        expected_version = sys.argv[2]

        # PEP 660 editable install must NOT leak repo-root non-package directories onto sys.path.
        assert str(expected_root) not in [str(Path(p).resolve()) for p in sys.path if p]
        assert importlib.util.find_spec("ops") is None

        import particlegan
        import particlegan._unified_v22 as v22
        from particlegan.optim.constraint_geometry import constraint_geometry_backward
        from particlegan.install_hygiene import assert_clean_install

        assert Path(particlegan.__file__).resolve() == expected_root / "particlegan" / "__init__.py"
        assert Path(v22.__file__).resolve().is_relative_to(expected_root / "particlegan")
        assert importlib.metadata.version("particlegan") == expected_version
        assert particlegan.DEFAULT_RECIPE == "unified_v22"

        report = assert_clean_install(
            expected_root=expected_root,
            required_recipe="unified_v22",
            min_version=expected_version,
            strict=True,
        )
        assert report.ok and not report.errors and not report.warnings

        # Exercise the exact ParticleGAN unified_v22 API surface consumed by downstream DualCriticRLTrainer.
        torch.manual_seed(0)
        z_dim, data_dim, bsz = 4, 4, 4
        gen = nn.Sequential(nn.Linear(z_dim, 16), nn.GELU(), nn.Linear(16, data_dim))
        critic_anchor = nn.Sequential(nn.Linear(data_dim, 16), nn.GELU(), nn.Linear(16, 1))
        critic_rl = nn.Sequential(nn.Linear(data_dim, 16), nn.GELU(), nn.Linear(16, 1))

        recipe = particlegan.get_recipe(
            "unified_v22",
            z_dim=z_dim,
            num_particles=16,
            batch_size=bsz,
            total_steps=10,
            lr=1e-3,
            rhbi_cond_ot_weight=0.0,
        )
        rng = torch.Generator().manual_seed(0)
        prior = recipe.make_prior(device="cpu", generator=rng)
        recipe.apply_prior_policy(prior)

        opt_g, opt_d_anchor = recipe.make_optimizers(gen, critic_anchor, prior=prior)
        opt_d_rl = recipe.make_critic_optimizer(critic_rl)
        loss_anchor = recipe.make_loss()
        loss_rl = recipe.make_loss()
        penalty_anchor = recipe.make_critic_penalty(opt_d_anchor)
        penalty_rl = recipe.make_critic_penalty(opt_d_rl)
        prior_reg = recipe.make_prior_regularizer(prior=prior)

        v22._attach_unified_v22_critic_hook(critic_anchor, opt_d_anchor.record)
        v22.bind_unified_v22_record(opt_d_anchor.record, loss_anchor, opt_d_anchor, prior_reg, opt_g, prior)
        v22._attach_unified_v22_critic_hook(critic_rl, opt_d_rl.record)
        v22.bind_unified_v22_record(opt_d_rl.record, loss_rl, opt_d_rl)

        real_x = torch.randn(bsz, data_dim, generator=rng)
        with torch.no_grad():
            z_d, _ = prior.sample(bsz, generator=rng)
            fake_d = gen(z_d)

        opt_d_anchor.zero_grad(set_to_none=True)
        d_loss_a = loss_anchor.d_loss(critic_anchor(real_x), critic_anchor(fake_d)) + penalty_anchor(
            critic_anchor, real_x, fake_d
        )
        d_loss_a.backward()
        opt_d_anchor.step()

        opt_d_rl.zero_grad(set_to_none=True)
        d_loss_rl = loss_rl.d_loss(critic_rl(real_x), critic_rl(fake_d)) + penalty_rl(
            critic_rl, real_x, fake_d
        )
        d_loss_rl.backward()
        opt_d_rl.step()

        for p in (*critic_anchor.parameters(), *critic_rl.parameters()):
            p.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)
        z_g, ids_g = prior.sample(bsz, generator=rng)
        fake_g = gen(z_g)
        with torch.no_grad():
            rs_a = critic_anchor(real_x)
            rs_rl = critic_rl(real_x)
        g_adv = loss_anchor.g_loss(critic_anchor(fake_g), rs_a) + 0.5 * loss_rl.g_loss(critic_rl(fake_g), rs_rl)
        p_loss = prior_reg(prior.z[ids_g])
        g_loss = g_adv + p_loss
        opt_g.set_sampled_rows(prior.z, ids_g)
        constraint_geometry_backward(g_loss, opt_g, (g_adv, p_loss))
        opt_g.step()
        opt_g.clear_sampled_rows()

        assert torch.isfinite(d_loss_a) and torch.isfinite(d_loss_rl) and torch.isfinite(g_loss)
        """
    )
    run_probe = subprocess.run(
        [str(python_exe), "-c", probe_script, str(ROOT), expected_version],
        check=False,
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert run_probe.returncode == 0, run_probe.stdout + run_probe.stderr

    # Verify the installed console script entrypoint works cleanly from outside the checkout.
    doctor_bin = python_exe.parent / ("particlegan-doctor.exe" if os.name == "nt" else "particlegan-doctor")
    assert doctor_bin.is_file()
    cli = subprocess.run(
        [
            str(doctor_bin),
            "--json",
            "--strict",
            "--expected-root",
            str(ROOT),
            "--require-recipe",
            "unified_v22",
            "--min-version",
            expected_version,
        ],
        check=False,
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cli.returncode == 0, cli.stdout + cli.stderr
    payload = json.loads(cli.stdout)
    assert payload["ok"] is True
    assert payload["errors"] == []
    assert payload["warnings"] == []
    assert payload["default_recipe"] == "unified_v22"
    assert payload["required_recipe_ok"] is True
    assert payload["downstream_apis_ok"] is True
    assert Path(payload["import_root"]).resolve() == ROOT.resolve()


def test_isolated_editable_install_detects_shadow_wheel_and_pythonpath_collisions(tmp_path):
    venv_dir = tmp_path / "venv"
    python_exe, venv_site = _create_isolated_offline_venv(venv_dir)
    env = _clean_env()

    install = subprocess.run(
        [str(python_exe), "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", str(ROOT)],
        check=False,
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert install.returncode == 0, install.stdout + install.stderr

    # Scenario A: A stale older checkout on PYTHONPATH shadows the editable install.
    shadow_root = tmp_path / "stale_checkout"
    shadow_pkg = shadow_root / "particlegan"
    shadow_pkg.mkdir(parents=True)
    (shadow_root / "pyproject.toml").write_text(
        '[project]\nname = "particlegan"\nversion = "0.19.0"\n',
        encoding="utf-8",
    )
    (shadow_pkg / "__init__.py").write_text(
        'DEFAULT_RECIPE = "unified_v21"\n'
        'def get_recipe(name="unified_v21", **kwargs):\n'
        '    if name == "unified_v22":\n'
        '        raise KeyError("unified_v22 not present in 0.19.0")\n'
        '    return object()\n',
        encoding="utf-8",
    )
    shutil.copy2(ROOT / "particlegan" / "install_hygiene.py", shadow_pkg / "install_hygiene.py")

    doctor_bin = python_exe.parent / ("particlegan-doctor.exe" if os.name == "nt" else "particlegan-doctor")
    shadow_run = subprocess.run(
        [str(doctor_bin), "--json", "--expected-root", str(ROOT), "--require-recipe", "unified_v22"],
        check=False,
        cwd=str(tmp_path),
        env=_clean_env({"PYTHONPATH": str(shadow_root)}),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert shadow_run.returncode == 1
    shadow_payload = json.loads(shadow_run.stdout)
    error_codes = {e["code"] for e in shadow_payload["errors"]}
    assert "shadow_import_collision" in error_codes
    assert "editable_target_mismatch" in error_codes
    assert "expected_root_mismatch" in error_codes
    assert "missing_required_recipe" in error_codes
    assert "stale_distribution_metadata" in error_codes

    # Scenario B: A stale non-editable copy inside site-packages/particlegan shadows PEP 660 _EditableFinder.
    stale_site_pkg = venv_site / "particlegan"
    stale_site_pkg.mkdir()
    (stale_site_pkg / "__init__.py").write_text(
        'DEFAULT_RECIPE = "unified_v21"\n'
        'def get_recipe(name="unified_v21", **kwargs):\n'
        '    raise KeyError("stale site-packages wheel")\n',
        encoding="utf-8",
    )
    shutil.copy2(ROOT / "particlegan" / "install_hygiene.py", stale_site_pkg / "install_hygiene.py")

    wheel_shadow_run = subprocess.run(
        [str(doctor_bin), "--json", "--expected-root", str(ROOT), "--require-recipe", "unified_v22"],
        check=False,
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert wheel_shadow_run.returncode == 1
    wheel_payload = json.loads(wheel_shadow_run.stdout)
    wheel_codes = {e["code"] for e in wheel_payload["errors"]}
    assert "shadow_import_collision" in wheel_codes
    assert "editable_target_mismatch" in wheel_codes
    collision_finding = next(e for e in wheel_payload["errors"] if e["code"] == "shadow_import_collision")
    assert collision_finding["details"]["shadowed_editable_finder"] is True


def test_hygiene_helper_detects_rogue_style_duplicate_finders_and_stale_metadata(tmp_path):
    """Reproduce the exact rogue/.venv failure mode: two editable finders + two dists + stale version."""
    fake_finder_mod_1 = SimpleNamespace(
        __file__=str(tmp_path / "venv_finder.py"),
        MAPPING={"particlegan": str(ROOT / "particlegan")},
    )
    fake_finder_mod_2 = SimpleNamespace(
        __file__=str(tmp_path / "base_uv_finder.py"),
        MAPPING={"particlegan": str(ROOT / "particlegan")},
    )

    class _Finder1:
        __module__ = "__editable___particlegan_0_19_0_finder"

    class _Finder2:
        __module__ = "__editable___particlegan_0_18_1_finder"

    dists = [
        DistributionInfo(
            name="particlegan",
            version="0.19.0",
            metadata_path=str(tmp_path / "venv/site-packages/particlegan-0.19.0.dist-info"),
            editable=True,
            direct_url=f"file://{ROOT}",
            editable_root=str(ROOT),
        ),
        DistributionInfo(
            name="particlegan",
            version="0.18.1",
            metadata_path=str(tmp_path / "base_uv/site-packages/particlegan-0.18.1.dist-info"),
            editable=True,
            direct_url=f"file://{ROOT}",
            editable_root=str(ROOT),
        ),
    ]

    report = inspect_particlegan_environment(
        expected_root=ROOT,
        required_recipe="unified_v22",
        min_version="0.20.1",
        sys_path=[str(tmp_path)],
        meta_path=[_Finder1, _Finder2],
        modules={
            _Finder1.__module__: fake_finder_mod_1,
            _Finder2.__module__: fake_finder_mod_2,
        },
        environ={},
        cwd=tmp_path,
        distributions=dists,
    )
    assert not report.ok
    codes = {f.code for f in report.errors}
    assert "multiple_distributions" in codes
    assert "duplicate_editable_finders" in codes
    assert "stale_distribution_metadata" in codes
    assert "version_below_minimum" in codes
    rendered = format_report(report)
    assert "FAIL" in rendered
    assert "pip uninstall -y particlegan" in rendered


def test_assert_clean_install_fails_closed_on_wrong_expected_root(tmp_path):
    wrong_root = tmp_path / "some_other_checkout"
    wrong_root.mkdir()
    with pytest.raises(InstallHygieneError) as exc_info:
        assert_clean_install(expected_root=wrong_root, required_recipe="unified_v22")
    assert any(f.code == "expected_root_mismatch" for f in exc_info.value.report.errors)


def test_hygiene_helper_detects_split_brain_submodule(tmp_path):
    """Detect when particlegan resolves to one tree while _unified_v22 resolves outside it."""
    fake_root = tmp_path / "other_checkout"
    fake_pkg = fake_root / "particlegan"
    fake_pkg.mkdir(parents=True)
    fake_init = fake_pkg / "__init__.py"
    fake_init.write_text("# stub\n", encoding="utf-8")

    import particlegan as real_pg

    fake_pg = SimpleNamespace(
        __file__=str(fake_init),
        DEFAULT_RECIPE=real_pg.DEFAULT_RECIPE,
        get_recipe=real_pg.get_recipe,
        **{
            sym: getattr(real_pg, sym)
            for sym in (
                "GANTrainer",
                "ParticlePrior",
                "Recipe",
                "UnifiedV22CriticAdam",
                "UnifiedV22CriticPenalty",
                "UnifiedV22GANLoss",
                "UnifiedV22Optimizer",
                "UnifiedV22PriorRegularizer",
                "bind_formulation_records",
                "bind_unified_v22_record",
                "get_recipe_fields",
            )
        },
    )
    report = inspect_particlegan_environment(
        required_recipe="unified_v22",
        sys_path=[str(fake_root)],
        meta_path=[],
        modules={},
        environ={},
        cwd=tmp_path,
        distributions=[],
        particlegan_module=fake_pg,
    )
    assert not report.ok
    assert not report.downstream_apis_ok
    assert any(f.code == "split_brain_submodule" for f in report.errors)


def test_strict_mode_reports_fail_on_warning_only_reports_and_cli(tmp_path):
    """Warning-only reports must emit FAIL / ok=false consistently under strict=True."""
    expected_version = _pyproject()["project"]["version"]
    report = inspect_particlegan_environment(
        expected_root=ROOT,
        required_recipe="unified_v22",
        min_version=expected_version,
        sys_path=[str(ROOT)],
        meta_path=[],
        modules={},
        environ={"PYTHONPATH": str(ROOT)},
        cwd=tmp_path,
        distributions=[
            DistributionInfo(
                name="particlegan",
                version=expected_version,
                metadata_path=str(tmp_path / f"venv/site-packages/particlegan-{expected_version}.dist-info"),
                editable=True,
                direct_url=f"file://{ROOT}",
                editable_root=str(ROOT),
            )
        ],
    )
    assert not report.errors
    assert any(w.code == "manual_pythonpath_override" for w in report.warnings)

    # Non-strict treats warning-only report as OK; strict flips status and JSON ok to FAIL/False.
    assert report.ok is True
    assert report.is_ok(strict=False) is True
    assert report.is_ok(strict=True) is False
    assert report.to_dict(strict=False)["ok"] is True
    assert report.to_dict(strict=True)["ok"] is False
    assert format_report(report, strict=False).startswith("ParticleGAN install hygiene: OK")
    assert format_report(report, strict=True).startswith("ParticleGAN install hygiene: FAIL")

    # Test both entry points outside the host interpreter. An isolated pip build
    # can leave particlegan.egg-info in ROOT alongside the installed .dist-info.
    venv_dir = tmp_path / "venv"
    python_exe, _ = _create_isolated_offline_venv(venv_dir)
    install = subprocess.run(
        [str(python_exe), "-m", "pip", "install", "--no-build-isolation", "--no-deps", "-e", str(ROOT)],
        check=False,
        cwd=str(tmp_path),
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert install.returncode == 0, install.stdout + install.stderr

    doctor_bin = python_exe.parent / ("particlegan-doctor.exe" if os.name == "nt" else "particlegan-doctor")
    # Expose the same package on PYTHONPATH without also exposing checkout
    # metadata. A second distribution is an error, even in non-strict mode.
    override = tmp_path / "override"
    override.mkdir()
    (override / "particlegan").symlink_to(ROOT / "particlegan", target_is_directory=True)
    warn_env = _clean_env({"PYTHONPATH": str(override)})

    probe = textwrap.dedent(
        """
        import sys
        from particlegan.install_hygiene import InstallHygieneError, assert_clean_install

        options = dict(expected_root=sys.argv[1], required_recipe="unified_v22", min_version=sys.argv[2])
        report = assert_clean_install(**options)
        assert [w.code for w in report.warnings] == ["manual_pythonpath_override"]
        try:
            assert_clean_install(**options, strict=True)
        except InstallHygieneError as exc:
            assert not exc.report.errors
            assert exc.report.warnings == report.warnings
            assert str(exc).startswith("ParticleGAN install hygiene: FAIL")
        else:
            raise AssertionError("strict mode accepted a manual PYTHONPATH override")
        """
    )
    result = subprocess.run(
        [str(python_exe), "-c", probe, str(ROOT), expected_version],
        check=False,
        cwd=tmp_path,
        env=warn_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    strict_json = subprocess.run(
        [str(doctor_bin), "--strict", "--json", "--expected-root", str(ROOT), "--require-recipe", "unified_v22"],
        check=False,
        cwd=str(tmp_path),
        env=warn_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert strict_json.returncode == 1
    payload = json.loads(strict_json.stdout)
    assert payload["ok"] is False
    assert payload["errors"] == []
    assert [w["code"] for w in payload["warnings"]] == ["manual_pythonpath_override"]
    assert len(payload["distributions"]) == 1
    assert payload["distributions"][0]["editable"] is True

    strict_text = subprocess.run(
        [str(doctor_bin), "--strict", "--expected-root", str(ROOT), "--require-recipe", "unified_v22"],
        check=False,
        cwd=str(tmp_path),
        env=warn_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert strict_text.returncode == 1
    assert strict_text.stdout.startswith("ParticleGAN install hygiene: FAIL")


