"""Scaffold verification tests for isolated ``unified_v16`` package and bit-exact parity with ``unified_v15``."""
from __future__ import annotations

import ast
import copy
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

import particlegan as pg
from experiments.forge import adapters, clockfree, planning, techniques, views
from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator
from particlegan import (
    DEFAULT_RECIPE,
    GANTrainer,
    MoGParticlePrior,
    UnifiedV16CondFiberBank,
    get_recipe,
    get_recipe_fields,
    init,
    unwrap_prior,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_trainer(recipe_name: str, *, seed: int = 0, z_dim: int = 2, num_particles: int = 32, total_steps: int = 100) -> GANTrainer:
    gen = SimpleMLPGenerator(z_dim=z_dim, hidden_dim=32, n_hidden=2, out_dim=2)
    disc = SimpleMLPDiscriminator(in_dim=2, hidden_dim=32, n_hidden=2, fourier=2)
    prior = MoGParticlePrior(num_particles=num_particles, z_dim=z_dim, sigma=0.05)
    init.deterministic_orthogonal_(gen, seed=seed)
    init.deterministic_orthogonal_(disc, seed=seed + 1)
    init.deterministic_orthogonal_(prior, seed=seed + 2)
    recipe = get_recipe(recipe_name).replace(
        z_dim=z_dim,
        num_particles=num_particles,
        prior_kind="mog",
        total_steps=total_steps,
    )
    return GANTrainer(recipe, gen, disc, prior=prior, seed=seed)


def _assert_state_equal(a: dict, b: dict, path: str = "") -> None:
    assert set(a.keys()) == set(b.keys()), f"key mismatch at {path}: {set(a)} != {set(b)}"
    for key in a:
        va, vb = a[key], b[key]
        sub = f"{path}.{key}" if path else str(key)
        if isinstance(va, torch.Tensor):
            assert isinstance(vb, torch.Tensor), f"type mismatch at {sub}"
            assert va.dtype == vb.dtype and va.shape == vb.shape, f"meta mismatch at {sub}"
            assert torch.equal(va, vb), f"tensor mismatch at {sub}: max_diff={(va - vb).abs().max().item()}"
        elif isinstance(va, dict):
            assert isinstance(vb, dict), f"type mismatch at {sub}"
            _assert_state_equal(va, vb, sub)
        elif isinstance(va, list):
            assert isinstance(vb, list) and len(va) == len(vb), f"list mismatch at {sub}"
            for i, (xa, xb) in enumerate(zip(va, vb)):
                if isinstance(xa, torch.Tensor):
                    assert torch.equal(xa, xb), f"list tensor mismatch at {sub}[{i}]"
                elif isinstance(xa, dict):
                    _assert_state_equal(xa, xb, f"{sub}[{i}]")
                else:
                    assert xa == xb, f"list item mismatch at {sub}[{i}]: {xa!r} != {xb!r}"
        else:
            assert va == vb, f"value mismatch at {sub}: {va!r} != {vb!r}"


def test_unified_v16_preset_idea_and_exports():
    assert DEFAULT_RECIPE == "axiom"
    assert get_recipe_fields("unified_v16") == asdict(get_recipe("unified_v16"))

    idea = json.loads((REPO_ROOT / "configs/forge/ideas/unified-v16.json").read_text())
    assert idea["schema_version"] == 3
    assert idea["id"] == "unified-v16"
    assert idea["parent"] == "unified-v15"
    assert idea["trainer_family"] == "unified"

    actual = json.loads(json.dumps(asdict(get_recipe("unified_v16"))))
    for field, value in idea["recipe_overrides"].items():
        if field != "name":
            assert actual[field] == value, f"recipe field mismatch on {field}"

    assert actual["optimizer_family"] == "unified_v16_equil"
    assert actual["critic_formulation"] == "unified_v16"
    assert actual["prior_regularizer"] == "unified_v16"
    assert actual["rhbi_self_coupling"] == "feydy_atomic_v16"

    for export_name in (
        "UnifiedV16CondFiberBank",
        "UnifiedV16CouplingLoss",
        "UnifiedV16CriticAdam",
        "UnifiedV16CriticPenalty",
        "UnifiedV16GANLoss",
        "UnifiedV16Optimizer",
        "UnifiedV16PriorRegularizer",
        "UnifiedV16StepRecord",
        "bind_unified_v16_record",
        "record_unified_v16_generator_probe",
    ):
        assert hasattr(pg, export_name), f"missing top-level export {export_name}"


def test_unified_v16_drops_caller_ema_critic():
    gen = SimpleMLPGenerator(z_dim=2, hidden_dim=16, n_hidden=1, out_dim=2)
    disc = SimpleMLPDiscriminator(in_dim=2, hidden_dim=16, n_hidden=1, fourier=2)
    prior = MoGParticlePrior(num_particles=16, z_dim=2, sigma=0.05)

    for opt_family in ("unified_v16_equil", "formulation", "adam"):
        recipe = get_recipe("unified_v16").replace(
            z_dim=2,
            num_particles=16,
            optimizer_family=opt_family,
            optimizer_smoothing=(0.0 if opt_family in ("formulation", "adam") else 0.0061),
            constraint_geometry_mode=("none" if opt_family in ("formulation", "adam") else "direction_blend"),
        )
        _, opt_d = recipe.make_optimizers(gen, disc, prior, ema_critic=copy.deepcopy(disc))
        assert opt_d.ema_critic is None, f"ema_critic was retained for optimizer_family={opt_family}"
        assert "ema" not in opt_d.state_dict()
        assert isinstance(opt_d.record.cond_fiber_bank, UnifiedV16CondFiberBank)


def test_unified_v16_step_checkpoint_resume_and_bit_exact_parity_with_v15():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    t15 = _make_trainer("unified_v15", seed=0)
    t16 = _make_trainer("unified_v16", seed=0)

    gen_rng = torch.Generator().manual_seed(12345)
    batches = [torch.randn(32, 2, generator=gen_rng) for _ in range(6)]

    # 1. Run 3 steps and verify bit-exact parity between unified_v15 and unified_v16
    for step_idx in range(3):
        out15 = t15.step(batches[step_idx], collect_stats=True)
        out16 = t16.step(batches[step_idx], collect_stats=True)
        assert set(out15.keys()) == set(out16.keys())
        for key in out15:
            if key == "penalty_stats":
                continue
            v15, v16 = out15[key], out16[key]
            if isinstance(v15, torch.Tensor):
                assert torch.equal(v15, v16), f"step {step_idx + 1} mismatch on {key}: {v15} != {v16}"
            else:
                assert v15 == v16, f"step {step_idx + 1} mismatch on {key}: {v15!r} != {v16!r}"

    for (n15, p15), (n16, p16) in zip(t15.G.named_parameters(), t16.G.named_parameters()):
        assert n15 == n16 and torch.equal(p15, p16), f"G param mismatch on {n15}"
    for (n15, p15), (n16, p16) in zip(t15.D.named_parameters(), t16.D.named_parameters()):
        assert n15 == n16 and torch.equal(p15, p16), f"D param mismatch on {n15}"
    assert torch.equal(unwrap_prior(t15.prior).z, unwrap_prior(t16.prior).z), "prior table mismatch"

    # 2. Checkpoint unified_v16 at step 3, resume into a fresh trainer, run 3 more steps, compare bit-exact
    ckpt = copy.deepcopy(t16.state_dict())
    t16_resumed = _make_trainer("unified_v16", seed=99)
    t16_resumed.load_state_dict(ckpt)

    for step_idx in range(3, 6):
        out15 = t15.step(batches[step_idx], collect_stats=True)
        out16 = t16.step(batches[step_idx], collect_stats=True)
        out16_r = t16_resumed.step(batches[step_idx], collect_stats=True)
        for key in out15:
            if key == "penalty_stats":
                continue
            v15, v16, v16r = out15[key], out16[key], out16_r[key]
            if isinstance(v15, torch.Tensor):
                assert torch.equal(v16, v15), f"step {step_idx + 1} v16 vs v15 mismatch on {key}"
                assert torch.equal(v16, v16r), f"step {step_idx + 1} resumed mismatch on {key}"
            else:
                assert v16 == v15, f"step {step_idx + 1} v16 vs v15 mismatch on {key}"
                assert v16 == v16r, f"step {step_idx + 1} resumed mismatch on {key}"

    _assert_state_equal(t16.G.state_dict(), t16_resumed.G.state_dict(), "G")
    _assert_state_equal(t16.D.state_dict(), t16_resumed.D.state_dict(), "D")
    _assert_state_equal(t16.prior.state_dict(), t16_resumed.prior.state_dict(), "prior")
    _assert_state_equal(t16.opt_g.state_dict(), t16_resumed.opt_g.state_dict(), "opt_g")
    _assert_state_equal(t16.opt_d.state_dict(), t16_resumed.opt_d.state_dict(), "opt_d")
    assert torch.equal(unwrap_prior(t15.prior).z, unwrap_prior(t16.prior).z)


def test_unified_v16_conv2d_and_isolated_bank_paths():
    torch.use_deterministic_algorithms(True)
    gen = nn.Sequential(nn.Linear(4, 16), nn.Unflatten(1, (1, 4, 4)), nn.Conv2d(1, 2, 3, padding=1))
    disc = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1), nn.SiLU(), nn.Flatten(), nn.Linear(64, 1))
    prior = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(gen, seed=0)
    init.deterministic_orthogonal_(disc, seed=1)
    init.deterministic_orthogonal_(prior, seed=2)
    recipe = get_recipe("unified_v16").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    trainer = GANTrainer(recipe, gen, disc, prior=prior, seed=0)
    x = torch.randn(8, 2, 4, 4, generator=torch.Generator().manual_seed(7))
    stats = trainer.step(x, collect_stats=True)
    for k in ("loss_d", "loss_g", "penalty"):
        val = stats[k]
        assert torch.isfinite(val).all() if isinstance(val, torch.Tensor) else torch.isfinite(torch.tensor(val))
    assert isinstance(trainer.opt_d.record.cond_fiber_bank, UnifiedV16CondFiberBank)


def test_unified_v16_no_forbidden_primitives_and_forge_wiring():
    forbidden_attrs = {"svd", "svdvals", "eigh", "eigvalsh", "pinv"}
    v16_dir = REPO_ROOT / "particlegan/_unified_v16"
    py_files = sorted(v16_dir.glob("*.py"))
    assert {p.name for p in py_files} >= {
        "__init__.py",
        "atomic.py",
        "bank.py",
        "charts.py",
        "critic.py",
        "fibers.py",
        "loss.py",
        "obs_metric.py",
        "optimizer.py",
        "penalty.py",
        "prior.py",
    }
    for path in py_files:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert node.func.attr not in forbidden_attrs, f"forbidden {node.func.attr} in {path.name}:{node.lineno}"
                if node.func.attr == "grad" and isinstance(node.func.value, ast.Attribute):
                    assert node.func.value.attr != "autograd", f"forbidden autograd.grad in {path.name}:{node.lineno}"

    # Forge wiring: idea load, technique signature, clockfree source audit, cap_* preflight, and forge validate
    idea = planning.load_idea(REPO_ROOT, "unified-v16")
    recipe = get_recipe("unified_v16")
    sig = techniques.technique_signature(recipe)
    assert sig["mechanisms"]["unified_v16_equil_optimizer"] is True
    assert sig["mechanisms"]["unified_v16_pullback"] is True

    audit = clockfree.source_audit(asdict(recipe), {})
    for name in ("atomic.py", "bank.py", "charts.py", "critic.py", "fibers.py", "loss.py", "optimizer.py", "penalty.py", "prior.py"):
        assert f"particlegan/_unified_v16/{name}" in audit["source_sha256"]

    tasks = views.load_tasks(REPO_ROOT)
    for tid in (
        "cap_curved_normal_dissipation",
        "cap_temporal_shock_and_cold_wakeup",
        "cap_pure_adversarial_rotation",
        "fl_law1_highd_rank_d32_v2",
        "fl_law2_deriv_smooth_vit",
    ):
        assert adapters.adapter_preflight(tasks[tid], idea, root=REPO_ROOT) == [], f"preflight blocked on {tid}"

    proc = subprocess.run(
        [sys.executable, "-m", "experiments.forge", "validate"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"forge validate failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
