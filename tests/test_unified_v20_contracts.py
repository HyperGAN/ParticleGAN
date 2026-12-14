"""CPU-only contract, invariant, continuation, clockfree, DCGAN opt-state, and Pillar A tests for ``unified_v20``."""
from __future__ import annotations

import ast
import copy
from dataclasses import asdict
import gc
import inspect
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from typing import Any, Optional
import weakref

import torch
from torch import nn

import particlegan as pg
import particlegan._unified_v19.loss as l19
import particlegan._unified_v19.prior as p19
import particlegan._unified_v20.critic as c20
import particlegan._unified_v20.loss as l20
import particlegan._unified_v20.prior as p20
from particlegan._unified_v20.obs_metric import (
    extract_masked_or_complete_pair,
    is_singular_local_manifold_batch,
    local_manifold_det_ratio,
    singular_submanifold_normal_bi_loss,
)
from experiments.forge import adapters, clockfree, planning, techniques, views
from experiments.forge.scaling_benchmark import DCGANCritic, DCGANGenerator
from experiments.law4_optimizer_profiler import _state_bytes_for_optimizer
from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator
from particlegan import (
    GANTrainer,
    MoGParticlePrior,
    UnifiedV19CondFiberBank,
    UnifiedV20CondFiberBank,
    UnifiedV20Optimizer,
    UnifiedV20StepRecord,
    get_recipe,
    get_recipe_fields,
    init,
    learning_rate_scales,
)
from particlegan._unified_v20.critic import _etc_splitmix_randn

REPO_ROOT = Path(__file__).resolve().parents[1]
_DCGAN_R256_D_PARAMS = 11_156_480


def _make_mlp_trainer(
    recipe_name: str,
    *,
    seed: int = 0,
    z_dim: int = 2,
    num_particles: int = 32,
    total_steps: int = 100,
) -> GANTrainer:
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
        training_precision="float32",
        total_steps=total_steps,
    )
    return GANTrainer(recipe, gen, disc, prior=prior, seed=seed)


def _assert_state_equal(a: dict[str, Any], b: dict[str, Any], path: str = "") -> None:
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


def measure_synthetic_dcgan_opt_state_bytes(
    recipe_name: str = "unified_v20",
    *,
    mode: str = "trainer",
    steps: int = 16,
    image_size: int = 32,
    latent_dim: int = 16,
    base_channels: int = 16,
    max_channels: int = 64,
    batch_size: int = 8,
    seed: int = 0,
    optimizer_options: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Measure CPU DCGAN Conv2d discriminator & generator optimizer tensor state bytes."""
    if mode not in ("trainer", "bounce"):
        raise ValueError(f"unsupported mode {mode!r}; expected 'trainer' or 'bounce'")

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    gen = DCGANGenerator(image_size, latent_dim, base_channels, max_channels)
    disc = DCGANCritic(image_size, base_channels, max_channels)
    prior = MoGParticlePrior(num_particles=32, z_dim=latent_dim, sigma=0.05)
    init.deterministic_orthogonal_(gen, seed=seed)
    init.deterministic_orthogonal_(disc, seed=seed + 1)
    init.deterministic_orthogonal_(prior, seed=seed + 2)
    recipe = get_recipe(recipe_name).replace(
        z_dim=latent_dim,
        num_particles=32,
        prior_kind="mog",
        training_precision="float32",
        total_steps=max(100, steps + 10),
    )

    data_rng = torch.Generator().manual_seed(42 + seed)
    real = torch.empty(batch_size, 3, image_size, image_size).uniform_(-1.0, 1.0, generator=data_rng)
    min_ema_flip_cos = 1.0
    min_critic_flip_gain = 1.0

    if mode == "trainer":
        trainer = GANTrainer(
            recipe,
            gen,
            disc,
            prior=prior,
            seed=seed,
            optimizer_options=optimizer_options,
        )
        opt_g, opt_d = trainer.opt_g, trainer.opt_d
        for _ in range(steps):
            trainer.step(real)
            if hasattr(opt_d, "_ema_flip_cos"):
                min_ema_flip_cos = min(min_ema_flip_cos, float(opt_d._ema_flip_cos))
            if hasattr(opt_d, "_critic_flip_gain"):
                min_critic_flip_gain = min(min_critic_flip_gain, float(opt_d._critic_flip_gain))
    else:
        opt_g, opt_d = recipe.make_optimizers(gen, disc, prior, **(optimizer_options or {}))
        rec = getattr(opt_d, "record", None)
        if rec is not None:
            rec.ema_push_res = 0.15
            rec.ema_margin = 0.40
            rec.margin_initialized = True
        for t in range(steps):
            opt_d.zero_grad()
            loss = (1.0 if (t % 2 == 0) else -1.0) * disc(real).mean()
            loss.backward()
            opt_d.step()
            if hasattr(opt_d, "_ema_flip_cos"):
                min_ema_flip_cos = min(min_ema_flip_cos, float(opt_d._ema_flip_cos))
            if hasattr(opt_d, "_critic_flip_gain"):
                min_critic_flip_gain = min(min_critic_flip_gain, float(opt_d._critic_flip_gain))

    d_info = _state_bytes_for_optimizer(opt_d)
    g_info = _state_bytes_for_optimizer(opt_g)
    projected_r256_d_bytes = int(round(d_info["state_bytes_per_param"] * _DCGAN_R256_D_PARAMS))
    total_params = max(1, int(d_info["param_count"] + g_info["param_count"]))
    total_bytes = int(d_info["total_state_bytes"] + g_info["total_state_bytes"])
    return {
        "recipe": recipe_name,
        "mode": mode,
        "steps": steps,
        "d_param_count": int(d_info["param_count"]),
        "g_param_count": int(g_info["param_count"]),
        "d_state_tensor_bytes": int(d_info["state_tensor_bytes"]),
        "d_state_scalar_tensor_bytes": int(d_info["state_scalar_tensor_bytes"]),
        "d_total_state_bytes": int(d_info["total_state_bytes"]),
        "d_bytes_per_param": float(d_info["state_bytes_per_param"]),
        "g_bytes_per_param": float(g_info["state_bytes_per_param"]),
        "total_bytes_per_param": float(total_bytes) / float(total_params),
        "d_per_key_bytes": dict(d_info["per_key_bytes"]),
        "projected_dcgan_r256_d_bytes": projected_r256_d_bytes,
        "projected_dcgan_r256_d_mb": float(projected_r256_d_bytes) / float(1024 * 1024),
        "g_total_state_bytes": int(g_info["total_state_bytes"]),
        "total_state_bytes": total_bytes,
        "min_ema_flip_cos": float(min_ema_flip_cos),
        "min_critic_flip_gain": float(min_critic_flip_gain),
    }


def test_unified_v20_recipe_resolution_public_api_and_forge_wiring():
    assert pg.DEFAULT_RECIPE == "unified_v20"
    recipe = get_recipe("unified_v20")
    assert get_recipe_fields("unified_v20") == asdict(recipe)

    idea_path = REPO_ROOT / "configs/forge/ideas/unified-v20.json"
    idea = json.loads(idea_path.read_text())
    assert idea["schema_version"] == 3
    assert idea["id"] == "unified-v20"
    assert idea["parent"] == "unified-v19"
    assert idea["trainer_family"] == "unified"

    actual = json.loads(json.dumps(asdict(recipe)))
    for field, value in idea["recipe_overrides"].items():
        if field != "name":
            assert actual[field] == value, f"recipe field mismatch on {field}: {actual[field]!r} != {value!r}"

    assert actual["optimizer_family"] == "unified_v20_equil"
    assert actual["critic_formulation"] == "unified_v20"
    assert actual["prior_regularizer"] == "unified_v20"
    assert actual["rhbi_self_coupling"] == "feydy_atomic_v20"

    # Strictly constant LR contract
    assert actual["lr_floor"] == 1.0
    assert actual["network_lr_floor"] == 1.0
    r_sched = recipe.replace(total_steps=1000)
    for step in (0, 1, 500, 999, 1000):
        net_s, prior_s = learning_rate_scales(step, r_sched)
        assert math.isclose(net_s, 1.0, abs_tol=1e-12)
        assert math.isclose(prior_s, 1.0, abs_tol=1e-12)

    for export_name in (
        "UnifiedV20CondFiberBank",
        "UnifiedV20CouplingLoss",
        "UnifiedV20CriticAdam",
        "UnifiedV20CriticPenalty",
        "UnifiedV20GANLoss",
        "UnifiedV20Optimizer",
        "UnifiedV20PriorRegularizer",
        "UnifiedV20StepRecord",
        "bind_unified_v20_record",
        "record_unified_v20_generator_probe",
    ):
        assert hasattr(pg, export_name), f"missing top-level export {export_name}"

    # Public API construction drops caller ema_critic and binds UnifiedV20CondFiberBank
    gen = SimpleMLPGenerator(z_dim=2, hidden_dim=16, n_hidden=1, out_dim=2)
    disc = SimpleMLPDiscriminator(in_dim=2, hidden_dim=16, n_hidden=1, fourier=2)
    prior = MoGParticlePrior(num_particles=16, z_dim=2, sigma=0.05)
    for opt_family in ("unified_v20_equil", "formulation", "adam"):
        r_opt = recipe.replace(
            z_dim=2,
            num_particles=16,
            optimizer_family=opt_family,
            optimizer_smoothing=(0.0 if opt_family in ("formulation", "adam") else 0.0061),
            constraint_geometry_mode=("none" if opt_family in ("formulation", "adam") else "direction_blend"),
        )
        _, opt_d = r_opt.make_optimizers(gen, disc, prior, ema_critic=copy.deepcopy(disc))
        assert opt_d.ema_critic is None
        assert "ema" not in opt_d.state_dict()
        assert isinstance(opt_d.record.cond_fiber_bank, UnifiedV20CondFiberBank)

    # Strict schema isolation: v20 rejects v19 packets across ALL 4 stateful components (record, opt, prior, bank)
    t19 = _make_mlp_trainer("unified_v19", seed=0)
    t20 = _make_mlp_trainer("unified_v20", seed=0)
    for label, fn in (
        ("record", lambda: t20.opt_d.record.load_state_dict(t19.opt_d.record.state_dict())),
        ("opt_d", lambda: t20.opt_d.load_state_dict(t19.opt_d.state_dict())),
        ("opt_g", lambda: t20.opt_g.load_state_dict(t19.opt_g.state_dict())),
        ("prior_reg", lambda: t20.prior_regularizer.load_state_dict(t19.prior_regularizer.state_dict())),
        ("bank", lambda: UnifiedV20CondFiberBank().load_packet(UnifiedV19CondFiberBank().to_packet())),
    ):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError(f"unified_v20 {label} must reject unified_v19 checkpoint packet")

    rec = UnifiedV20StepRecord()
    valid = rec.state_dict()
    assert valid["formulation"] == "unified_v20"
    assert "etc_phase" in valid["unified_v20"]
    for bad_key, bad_vals in (
        ("etc_phase", (-0.1, 1.0, float("nan"), float("inf"), True)),
        ("ema_rt", (-1.1, 1.1, float("nan"), float("inf"), True)),
        ("p_mem", (-0.1, 1.1, float("nan"), float("inf"), True)),
    ):
        for bad_val in bad_vals:
            tampered = copy.deepcopy(valid)
            tampered["unified_v20"][bad_key] = bad_val
            try:
                rec.load_state_dict(tampered)
            except ValueError:
                pass
            else:
                raise AssertionError(f"UnifiedV20StepRecord must reject {bad_key}={bad_val!r}")

    # Forge wiring: techniques, clockfree source_audit (every _unified_v20/*.py file), and adapter preflight
    loaded_idea = planning.load_idea(REPO_ROOT, "unified-v20")
    sig = techniques.technique_signature(recipe)
    assert sig["mechanisms"]["unified_v20_equil_optimizer"] is True
    assert sig["mechanisms"]["unified_v20_pullback"] is True

    audit = clockfree.source_audit(asdict(recipe), {})
    assert audit["unexplained_clock_dependencies"] == []
    for name in (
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
    ):
        assert f"particlegan/_unified_v20/{name}" in audit["source_sha256"]

    tasks = views.load_tasks(REPO_ROOT)
    for tid in (
        "cap_finite_sample_critic_memorization",
        "cap_temporal_shock_and_cold_wakeup",
        "global_minima_algebraic_net",
        "global_minima_lp_polytope",
        "fl_law1_chart_smooth_and_atomic",
        "fl_law2_deriv_gn_vit_sprites_v3",
    ):
        assert adapters.adapter_preflight(tasks[tid], loaded_idea, root=REPO_ROOT) == [], f"preflight blocked on {tid}"


def test_unified_v20_zero_forbidden_primitives_static_and_runtime(monkeypatch):
    forbidden_attrs = {"svd", "svdvals", "eigh", "eigvalsh", "pinv", "pinverse"}
    v20_dir = REPO_ROOT / "particlegan/_unified_v20"
    py_files = sorted(v20_dir.glob("*.py"))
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

    def _forbid(name: str):
        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError(f"forbidden runtime primitive called: {name}")

        return _boom

    monkeypatch.setattr(torch.autograd, "grad", _forbid("torch.autograd.grad"))
    for attr in ("svd", "svdvals", "eigh", "eigvalsh", "pinv"):
        monkeypatch.setattr(torch.linalg, attr, _forbid(f"torch.linalg.{attr}"))
    for attr in ("svd", "pinverse"):
        if hasattr(torch, attr):
            monkeypatch.setattr(torch, attr, _forbid(f"torch.{attr}"))

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    tr_mlp = _make_mlp_trainer("unified_v20", seed=0)
    rng = torch.Generator().manual_seed(77)
    for _ in range(3):
        tr_mlp.step(torch.randn(32, 2, generator=rng))

    gen = DCGANGenerator(32, 16, 16, 64)
    disc = nn.Sequential(
        nn.Conv2d(3, 64, 4, stride=2, padding=1),
        nn.SiLU(),
        nn.Conv2d(64, 128, 4, stride=2, padding=1),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 1),
    )
    prior = MoGParticlePrior(num_particles=16, z_dim=16, sigma=0.05)
    init.deterministic_orthogonal_(gen, seed=0)
    init.deterministic_orthogonal_(disc, seed=1)
    init.deterministic_orthogonal_(prior, seed=2)
    recipe = get_recipe("unified_v20").replace(
        z_dim=16, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    tr_conv = GANTrainer(recipe, gen, disc, prior=prior, seed=0)
    bg = torch.Generator().manual_seed(2026)
    x_hi = torch.randn(8, 3, 32, 32, generator=bg)
    tr_conv.step(x_hi)
    tr_conv.opt_d.record.ema_push_res = 0.12
    tr_conv.opt_d.record.ema_margin = 0.55
    tr_conv.opt_d.record.margin_initialized = True
    tr_conv.opt_d.record.ema_rt = 0.50
    tr_conv.opt_d.record.p_mem = 0.80
    tr_conv.step(x_hi)
    tr_conv.step(0.25 * x_hi)


def test_unified_v20_fresh_process_checkpoint_continuation_across_boundaries():
    """Exact fresh-process continuation across ETC, p_mem, critic_dom_gate, and cov_down_gate boundaries."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpt_path = tmp / "ckpt.pt"
        ref_path = tmp / "ref.pt"
        res_path = tmp / "res.pt"
        batches_path = tmp / "batches.pt"

        bg = torch.Generator().manual_seed(202612)
        batches = [torch.randn(8, 3, 8, 8, generator=bg) for _ in range(4)] + [
            0.20 * torch.randn(8, 3, 8, 8, generator=bg) for _ in range(4)
        ]
        torch.save(batches, batches_path)

        driver = f"""
import sys, torch
from torch import nn
from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

def make_spatial_trainer(seed=0):
    gen = nn.Sequential(
        nn.Linear(4, 16),
        nn.Unflatten(1, (1, 4, 4)),
        nn.ConvTranspose2d(1, 3, 4, stride=2, padding=1),
    )
    disc = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(64, 128, 3, stride=2, padding=1),
        nn.SiLU(),
        nn.Conv2d(128, 128, 3, stride=2, padding=1),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(128, 1),
    )
    prior = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(gen, seed=seed)
    init.deterministic_orthogonal_(disc, seed=seed + 1)
    init.deterministic_orthogonal_(prior, seed=seed + 2)
    recipe = get_recipe("unified_v20").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    return GANTrainer(recipe, gen, disc, prior=prior, seed=seed)

mode = sys.argv[1]
batches = torch.load({str(batches_path)!r}, weights_only=True)
if mode == "ref":
    tr = make_spatial_trainer(seed=0)
    for i in range(4):
        tr.step(batches[i])
    rec = tr.opt_d.record
    rec.ema_push_res = 0.12
    rec.ema_margin = 0.55
    rec.margin_initialized = True
    rec.ema_rt = 0.55
    rec.p_mem = 0.80
    rec._thermal_scale = 1.0
    ref_ds = float(rec.ema_data_scale)
    assert ref_ds > 0.0
    tr.opt_g._ema_ref_data_scale = ref_ds * 2.5
    tr.opt_g._prev_data_scale = ref_ds * 2.5
    tr.opt_g._peak_data_scale = ref_ds * 2.5
    tr.opt_d._ema_ref_data_scale = ref_ds * 2.5
    tr.opt_d._prev_data_scale = ref_ds * 2.5
    tr.opt_d._peak_data_scale = ref_ds * 2.5
    assert float(rec._critic_spatial_cap) == 1.0

    torch.save(tr.state_dict(), {str(ckpt_path)!r})
    for i in range(4, 8):
        tr.step(batches[i])

    assert tr.opt_d.record.etc_phase > 0.0, "ETC did not advance across boundary"
    assert tr.opt_d.record.p_mem > 0.0, "p_mem was inactive across boundary"
    assert float(tr.opt_g._ds_drop) < 0.75, f"cov_down_gate did not trigger: ds_drop={{tr.opt_g._ds_drop}}"
    torch.save(
        {{
            "G": tr.G.state_dict(),
            "D": tr.D.state_dict(),
            "prior": tr.prior.state_dict(),
            "opt_g": tr.opt_g.state_dict(),
            "opt_d": tr.opt_d.state_dict(),
        }},
        {str(ref_path)!r},
    )
else:
    tr = make_spatial_trainer(seed=99)
    record = tr.opt_d.record
    checkpoint = torch.load({str(ckpt_path)!r}, weights_only=False)
    tr.load_state_dict(checkpoint)
    # Every consumer must still observe the critic's restored history.
    saved = checkpoint["optimizers"][1]["regularizer"]["record"]
    assert record.p_mem == saved["unified_v20"]["p_mem"]
    assert tr.opt_d.record is record
    for optimizer in (tr.opt_g, tr.opt_d):
        for alias in ("_unified_v11_record", "_unified_record", "_t1c_record", "_t2_record"):
            assert getattr(optimizer, alias) is record, alias
    for consumer in (tr.opt_g, tr.opt_d, tr.G, tr.D, tr.prior):
        assert consumer._unified_v20_record is record
    assert tr.loss.record is record
    assert tr.penalty.regularizer.record is record
    assert tr.prior_regularizer.unified_v20_record is record
    for i in range(4, 8):
        tr.step(batches[i])
    torch.save(
        {{
            "G": tr.G.state_dict(),
            "D": tr.D.state_dict(),
            "prior": tr.prior.state_dict(),
            "opt_g": tr.opt_g.state_dict(),
            "opt_d": tr.opt_d.state_dict(),
        }},
        {str(res_path)!r},
    )
"""
        p1 = subprocess.run([sys.executable, "-c", driver, "ref"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p1.returncode == 0, f"ref subprocess failed:\nSTDOUT:\n{p1.stdout}\nSTDERR:\n{p1.stderr}"
        p2 = subprocess.run([sys.executable, "-c", driver, "resume"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p2.returncode == 0, f"resume subprocess failed:\nSTDOUT:\n{p2.stdout}\nSTDERR:\n{p2.stderr}"

        ref_state = torch.load(ref_path, weights_only=False)
        res_state = torch.load(res_path, weights_only=False)
        for key in ("G", "D", "prior", "opt_g", "opt_d"):
            _assert_state_equal(ref_state[key], res_state[key], key)


def test_unified_v20_clockfree_invariance_and_determinism():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    cpu_before = torch.get_rng_state()
    py_before = random.getstate()
    z1 = _etc_splitmix_randn((32, 32), 0.3712, 0, torch.device("cpu"))
    z2 = _etc_splitmix_randn((32, 32), 0.3712, 0, torch.device("cpu"))
    z3 = _etc_splitmix_randn((32, 32), 0.3712, 1, torch.device("cpu"))
    assert torch.equal(z1, z2)
    assert not torch.equal(z1, z3)
    assert torch.equal(cpu_before, torch.get_rng_state())
    assert py_before == random.getstate()

    t_a = _make_mlp_trainer("unified_v20", seed=0, total_steps=50)
    t_b = _make_mlp_trainer("unified_v20", seed=0, total_steps=50)
    t_long = _make_mlp_trainer("unified_v20", seed=0, total_steps=5000)

    gen_rng = torch.Generator().manual_seed(12345)
    batches = [torch.randn(32, 2, generator=gen_rng) for _ in range(6)]
    for step_idx, batch in enumerate(batches):
        out_a = t_a.step(batch, collect_stats=True)
        out_b = t_b.step(batch, collect_stats=True)
        out_long = t_long.step(batch, collect_stats=True)
        assert set(out_a.keys()) == set(out_b.keys()) == set(out_long.keys())
        for key in out_a:
            if key == "penalty_stats":
                continue
            va, vb, vl = out_a[key], out_b[key], out_long[key]
            if isinstance(va, torch.Tensor):
                assert torch.equal(va, vb), f"determinism mismatch at step {step_idx + 1} on {key}"
                assert torch.equal(va, vl), f"clockfree horizon mismatch at step {step_idx + 1} on {key}"
            else:
                assert va == vb, f"determinism mismatch at step {step_idx + 1} on {key}"
                assert va == vl, f"clockfree horizon mismatch at step {step_idx + 1} on {key}"

    for key, mod_a, mod_long in (
        ("G", t_a.G, t_long.G),
        ("D", t_a.D, t_long.D),
        ("prior", t_a.prior, t_long.prior),
        ("opt_g", t_a.opt_g, t_long.opt_g),
        ("opt_d", t_a.opt_d, t_long.opt_d),
    ):
        _assert_state_equal(mod_a.state_dict(), mod_long.state_dict(), f"clockfree.{key}")


def test_unified_v20_synthetic_dcgan_opt_state_bytes_helper():
    healthy = measure_synthetic_dcgan_opt_state_bytes("unified_v20", mode="trainer", steps=10)
    bounce = measure_synthetic_dcgan_opt_state_bytes("unified_v20", mode="bounce", steps=16)
    pillar_a = measure_synthetic_dcgan_opt_state_bytes(
        "unified_v20",
        mode="trainer",
        steps=10,
        optimizer_options={"h1_h4": False, "h3_pe": False, "h6_event": False},
    )
    for report in (healthy, bounce, pillar_a):
        assert report["d_param_count"] > 0
        assert report["d_state_tensor_bytes"] >= 0
        assert report["d_state_scalar_tensor_bytes"] >= 0
        assert report["d_total_state_bytes"] == (
            report["d_state_tensor_bytes"] + report["d_state_scalar_tensor_bytes"]
        )
        assert report["total_state_bytes"] == (
            report["d_total_state_bytes"] + report["g_total_state_bytes"]
        )
        assert math.isfinite(report["d_bytes_per_param"]) and report["d_bytes_per_param"] >= 0.0
        assert math.isfinite(report["projected_dcgan_r256_d_mb"]) and report["projected_dcgan_r256_d_mb"] >= 0.0
    # Spec O asymmetric state budget: D stays ~0 B/param (<0.02 B/p even with lazy s6_v), G <= 2.05 B/p (BF16 m_buf),
    # total <= 1.5 B/param (well below Law 5 8 B/param limit); Pillar A ablation stays exact 0 B / 8 B.
    assert healthy["d_bytes_per_param"] <= 0.02
    assert healthy["g_bytes_per_param"] <= 2.05
    assert healthy["total_bytes_per_param"] <= 1.50
    assert bounce["d_bytes_per_param"] <= 0.02
    assert pillar_a["d_total_state_bytes"] == 0
    assert pillar_a["total_state_bytes"] == 8


def test_unified_v20_singular_manifold_weakref_cache_and_continuation():
    """Verify weakref singular-manifold cache (no id reuse), O(d)/shift/scale symmetries, and fresh-process ckpt parity."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    g = torch.Generator().manual_seed(2026)
    t_full = torch.randn(32, 6, generator=g)
    t_base = torch.randn(32, 2, generator=g)
    t_sing = torch.cat(
        (t_base, t_base[:, :1] + t_base[:, 1:2], t_base[:, :1] - t_base[:, 1:2], 2.0 * t_base[:, :1], -t_base[:, 1:2]),
        dim=1,
    )

    recipe = get_recipe("unified_v20").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    tr = GANTrainer(
        recipe,
        nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 6)),
        nn.Sequential(nn.Linear(6, 16), nn.SiLU(), nn.Linear(16, 1)),
        prior=MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05),
        seed=0,
    )
    record = tr.opt_d.record

    assert is_singular_local_manifold_batch(t_sing, record=record) is True
    assert is_singular_local_manifold_batch(t_full, record=record) is False

    for step in range(12):
        if step % 2 == 0:
            u = torch.randn(32, 2, generator=g)
            x_tmp = torch.cat((u, u * 2.0, -u), dim=1)
            assert is_singular_local_manifold_batch(x_tmp, record=record) is True
        else:
            x_tmp = torch.randn(32, 6, generator=g)
            assert is_singular_local_manifold_batch(x_tmp, record=record) is False
        del x_tmp
        gc.collect()

    buf = t_sing.clone()
    assert is_singular_local_manifold_batch(buf, record=record) is True
    buf.copy_(t_full)
    assert is_singular_local_manifold_batch(buf, record=record) is False
    assert record._singular_manifold_cache is not None
    assert getattr(copy.deepcopy(record), "_singular_manifold_cache", None) is None
    record.load_state_dict(record.state_dict())
    assert record._singular_manifold_cache is None

    q, _ = torch.linalg.qr(torch.randn(6, 6, generator=g))
    shift = torch.randn(1, 6, generator=g) * 100.0
    r0 = local_manifold_det_ratio(t_sing)
    assert r0 < 1e-4
    assert abs(r0 - local_manifold_det_ratio(t_sing @ q.T)) < 1e-6
    assert abs(r0 - local_manifold_det_ratio(t_sing * 1e3 + shift)) < 1e-6
    assert abs(r0 - local_manifold_det_ratio(t_sing.view(32, 6, 1, 1))) < 1e-6

    xf = torch.randn(16, 6, generator=g, requires_grad=True)
    l0 = singular_submanifold_normal_bi_loss(xf, t_sing, weight=2.0)
    l_rot = singular_submanifold_normal_bi_loss(xf @ q.T, t_sing @ q.T, weight=2.0)
    l_sh = singular_submanifold_normal_bi_loss(xf + shift, t_sing + shift, weight=2.0)
    l_sc = singular_submanifold_normal_bi_loss(xf * 100.0, t_sing * 100.0, weight=2.0)
    assert abs(float(l0.item()) - float(l_rot.item())) / max(float(l0.item()), 1e-8) < 1e-4
    assert abs(float(l0.item()) - float(l_sh.item())) / max(float(l0.item()), 1e-8) < 1e-4
    assert abs(float(l_sc.item()) / float(l0.item()) - 100.0) < 1e-3

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        bp, cp, rp, sp = tmp / "b.pt", tmp / "c.pt", tmp / "r.pt", tmp / "s.pt"
        bs = []
        for _ in range(8):
            u = torch.randn(32, 2, generator=g)
            bs.append(torch.cat((u, u[:, :1] + u[:, 1:2], u[:, :1] - u[:, 1:2], 0.5 * u[:, :1], -0.5 * u[:, 1:2]), dim=1))
        torch.save(bs, bp)
        driver = f"""
import sys, torch
from torch import nn
from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

def mk(seed):
    g_m = nn.Sequential(nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, 6))
    d_m = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 1))
    pr = MoGParticlePrior(num_particles=32, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(g_m, seed=seed)
    init.deterministic_orthogonal_(d_m, seed=seed + 1)
    init.deterministic_orthogonal_(pr, seed=seed + 2)
    r = get_recipe("unified_v20").replace(z_dim=4, num_particles=32, prior_kind="mog", training_precision="float32", total_steps=50)
    return GANTrainer(r, g_m, d_m, prior=pr, seed=seed)

bs = torch.load({str(bp)!r}, weights_only=True)
if sys.argv[1] == "ref":
    tr = mk(0)
    for i in range(4):
        tr.step(bs[i])
    torch.save(tr.state_dict(), {str(cp)!r})
    for i in range(4, 8):
        tr.step(bs[i])
    torch.save({{"G": tr.G.state_dict(), "D": tr.D.state_dict(), "prior": tr.prior.state_dict(),
                 "og": tr.opt_g.state_dict(), "od": tr.opt_d.state_dict()}}, {str(rp)!r})
else:
    tr = mk(99)
    tr.load_state_dict(torch.load({str(cp)!r}, weights_only=False))
    for i in range(4, 8):
        tr.step(bs[i])
    torch.save({{"G": tr.G.state_dict(), "D": tr.D.state_dict(), "prior": tr.prior.state_dict(),
                 "og": tr.opt_g.state_dict(), "od": tr.opt_d.state_dict()}}, {str(sp)!r})
"""
        p1 = subprocess.run([sys.executable, "-c", driver, "ref"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p1.returncode == 0, p1.stderr
        p2 = subprocess.run([sys.executable, "-c", driver, "res"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p2.returncode == 0, p2.stderr
        ra, rb = torch.load(rp, weights_only=False), torch.load(sp, weights_only=False)
        for k in ("G", "D", "prior", "og", "od"):
            _assert_state_equal(ra[k], rb[k], f"singular.{k}")


def test_unified_v20_bn_eval_probe_zero_mutation_and_continuation(monkeypatch):
    """Verify BN D.eval() probe: 0 calls off-manifold, 0 BN/RNG mutation, canonical Karras 0.60/0.25 gating, & fresh-process ckpt parity."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    gen = DCGANGenerator(32, 16, 16, 64)
    disc = DCGANCritic(32, 16, 64)
    prior = MoGParticlePrior(num_particles=32, z_dim=16, sigma=0.05)
    init.deterministic_orthogonal_(gen, seed=0)
    init.deterministic_orthogonal_(disc, seed=1)
    init.deterministic_orthogonal_(prior, seed=2)
    recipe = get_recipe("unified_v20").replace(
        z_dim=16, num_particles=32, prior_kind="mog", training_precision="float32", total_steps=100
    )
    tr = GANTrainer(recipe, gen, disc, prior=prior, seed=0)

    disc_eval_calls = [0]
    orig_eval = c20._eval_v20_probe_forward

    def _wrapped_eval(mod, *args, **kwargs):
        if mod is disc:
            disc_eval_calls[0] += 1
        return orig_eval(mod, *args, **kwargs)

    monkeypatch.setattr(c20, "_eval_v20_probe_forward", _wrapped_eval)

    rng = torch.Generator().manual_seed(42)
    real = torch.empty(8, 3, 32, 32).uniform_(-1.0, 1.0, generator=rng)
    for _ in range(5):
        assert tr.opt_d.record._ema_push_res_t is None
        tr.step(real)
    assert tr.opt_d.record.ema_push_res > 0.26
    assert disc_eval_calls[0] == 0, "BN D.eval() probe must not fire off-manifold (pr >= 0.26)"

    tr.opt_d.record.ema_push_res = 0.15
    fake = gen(prior.z[:8].detach()).detach()
    disc.train()
    rl = disc(real).detach()
    fl = disc(fake).detach()
    bn_before = {
        name: (m.running_mean.clone(), m.running_var.clone(), int(m.num_batches_tracked.item()), m.training)
        for name, m in disc.named_modules()
        if isinstance(m, nn.BatchNorm2d)
    }
    assert bn_before
    cpu_rng_b = torch.get_rng_state()
    py_rng_b = random.getstate()
    tr.opt_d.record.observe_margin_and_scale(rl, fl, x_real=real, x_fake=fake)
    assert disc_eval_calls[0] == 1
    for name, m in disc.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            rm, rv, nbt, tr_flag = bn_before[name]
            assert torch.equal(m.running_mean, rm)
            assert torch.equal(m.running_var, rv)
            assert int(m.num_batches_tracked.item()) == nbt
            assert m.training == tr_flag
    assert torch.equal(cpu_rng_b, torch.get_rng_state())
    assert py_rng_b == random.getstate()

    rec_bn = tr.opt_d.record
    rec_bn.ema_push_res = 0.14
    rec_bn.ema_margin = 0.30
    rec_bn.margin_initialized = True
    rec_bn.ema_rt = 0.0
    rec_bn.p_mem = 0.0
    fake_onman = real + 0.05 * torch.empty_like(real).uniform_(-1.0, 1.0, generator=rng)
    n_bn = int(real.shape[0])
    r_tr = torch.cat((torch.full((6, 1), 0.25), torch.full((n_bn - 6, 1), -0.25)), dim=0)
    f_tr = -r_tr
    monkeypatch.setattr(c20, "_eval_v20_probe_forward", lambda _m, _a, _k, _r: torch.cat((r_tr, f_tr), dim=0))
    for _ in range(40):
        rec_bn.observe_margin_and_scale(rl, fl, x_real=real, x_fake=fake_onman)
    assert rec_bn.ema_rt > 0.35, f"BN eval probe did not feed ema_rt: {rec_bn.ema_rt}"
    assert rec_bn.p_mem == 0.0, f"BN transient r_t=0.50 falsely latched p_mem={rec_bn.p_mem}"

    r_mem = torch.full((n_bn, 1), 0.35)
    f_mem = torch.full((n_bn, 1), -0.35)
    monkeypatch.setattr(c20, "_eval_v20_probe_forward", lambda _m, _a, _k, _r: torch.cat((r_mem, f_mem), dim=0))
    for _ in range(30):
        rec_bn.observe_margin_and_scale(rl, fl, x_real=real, x_fake=fake_onman)
    assert rec_bn.p_mem > 0.50, f"genuine BN memorization failed to climb: p_mem={rec_bn.p_mem}"
    monkeypatch.setattr(c20, "_eval_v20_probe_forward", orig_eval)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        bp, cp, rp, sp = tmp / "b.pt", tmp / "c.pt", tmp / "r.pt", tmp / "s.pt"
        bs = [torch.empty(8, 3, 32, 32).uniform_(-1.0, 1.0, generator=rng) for _ in range(8)]
        torch.save(bs, bp)
        driver = f"""
import sys, torch
from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init
from experiments.forge.scaling_benchmark import DCGANCritic, DCGANGenerator

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

def mk(seed):
    g_m = DCGANGenerator(32, 16, 16, 64)
    d_m = DCGANCritic(32, 16, 64)
    pr = MoGParticlePrior(num_particles=32, z_dim=16, sigma=0.05)
    init.deterministic_orthogonal_(g_m, seed=seed)
    init.deterministic_orthogonal_(d_m, seed=seed + 1)
    init.deterministic_orthogonal_(pr, seed=seed + 2)
    r = get_recipe("unified_v20").replace(z_dim=16, num_particles=32, prior_kind="mog", training_precision="float32", total_steps=50)
    return GANTrainer(r, g_m, d_m, prior=pr, seed=seed)

bs = torch.load({str(bp)!r}, weights_only=True)
if sys.argv[1] == "ref":
    tr = mk(0)
    for i in range(4):
        tr.step(bs[i])
    tr.opt_d.record.ema_push_res = 0.14
    tr.opt_d.record.ema_margin = 0.35
    tr.opt_d.record.margin_initialized = True
    tr.opt_d.record.ema_rt = 0.45
    tr.opt_d.record.p_mem = 0.60
    torch.save(tr.state_dict(), {str(cp)!r})
    for i in range(4, 8):
        tr.step(bs[i])
    torch.save({{"G": tr.G.state_dict(), "D": tr.D.state_dict(), "prior": tr.prior.state_dict(),
                 "og": tr.opt_g.state_dict(), "od": tr.opt_d.state_dict()}}, {str(rp)!r})
else:
    tr = mk(99)
    tr.load_state_dict(torch.load({str(cp)!r}, weights_only=False))
    for i in range(4, 8):
        tr.step(bs[i])
    torch.save({{"G": tr.G.state_dict(), "D": tr.D.state_dict(), "prior": tr.prior.state_dict(),
                 "og": tr.opt_g.state_dict(), "od": tr.opt_d.state_dict()}}, {str(sp)!r})
"""
        p1 = subprocess.run([sys.executable, "-c", driver, "ref"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p1.returncode == 0, p1.stderr
        p2 = subprocess.run([sys.executable, "-c", driver, "res"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p2.returncode == 0, p2.stderr
        ra, rb = torch.load(rp, weights_only=False), torch.load(sp, weights_only=False)
        for k in ("G", "D", "prior", "og", "od"):
            _assert_state_equal(ra[k], rb[k], f"bn_dcgan.{k}")


def test_unified_v20_pillar_a_h7a_direction_blend_fast_path_and_sparse_aux():
    """H7a semantic controls: K=1 algebraic fast path, sparse aux-only protection, K=2 exact zero_pinv, and pending ckpt."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    gen = torch.Generator().manual_seed(202601)
    w_init = torch.randn(16, 16, generator=gen)
    z_init = torch.randn(8, 4, generator=gen)

    # 1. Pure single-objective (aux_loss=None): algebraic K=1 fast path matches full bind_protected_losses bit-exact!
    w_a, z_a = nn.Parameter(w_init.clone()), nn.Parameter(z_init.clone())
    w_b, z_b = nn.Parameter(w_init.clone()), nn.Parameter(z_init.clone())
    opt_a = UnifiedV20Optimizer([w_a, z_a], lr=0.02, betas=(0.0, 0.999), direction_blend=True)
    opt_b = UnifiedV20Optimizer([w_b, z_b], lr=0.02, betas=(0.0, 0.999), direction_blend=True)
    x = torch.randn(16, 16, generator=gen)
    la = (w_a * x).sum() + 0.5 * z_a.square().sum()
    lb = (w_b * x).sum() + 0.5 * z_b.square().sum()
    opt_a.backward_with_protected(la, None)
    assert opt_a._protected_single_exact is True and opt_a._protected is None
    opt_a.step()
    opt_b.bind_protected_losses([lb])
    lb.backward()
    opt_b.step()
    assert torch.equal(w_a.detach(), w_b.detach())
    assert torch.equal(z_a.detach(), z_b.detach())
    assert opt_a.constraint_geometry_stats["steps"] == 1
    assert opt_a.constraint_geometry_stats["projected_steps"] == 0
    assert opt_a.constraint_geometry_stats["max_derivative_after"] <= 0.0

    # 2. Sparse prior-only aux_loss: clones ONLY z (index 1), ZERO clone of large W (index 0), enforces non-ascent on conflict!
    w_s = nn.Parameter(w_init.clone())
    z_s = nn.Parameter(z_init.clone())
    opt_s = UnifiedV20Optimizer([w_s, z_s], lr=0.05, betas=(0.0, 0.999), direction_blend=True)
    loss_gan = (w_s * x).sum() + (z_s * 1.0).sum()
    # Conflicting aux touching ONLY z_s (pushes z_s in opposite direction to loss_gan!)
    aux_conflict = (-5.0 * z_s).sum()
    opt_s.backward_with_protected(loss_gan, aux_conflict)
    assert opt_s._protected_single_exact is False
    assert opt_s._protected_indices == [1], f"expected sparse [1], got {opt_s._protected_indices}"
    assert opt_s._protected is not None and opt_s._protected.shape == (1, z_s.numel())
    # Verify pending sparse direction_blend survives checkpoint roundtrip bit-for-bit
    sd_pending = copy.deepcopy(opt_s.state_dict())
    w_s2, z_s2 = nn.Parameter(w_s.detach().clone()), nn.Parameter(z_s.detach().clone())
    w_s2.grad = w_s.grad.detach().clone()
    z_s2.grad = z_s.grad.detach().clone()
    opt_s2 = UnifiedV20Optimizer([w_s2, z_s2], lr=0.05, betas=(0.0, 0.999), direction_blend=True)
    opt_s2.load_state_dict(sd_pending)
    opt_s.step()
    opt_s2.step()
    assert torch.equal(w_s.detach(), w_s2.detach())
    assert torch.equal(z_s.detach(), z_s2.detach())
    assert opt_s.direction_blend_stats["conflict_steps"] == 1
    assert opt_s.constraint_geometry_stats["max_derivative_after"] <= 1e-6

    # Fail-closed validation rejects contradictory pending_single_exact + pending tensor
    bad_sd = copy.deepcopy(sd_pending)
    bad_sd["unified_v20_equil"]["constraint_geometry"]["pending_single_exact"] = True
    try:
        opt_s2.load_state_dict(bad_sd)
    except ValueError:
        pass
    else:
        raise AssertionError("must reject contradictory pending_single_exact=True with non-None pending tensor")

    # 3. K=2 multi-objective exact zero_pinv_project_nonascent preserved untouched
    w2 = nn.Parameter(torch.randn(8, 8, generator=gen))
    opt2 = UnifiedV20Optimizer([w2], lr=0.05, betas=(0.0, 0.999), direction_blend=True)
    c1 = torch.randn(8, 8, generator=gen)
    c2 = -c1 + 0.3 * torch.randn(8, 8, generator=gen)
    l1 = (w2 * c1).sum()
    l2 = (w2 * c2).sum()
    opt2.bind_protected_losses((l1, l2))
    (l1 + 3.0 * l2).backward()
    opt2.step()
    assert opt2.constraint_geometry_stats["steps"] == 1
    assert opt2.direction_blend_stats["conflict_steps"] == 1
    assert opt2.constraint_geometry_stats["max_derivative_after"] <= 1e-6


def test_unified_v20_pillar_a_h7b_pullback_no_grad_fusion_and_ledger():
    """H7b semantic controls: no_grad critic(real_g), non-BN G fusion (BN un-fused), and bit-exact ledger parity."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # 1. Verify non-BN MLP pullback: (a) critic(real_g) runs with grad disabled on non_saturating,
    #    (b) G forward count in Part A collapses to 1 fused launch!
    tr = _make_mlp_trainer("unified_v20", seed=0, z_dim=2, num_particles=32)
    assert p20._gen_can_fuse_batch(tr.G) is True

    # BN generator must strictly refuse fusion
    bn_gen = nn.Sequential(nn.Linear(2, 16), nn.BatchNorm1d(16), nn.SiLU(), nn.Linear(16, 2))
    assert p20._gen_can_fuse_batch(bn_gen) is False

    g_calls = [0]
    d_real_grad_flags: list[bool] = []
    real_batch_ref: list[torch.Tensor] = []

    def _g_hook(_mod, _args, _out):
        if torch.is_grad_enabled():
            g_calls[0] += 1

    def _d_hook(_mod, args, _out):
        if (
            not getattr(tr.opt_d.record, "_in_penalty", False)
            and not getattr(tr.opt_d.record, "_in_probe", False)
            and real_batch_ref
            and args
            and isinstance(args[0], torch.Tensor)
            and args[0].shape == real_batch_ref[0].shape
            and torch.equal(args[0].detach(), real_batch_ref[0])
        ):
            d_real_grad_flags.append(torch.is_grad_enabled())

    hg = tr.G.register_forward_hook(_g_hook)
    hd = tr.D.register_forward_hook(_d_hook)
    try:
        rng = torch.Generator().manual_seed(99)
        real = torch.randn(32, 2, generator=rng)
        real_batch_ref.append(real)
        tr.step(real)
    finally:
        hg.remove()
        hd.remove()

    # In one step: D-step calls critic(real) with grad=True; G-step calls critic(real_g) with grad=False!
    assert d_real_grad_flags == [True, False], f"expected D(real) grad=[True, False], got {d_real_grad_flags}"
    # In Part A + Part B (with grad enabled): 1 fused Part A call + 1 Part B c_u call = 2 total (vs 4+ in v19)!
    assert g_calls[0] == 2, f"expected 2 grad-enabled G calls (1 fused Part A + 1 Part B), got {g_calls[0]}"

    # 2. Vectorized _update_isolated_component_ledger bit-exact parity vs v19 on random + tied isolated modes
    g_rng = torch.Generator().manual_seed(404)
    p_tot, m_c, dim = 64, 8, 2
    x_ctr = torch.randn(p_tot, dim, generator=g_rng)
    idx = torch.arange(p_tot, dtype=torch.long)
    c_bar = torch.randn(m_c, dim, generator=g_rng) * 4.0
    cov_bar = torch.eye(dim).unsqueeze(0).expand(m_c, dim, dim).clone() * 0.04
    sig_bar = torch.full((m_c,), 0.2)
    w_mat = torch.eye(m_c)

    reg19 = p19.UnifiedV19PriorRegularizer(max_prototypes=16)
    reg20 = p20.UnifiedV20PriorRegularizer(max_prototypes=16)
    reg19.proto_w = torch.full((m_c,), 1.0 / m_c)
    reg20.proto_w = reg19.proto_w.clone()

    out19 = p19._update_isolated_component_ledger(
        reg19, x_ctr, idx, p_tot, c_bar, cov_bar, sig_bar, w_mat, need_whiten=False, real_batch_size=32
    )
    out20 = p20._update_isolated_component_ledger(
        reg20, x_ctr, idx, p_tot, c_bar, cov_bar, sig_bar, w_mat, need_whiten=False, real_batch_size=32
    )
    assert torch.equal(out19[0], out20[0]), "ledger particle assignment mismatch vs v19"
    assert torch.equal(out19[1], out20[1])
    assert math.isclose(float(out19[6]), float(out20[6].item()), abs_tol=1e-6)


def test_unified_v20_pillar_a_rank4_rank8_graphs_and_weakref_caches(monkeypatch):
    """Rank 4 & 8 semantic controls: exact Boruvka MST, exact Blocked FW, and zero-leak weakref per-step caches."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # 1. Boruvka _minimax_persistence_max matches v19 exact 3D minimax on smooth, tied, zero, and 1D chain graphs
    for n in (8, 32, 96):
        g = torch.Generator().manual_seed(100 + n)
        for d_mat in (
            torch.cdist(torch.randn(n, 2, generator=g), torch.randn(n, 2, generator=g)).abs(),
            torch.cdist(torch.randint(0, 4, (n, 2), generator=g).float(), torch.randint(0, 4, (n, 2), generator=g).float()),
            torch.zeros(n, n),
            torch.cdist(torch.arange(n, dtype=torch.float32).unsqueeze(1), torch.arange(n, dtype=torch.float32).unsqueeze(1)),
        ):
            d_sym = 0.5 * (d_mat + d_mat.T)
            d_sym.fill_diagonal_(0.0)
            v19_val = l19._UnifiedV19CouplingBase._minimax_persistence_max(d_sym, steps=8)
            v20_val = l20._UnifiedV20CouplingBase._minimax_persistence_max(d_sym, steps=8)
            assert torch.allclose(v19_val, v20_val, atol=1e-6, rtol=1e-6), f"MST mismatch n={n}: {v19_val} vs {v20_val}"

    # 2. _blocked_floyd_warshall_sym matches exact APSP on 1D ring
    n_g = 96
    g = torch.Generator().manual_seed(777)
    th = torch.rand(n_g, generator=g) * (2.0 * math.pi)
    pts = torch.stack((torch.cos(th), torch.sin(th)), dim=1) + 0.05 * torch.randn(n_g, 2, generator=g)
    d_v = torch.cdist(pts, pts, p=2.0)
    g_mat = d_v * (1.0 + (d_v / 0.25).square())
    ref = g_mat.clone()
    for _ in range((n_g - 1).bit_length()):
        ref = torch.minimum(ref, (ref.unsqueeze(2) + ref.unsqueeze(0)).amin(dim=1))
    got = l20._UnifiedV20CouplingBase._blocked_floyd_warshall_sym(g_mat, block_size=16)
    assert float((got - ref).abs().max().item()) < 1e-5

    # 3. Weakref per-step y_real caches: hit on reuse, invalidate on in-place mutation, zero tensor retention on GC, clear on restore/copy
    rec = UnifiedV20StepRecord()
    loss_op = l20.UnifiedV20CouplingLoss(self_coupling="feydy_atomic_v20")
    calls_m = [0]
    orig_m = l20._UnifiedV20CouplingBase._compute_manifold_gates

    def _count_m(y_flat):
        calls_m[0] += 1
        return orig_m(y_flat)

    monkeypatch.setattr(l20._UnifiedV20CouplingBase, "_compute_manifold_gates", staticmethod(_count_m))

    y_buf = torch.randn(32, 4, generator=g)
    r1 = loss_op._compute_manifold_gates_eff(y_buf, record=rec, _y_cache_key=y_buf)
    r2 = loss_op._compute_manifold_gates_eff(y_buf, record=rec, _y_cache_key=y_buf)
    assert calls_m[0] == 1, f"expected manifold cache hit (1 call), got {calls_m[0]}"
    assert r1[:3] == r2[:3]

    # In-place mutation must invalidate cache immediately!
    y_buf.mul_(3.0).add_(1.5)
    loss_op._compute_manifold_gates_eff(y_buf, record=rec, _y_cache_key=y_buf)
    assert calls_m[0] == 2, "in-place mutation did not invalidate manifold cache"

    # Mask-binary cache hits on second call & clears on restore/deepcopy
    x_f_tmp = torch.randn(32, 4, generator=g)
    assert extract_masked_or_complete_pair(x_f_tmp, None, y_buf, None, record=rec) == (None, None)
    assert rec._v20_y_mask_bin_cache is not None
    assert extract_masked_or_complete_pair(x_f_tmp, None, y_buf, None, record=rec) == (None, None)

    # Spatial contrast cache hits on second call
    calls_c = [0]
    orig_c = l20.compute_spatial_contrast_confidence

    def _count_c(x_in):
        calls_c[0] += 1
        return orig_c(x_in)

    monkeypatch.setattr(l20, "compute_spatial_contrast_confidence", _count_c)
    x_sp = torch.randn(8, 3, 16, 16, generator=g)
    c1 = l20.UnifiedV20GANLoss._cached_spatial_contrast(x_sp, max_spatial=8, record=rec)
    c2 = l20.UnifiedV20GANLoss._cached_spatial_contrast(x_sp, max_spatial=8, record=rec)
    assert calls_c[0] == 1 and c1 == c2

    # Weakref zero-retention check: deleting batch frees tensor completely!
    w_y = weakref.ref(y_buf)
    w_sp = weakref.ref(x_sp)
    del y_buf, x_sp, r1, r2
    gc.collect()
    assert w_y() is None, "y_buf leaked via manifold/mask cache"
    assert w_sp() is None, "x_sp leaked via spatial contrast cache"

    # Clear on deepcopy & load_state_dict
    dup = copy.deepcopy(rec)
    assert dup._v20_y_manifold_cache is None
    assert dup._v20_y_atomic_b12_cache is None
    assert dup._v20_y_contrast_cache is None
    assert dup._v20_y_mask_bin_cache is None
    rec.load_state_dict(rec.state_dict())
    assert rec._v20_y_manifold_cache is None
    assert rec._v20_y_atomic_b12_cache is None
    assert rec._v20_y_contrast_cache is None
    assert rec._v20_y_mask_bin_cache is None


def test_unified_v20_spec_o1_h1_four_quadrant_wiener_shock_and_symmetries():
    """Spec O1: H1 4-quadrant HBSM, H4 Wiener SNR, shock reset, K=1 non-ascent, 50-decade/O(r)xO(c)/1x1==Linear."""
    from particlegan._unified_v20.optimizer import collect_conv_layouts

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    gen = torch.Generator().manual_seed(202611)

    # 1. Coherent potential drift: BF16 m_buf (2 B/p), FP32 scalars, high positive e_c1 & e_ce
    p_pot = nn.Parameter(torch.zeros(16, 16))
    opt_pot = UnifiedV20Optimizer([p_pot], lr=0.02, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=True, h3_pe=True)
    g_const = torch.randn(16, 16, generator=gen)
    for _ in range(10):
        p_pot.grad = g_const.clone()
        opt_pot.step()
    assert opt_pot._h1_ema_c1 > 0.70 and opt_pot._h1_ema_cema > 0.70
    assert opt_pot.state[p_pot]["h1_m_buf"].dtype == torch.bfloat16
    assert opt_pot.state[p_pot]["h1_m_sc"].dtype == torch.float32
    assert opt_pot.state[p_pot]["h1_v_rms"].dtype == torch.float32

    # 2. Symplectic rotation: R_rot > 1.35 and e_ce < e_c1 -> optimism (distinct from pure-grad step)
    p_rot_on = nn.Parameter(torch.zeros(16, 16))
    p_rot_off = nn.Parameter(torch.zeros(16, 16))
    opt_rot_on = UnifiedV20Optimizer([p_rot_on], lr=0.02, betas=(0.0, 0.999), smoothing=0.0, h1_h4=True, h3_pe=True)
    opt_rot_off = UnifiedV20Optimizer([p_rot_off], lr=0.02, betas=(0.0, 0.999), smoothing=0.0, h1_h4=False, h3_pe=True)
    e1 = torch.randn(16, 16, generator=gen)
    e2 = torch.randn(16, 16, generator=gen)
    e2 = e2 - ((e1 * e2).sum() / (e1 * e1).sum()) * e1
    for t in range(16):
        ang = 0.25 * float(t)
        gt = math.cos(ang) * e1 + math.sin(ang) * e2
        p_rot_on.grad = gt.clone()
        p_rot_off.grad = gt.clone()
        opt_rot_on.step()
        opt_rot_off.step()
    r_rot_val = max(0.0, 1.0 - opt_rot_on._h1_ema_cema) / max(1.0 - opt_rot_on._h1_ema_c1, 1e-5)
    assert opt_rot_on._h1_ema_c1 > 0.30 and r_rot_val > 1.35
    assert float((p_rot_on.detach() - p_rot_off.detach()).norm().item()) > 1e-3

    # 3. Period-2 bounce + drift + K=1 algebraic non-ascent guard under H1:
    #    - cancels (-1)^t flip (higher drift cosine than raw grad)
    #    - strictly maintains <g_t, delta_theta_t> <= 1e-6 on EVERY step with direction_blend=True & 0 clones!
    p_bnc = nn.Parameter(torch.zeros(16, 16))
    opt_bnc = UnifiedV20Optimizer(
        [p_bnc], lr=0.02, betas=(0.0, 0.999), smoothing=0.0, direction_blend=True, h1_h4=True, h3_pe=True
    )
    drift = torch.randn(16, 16, generator=gen)
    drift = drift / drift.norm()
    bounce_v = torch.randn(16, 16, generator=gen)
    bounce_v = bounce_v - (bounce_v * drift).sum() * drift
    bounce_v = bounce_v / bounce_v.norm()
    cos_raw_last = 0.0
    cos_step_last = 0.0
    for t in range(16):
        sign = 1.0 if (t % 2 == 0) else -1.0
        gt = 0.35 * drift + sign * bounce_v
        w_before = p_bnc.detach().clone()
        loss_k1 = (p_bnc * gt).sum()
        opt_bnc.zero_grad()
        opt_bnc.backward_with_protected(loss_k1, None)
        assert opt_bnc._protected_single_exact is True and opt_bnc._protected is None
        opt_bnc.step()
        dw = p_bnc.detach() - w_before
        assert float((gt * dw).sum().item()) <= 1e-5, f"K=1 non-ascent violated at step {t}"
        cos_raw_last = float((-gt * (-drift)).sum().item() / gt.norm().item())
        cos_step_last = float((dw * (-drift)).sum().item() / max(float(dw.norm().item()), 1e-12))
    assert opt_bnc._h1_ema_c1 < -0.25
    assert cos_step_last > cos_raw_last + 0.15, f"bounce averaging did not boost drift cosine: {cos_step_last} vs {cos_raw_last}"

    # 4. H4 Wiener noise-floor-subtracted SNR: damps equilibrium white noise when ema_push_res=0,
    #    stays inactive off-manifold (ema_push_res=0.50), and shock_gate > 0.5 resets H1 state completely.
    p_eq_on, p_eq_off, p_om_on = (
        nn.Parameter(torch.zeros(16, 16)),
        nn.Parameter(torch.zeros(16, 16)),
        nn.Parameter(torch.zeros(16, 16)),
    )
    rec_eq = UnifiedV20StepRecord()
    rec_eq.ema_push_res = 0.0
    rec_eq.ema_data_scale = 1.0
    rec_om = UnifiedV20StepRecord()
    rec_om.ema_push_res = 0.50
    rec_om.ema_data_scale = 1.0
    opt_eq_on = UnifiedV20Optimizer([p_eq_on], lr=0.02, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=True, h3_pe=True)
    opt_eq_off = UnifiedV20Optimizer([p_eq_off], lr=0.02, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=False, h3_pe=True)
    opt_om_on = UnifiedV20Optimizer([p_om_on], lr=0.02, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=True, h3_pe=True)
    opt_eq_on.record = rec_eq
    opt_eq_off.record = rec_eq
    opt_om_on.record = rec_om
    step_eq_on = step_eq_off = step_om_on = 0.0
    for _ in range(18):
        gn = torch.randn(16, 16, generator=gen)
        w1, w2, w3 = p_eq_on.detach().clone(), p_eq_off.detach().clone(), p_om_on.detach().clone()
        p_eq_on.grad, p_eq_off.grad, p_om_on.grad = gn.clone(), gn.clone(), gn.clone()
        opt_eq_on.step()
        opt_eq_off.step()
        opt_om_on.step()
        step_eq_on = float((p_eq_on.detach() - w1).norm().item())
        step_eq_off = float((p_eq_off.detach() - w2).norm().item())
        step_om_on = float((p_om_on.detach() - w3).norm().item())
    assert step_eq_on < step_eq_off * 0.985, f"Wiener SNR did not damp eq noise: {step_eq_on} vs {step_eq_off}"
    assert step_om_on > step_eq_on * 1.01, f"Off-manifold gate did not lift Wiener damping: {step_om_on} vs {step_eq_on}"

    # Shock reset (10x target scale shift -> shock_gate == 1.0 > 0.5)
    rec_eq.ema_data_scale = 10.0
    p_eq_on.grad = torch.randn(16, 16, generator=gen)
    opt_eq_on.step()
    assert opt_eq_on._h1_prev_sketch is None
    assert opt_eq_on._h1_ema_c1 == 0.0 and opt_eq_on._h1_ema_cema == 0.0
    assert float(opt_eq_on.state[p_eq_on]["h1_m_sc"].item()) == 0.0
    assert float(opt_eq_on.state[p_eq_on]["h1_m_buf"].abs().amax().item()) == 0.0

    # 5. Exact 50-decade scale parity (1e-25, 1.0, 1e+25), 1x1 Conv2d == Linear parity, and O(r) x O(c) invariance on G:
    g_seq = [torch.randn(32, 32, generator=gen) for _ in range(5)]
    w0 = torch.randn(32, 32, generator=gen) * 0.05
    outs_dec = {}
    for sc in (1e-25, 1.0, 1e25):
        p_sc = nn.Parameter(w0.clone())
        o_sc = UnifiedV20Optimizer([p_sc], lr=0.02, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=True, h3_pe=True)
        for gt in g_seq:
            p_sc.grad = gt * sc
            o_sc.step()
        outs_dec[sc] = p_sc.detach() - w0
    ref_n = float(outs_dec[1.0].norm().item())
    for sc in (1e-25, 1e25):
        rel = float((outs_dec[sc] - outs_dec[1.0]).norm().item() / max(ref_n, 1e-12))
        assert rel < 1e-4, f"50-decade H1+H4+H3 parity failed at scale={sc}: rel={rel}"

    gl = nn.Linear(32, 32, bias=False)
    gc_1x1 = nn.Conv2d(32, 32, 1, bias=False)
    with torch.no_grad():
        gl.weight.copy_(w0)
        gc_1x1.weight.copy_(w0.view(32, 32, 1, 1))
    ol = UnifiedV20Optimizer(gl.parameters(), lr=0.02, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=True, h3_pe=True)
    oc = UnifiedV20Optimizer(gc_1x1.parameters(), lr=0.02, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=True, h3_pe=True)
    oc._conv_layouts.update(collect_conv_layouts([gc_1x1]))
    for gt in g_seq:
        gl.weight.grad = gt.clone()
        gc_1x1.weight.grad = gt.view(32, 32, 1, 1).clone()
        ol.step()
        oc.step()
    assert float((gc_1x1.weight.detach().view(32, 32) - gl.weight.detach()).abs().amax().item()) < 1e-5

    qr, _ = torch.linalg.qr(torch.randn(32, 32, generator=gen))
    qc, _ = torch.linalg.qr(torch.randn(32, 32, generator=gen))
    p_o1, p_o2 = nn.Parameter(w0.clone()), nn.Parameter((qr @ w0 @ qc.T).clone())
    o_o1 = UnifiedV20Optimizer([p_o1], lr=0.02, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=True, h3_pe=True)
    o_o2 = UnifiedV20Optimizer([p_o2], lr=0.02, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=True, h3_pe=True)
    p_o1.grad = g_seq[0].clone()
    p_o2.grad = (qr @ g_seq[0] @ qc.T).clone()
    o_o1.step()
    o_o2.step()
    dw_o1 = qr @ (p_o1.detach() - w0) @ qc.T
    dw_o2 = p_o2.detach() - (qr @ w0 @ qc.T)
    assert float((dw_o2 - dw_o1).norm().item() / max(float(dw_o1.norm().item()), 1e-12)) < 1e-4


def test_unified_v20_spec_o2_polar_express_s8_deep_critic_and_s6_power_deadband():
    """Spec O2: Schatten-8 Polar Express adaptive/spatial/deep routing, bounce-gated d_depth_sc, & s6_v power-iter."""
    from particlegan._unified_v20.optimizer import collect_conv_layouts, quintic_orthogonalize_2d

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(202622)

    # 1. Direct Polar Express + S8 accuracy & rank-1 cap across all 4 tables + adaptive PR/m dispatch
    u_q, _ = torch.linalg.qr(torch.randn(32, 32, generator=gen))
    v_q, _ = torch.linalg.qr(torch.randn(64, 32, generator=gen))
    p_true = u_q @ v_q.T
    for cond, k_exp in ((5.0, 2), (30.0, 3), (100.0, 4), (1000.0, 5)):
        s_vec = torch.logspace(0.0, -math.log10(cond), 32)
        x_m = u_q @ torch.diag(s_vec) @ v_q.T
        p_pe = quintic_orthogonalize_2d(x_m, steps=k_exp, polar_express=True, pe_mode="fixed")
        cos_p = float((p_pe * p_true).sum().item() / (p_pe.norm().item() * p_true.norm().item()))
        assert cos_p >= 0.994, f"PE_{k_exp}step+S8 cond={cond}: cos={cos_p}"
    for cond in (2.0, 15.0, 80.0, 500.0):
        s_vec = torch.logspace(0.0, -math.log10(cond), 32)
        x_m = u_q @ torch.diag(s_vec) @ v_q.T
        p_pe = quintic_orthogonalize_2d(x_m, polar_express=True, pe_mode="adaptive")
        cos_p = float((p_pe * p_true).sum().item() / (p_pe.norm().item() * p_true.norm().item()))
        assert cos_p >= 0.970, f"PE+S8 adaptive cond={cond}: cos={cos_p}"
    x_r1 = torch.randn(32, 1, generator=gen) @ torch.randn(1, 64, generator=gen)
    p_r1 = quintic_orthogonalize_2d(x_r1, polar_express=True, pe_mode="adaptive")
    assert float(torch.linalg.matrix_norm(p_r1, ord=2).item()) <= 1.18
    p_r1_5 = quintic_orthogonalize_2d(x_r1, steps=5, polar_express=True, pe_mode="fixed")
    assert float(torch.linalg.matrix_norm(p_r1_5, ord=2).item()) <= 1.16

    # 2. C1 GramPE3: Wide spatial Conv2d (n >= 3*m) unconditionally routes 3-step GramPE3 (0 PR/m D2H syncs!)
    #    even on rank-1 spatial gradients, narrow adaptive m<=128 routes fixed PE_4step (0 syncs!),
    #    while wide adaptive Linear still escalates cleanly across PE 2/3/4/5, and fused mult_batch matches!
    from particlegan._unified_v20.optimizer import _polar_express_finish, _polar_express_prepare, _select_pe_coeffs

    conv = nn.Conv2d(16, 16, 3, padding=1, bias=False)
    o_sp = UnifiedV20Optimizer(conv.parameters(), lr=0.014, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=False, h3_pe=True)
    o_sp._conv_layouts.update(collect_conv_layouts([conv]))
    conv.weight.grad = torch.randn(conv.weight.shape, generator=gen)
    o_sp.step()
    assert o_sp.pe_step_counts[3] == 1 and o_sp.pe_step_counts[2] == 0
    # Ill-conditioned rank-1 wide spatial conv grad -> still routes fixed 3-step GramPE3 (0 D2H syncs, 0.99959 acc!)
    g_r1_c = (torch.randn(16, 1, generator=gen) @ torch.randn(1, 16 * 9, generator=gen)).view(16, 16, 3, 3)
    conv.weight.grad = g_r1_c
    o_sp.step()
    assert o_sp.pe_step_counts[3] == 2 and o_sp.pe_step_counts[2] == 0
    assert _select_pe_coeffs(0.01, "spatial")[0] == 2
    assert _select_pe_coeffs(0.01, "spatial", m_dim=16, n_dim=144)[0] == 3
    assert _select_pe_coeffs(0.01, "adaptive")[0] == 5
    assert _select_pe_coeffs(0.01, "adaptive", m_dim=128, n_dim=128)[0] == 4
    assert _select_pe_coeffs(0.01, "adaptive", m_dim=256, n_dim=256)[0] == 5
    # Verify fused S8 + baddbmm + mult_batch matches un-fused finish across b_sz=1,2 and transposed=True/False
    for shape_m in ((1, 16, 32), (2, 32, 16)):
        m_b = torch.randn(shape_m, generator=gen)
        mult_b = torch.tensor([-0.015, 0.022][: shape_m[0]]).view(shape_m[0], 1, 1)
        _, pr_a = _polar_express_prepare(m_b, smoothing=0.01, post_settle=True, need_pr=False)
        _, pr_b = _polar_express_prepare(m_b, smoothing=0.01, post_settle=True, need_pr=False)
        assert pr_a is not None and pr_b is not None
        out_fused = _polar_express_finish(pr_a, _select_pe_coeffs(0.0, "spatial")[1], mult_batch=mult_b)
        out_sep = _polar_express_finish(pr_b, _select_pe_coeffs(0.0, "spatial")[1]) * mult_b
        assert torch.allclose(out_fused, out_sep, atol=1e-6, rtol=1e-5)

    # 3. Bounce/margin-gated deep-critic d_depth_sc (16L 64-wide critic) + PE_5step_Amsel
    deep_d_pe = nn.Sequential(*[nn.Linear(32, 32, bias=False) for _ in range(12)])
    deep_d_leg = copy.deepcopy(deep_d_pe)
    rec_deep = UnifiedV20StepRecord()
    rec_deep.margin_initialized = True
    rec_deep.ema_margin = 0.20
    o_dp_pe = UnifiedV20Optimizer(
        [{"params": list(deep_d_pe.parameters()), "role": "critic", "lr": 0.021}],
        smoothing=0.0,
        h1_h4=False,
        h3_pe=True,
    )
    o_dp_pe.critic = deep_d_pe
    o_dp_pe.record = rec_deep
    o_dp_leg = UnifiedV20Optimizer(
        [{"params": list(deep_d_leg.parameters()), "role": "critic", "lr": 0.021}],
        smoothing=0.0,
        h1_h4=False,
        h3_pe=False,
    )
    o_dp_leg.critic = deep_d_leg
    o_dp_leg.record = rec_deep
    w0_deep = deep_d_pe[0].weight.detach().clone()
    for l_pe, l_leg in zip(deep_d_pe, deep_d_leg):
        g_l = torch.randn(32, 32, generator=gen)
        l_pe.weight.grad = g_l.clone()
        l_leg.weight.grad = g_l.clone()
    o_dp_pe.step()
    o_dp_leg.step()
    assert o_dp_pe.pe_step_counts[5] == 12
    dw_pe_early = float((deep_d_pe[0].weight.detach() - w0_deep).norm().item())
    dw_leg_early = float((deep_d_leg[0].weight.detach() - w0_deep).norm().item())
    # 3H-1: Deep non-spatial critics use unconditional 1/sqrt(n_deep/4) scaling & fused 5-step Quintic NS (exact parity!)
    assert abs(dw_pe_early - dw_leg_early) / max(dw_leg_early, 1e-8) < 1e-4, (
        f"3H-1 deep critic unconditional d_depth_sc parity mismatch: {dw_pe_early} vs {dw_leg_early}"
    )

    # Law 4.3 exact-deadband logistic margin saturation brake: 1.0 for ema_margin <= 8.2, damps cleanly above 8.2
    rec_deep.ema_margin = 10.0
    w1_deep = deep_d_pe[0].weight.detach().clone()
    for l_pe in deep_d_pe:
        l_pe.weight.grad = torch.randn(32, 32, generator=gen)
    o_dp_pe.step()
    dw_pe_sat = float((deep_d_pe[0].weight.detach() - w1_deep).norm().item())
    assert dw_pe_sat < dw_pe_early * 0.50, f"deep critic margin saturation damping missing: {dw_pe_sat} vs {dw_pe_early}"

    # 4. Power-Iter S6 deadband (s6_v): lazy-init when ||W||_F > tau*s6_scale yet sigma_1 <= 1.0, then skips S6!
    d_wide = nn.Conv2d(32, 64, 4, stride=2, padding=1, bias=False)
    with torch.no_grad():
        # Orthogonal rows with gain=0.8 -> sigma_1 = 0.8 << tau*s6_scale, while ||W||_F = 0.8*sqrt(64) = 6.4 >> tau*s6_scale!
        nn.init.orthogonal_(d_wide.weight.view(64, -1), gain=0.8)
    d_wide_leg = copy.deepcopy(d_wide)
    rec_s6 = UnifiedV20StepRecord()
    o_s6_pe = UnifiedV20Optimizer(
        [{"params": list(d_wide.parameters()), "role": "critic", "lr": 0.01}],
        smoothing=0.0,
        h1_h4=False,
        h3_pe=True,
    )
    o_s6_pe.critic = d_wide
    o_s6_pe.record = rec_s6
    o_s6_pe._conv_layouts.update(collect_conv_layouts([d_wide]))
    o_s6_leg = UnifiedV20Optimizer(
        [{"params": list(d_wide_leg.parameters()), "role": "critic", "lr": 0.01}],
        smoothing=0.0,
        h1_h4=False,
        h3_pe=False,
    )
    o_s6_leg.critic = d_wide_leg
    o_s6_leg.record = rec_s6
    o_s6_leg._conv_layouts.update(collect_conv_layouts([d_wide_leg]))
    for _ in range(5):
        g_w = torch.randn(d_wide.weight.shape, generator=gen)
        d_wide.weight.grad = g_w.clone()
        d_wide_leg.weight.grad = g_w.clone()
        o_s6_pe.step()
        o_s6_leg.step()
    assert "s6_v" in o_s6_pe.state[d_wide.weight]
    assert tuple(o_s6_pe.state[d_wide.weight]["s6_v"].shape) == (64,)
    assert o_s6_pe.s6_skipped_power_iter >= 4, f"expected >=4 power-iter S6 skips, got {o_s6_pe.s6_skipped_power_iter}"
    assert o_s6_leg.s6_skipped_power_iter == 0


def test_unified_v20_spec_o3_h6_event_probe_rng_fastpath_adabb_and_fresh_ckpt():
    """Spec O3: H6 event probe skips, det RNG fast-path, AdaBB boost, fail-closed schema-4, & fresh-process ckpt."""
    from particlegan._unified_v20.optimizer import _eval_probe_forward_fast

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # 1. Deterministic vs Stochastic RNG fast-path check (never mutates RNG in either case)
    class _DetG(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 2)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.fc(z)

    class _StochG(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 2)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.fc(z) + 0.05 * torch.randn_like(z[:, :2])

    det_g, stoch_g = _DetG(), _StochG()
    z_p = torch.randn(4, 4)
    det_cache: dict[int, bool] = {}
    rec_p = UnifiedV20StepRecord()
    rng0 = torch.get_rng_state()
    _eval_probe_forward_fast(det_g, (z_p,), {}, rec_p, det_cache)
    assert torch.equal(torch.get_rng_state(), rng0)
    assert det_cache[id(det_g)] is True
    _eval_probe_forward_fast(det_g, (z_p,), {}, rec_p, det_cache)
    assert torch.equal(torch.get_rng_state(), rng0)
    _eval_probe_forward_fast(stoch_g, (z_p,), {}, rec_p, det_cache)
    assert torch.equal(torch.get_rng_state(), rng0)
    assert det_cache[id(stoch_g)] is False

    # 2. End-to-end training across H1 + H3 + H6 skip/fire + s6_v boundaries:
    #    verify H6 probe skips happen, clock-free total_steps=50 vs 5000 is bit-exact,
    #    and fresh-process checkpoint continuation across the skip/fire boundary is bit-exact!
    with tempfile.TemporaryDirectory() as td:
        driver = Path(td) / "spec_o_ckpt_driver.py"
        ckpt_path = Path(td) / "ckpt.pt"
        full_path = Path(td) / "full.pt"
        res_path = Path(td) / "res.pt"
        driver.write_text(
            "\n".join(
                [
                    "import sys, torch",
                    "from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init",
                    "from experiments.forge.scaling_benchmark import DCGANCritic, DCGANGenerator",
                    "mode, ckpt_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]",
                    "torch.use_deterministic_algorithms(True)",
                    "torch.set_num_threads(1)",
                    "def make_t(total_steps=50):",
                    "    g = DCGANGenerator(16, 8, 16, 32)",
                    "    d = DCGANCritic(16, 16, 32)",
                    "    p = MoGParticlePrior(num_particles=16, z_dim=8, sigma=0.05)",
                    "    init.deterministic_orthogonal_(g, seed=11)",
                    "    init.deterministic_orthogonal_(d, seed=12)",
                    "    init.deterministic_orthogonal_(p, seed=13)",
                    "    # Scale one conv so ||W||_F > tau*s6_scale while sigma_1 <= 1.0 -> exercises s6_v across ckpt!",
                    "    with torch.no_grad():",
                    "        for m in d.modules():",
                    "            if isinstance(m, torch.nn.Conv2d) and m.weight.shape[0] >= 16:",
                    "                m.weight.mul_(2.2)",
                    "    rec = get_recipe('unified_v20').replace(z_dim=8, num_particles=16, prior_kind='mog', training_precision='float32', total_steps=total_steps)",
                    "    return GANTrainer(rec, g, d, prior=p, seed=0)",
                    "dr = torch.Generator().manual_seed(909)",
                    "batches = [torch.empty(8, 3, 16, 16).uniform_(-1.0, 1.0, generator=dr) for _ in range(44)]",
                    "if mode == 'full':",
                    "    tr = make_t(50)",
                    "    tr_long = make_t(5000)",
                    "    max_adabb = 1.0",
                    "    for i, b in enumerate(batches):",
                    "        tr.step(b)",
                    "        tr_long.step(b)",
                    "        max_adabb = max(max_adabb, float(tr.opt_g._h6_adabb_boost))",
                    "        if i == 37:",
                    "            torch.save(tr.state_dict(), ckpt_p)",
                    "    assert max_adabb > 1.0, f'expected AdaBB headroom boost > 1.0, got {max_adabb}'",
                    "    assert tr.opt_g.h6_probes_skipped >= 3, f'expected >=3 H6 skips, got {tr.opt_g.h6_probes_skipped}'",
                    "    assert tr.opt_d.s6_skipped_power_iter > 0, f'expected s6_v skips, got {tr.opt_d.s6_skipped_power_iter}'",
                    "    for k in tr.G.state_dict():",
                    "        assert torch.equal(tr.G.state_dict()[k], tr_long.G.state_dict()[k]), f'clockfree G {k}'",
                    "    for k in tr.D.state_dict():",
                    "        assert torch.equal(tr.D.state_dict()[k], tr_long.D.state_dict()[k]), f'clockfree D {k}'",
                    "    torch.save({'G': tr.G.state_dict(), 'D': tr.D.state_dict(), 'prior': tr.prior.state_dict(), 'opt_g': tr.opt_g.state_dict(), 'opt_d': tr.opt_d.state_dict()}, out_p)",
                    "else:",
                    "    tr = make_t(50)",
                    "    tr.load_state_dict(torch.load(ckpt_p, weights_only=False))",
                    "    for b in batches[38:]:",
                    "        tr.step(b)",
                    "    torch.save({'G': tr.G.state_dict(), 'D': tr.D.state_dict(), 'prior': tr.prior.state_dict(), 'opt_g': tr.opt_g.state_dict(), 'opt_d': tr.opt_d.state_dict()}, out_p)",
                ]
            ),
            encoding="utf-8",
        )
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO_ROOT))
        for m, out_p in (("full", full_path), ("resume", res_path)):
            subprocess.run([sys.executable, str(driver), m, str(ckpt_path), str(out_p)], check=True, env=env)
        p_full = torch.load(full_path, weights_only=False)
        p_res = torch.load(res_path, weights_only=False)
        for key in ("G", "D", "prior", "opt_g", "opt_d"):
            _assert_state_equal(p_full[key], p_res[key], f"spec_o_fresh_ckpt.{key}")

        # 3. Fail-closed schema-4 rejection checks on opt_g & opt_d checkpoints
        g_chk = DCGANGenerator(16, 8, 16, 32)
        d_chk = DCGANCritic(16, 16, 32)
        pr_chk = MoGParticlePrior(num_particles=16, z_dim=8, sigma=0.05)
        rec_chk = get_recipe("unified_v20").replace(z_dim=8, num_particles=16, prior_kind="mog", training_precision="float32")
        og_chk, od_chk = rec_chk.make_optimizers(g_chk, d_chk, pr_chk)
        sd_g = p_full["opt_g"]
        sd_d = p_full["opt_d"]
        assert sd_g["unified_v20_equil"]["schema"] == 4
        assert sd_d["unified_v20_equil"]["schema"] == 4

        bad_cases = []
        c_schema3 = copy.deepcopy(sd_g)
        c_schema3["unified_v20_equil"]["schema"] = 3
        bad_cases.append((og_chk, c_schema3, "schema=3"))

        c_flag = copy.deepcopy(sd_g)
        c_flag["unified_v20_equil"]["h1_h4"] = False
        bad_cases.append((og_chk, c_flag, "h1_h4 mismatch"))

        c_sk = copy.deepcopy(sd_g)
        c_sk["unified_v20_equil"]["h1_prev_sketch"] = [0.0] * 10
        bad_cases.append((og_chk, c_sk, "bad h1_prev_sketch len"))

        # R3.1 raised h6_adabb_boost ceiling to 16.0: accept 2.5 & 16.0, fail-closed on >16.0 and <1.0
        c_adabb_ok = copy.deepcopy(sd_g)
        c_adabb_ok["unified_v20_equil"]["h6_adabb_boost"] = 2.5
        og_chk.load_state_dict(c_adabb_ok)
        assert math.isclose(og_chk._h6_adabb_boost, 2.5, abs_tol=1e-9)

        c_adabb = copy.deepcopy(sd_g)
        c_adabb["unified_v20_equil"]["h6_adabb_boost"] = 16.5
        bad_cases.append((og_chk, c_adabb, "out-of-range h6_adabb_boost > 16.0"))

        c_adabb_lo = copy.deepcopy(sd_g)
        c_adabb_lo["unified_v20_equil"]["h6_adabb_boost"] = 0.9
        bad_cases.append((og_chk, c_adabb_lo, "out-of-range h6_adabb_boost < 1.0"))

        c_dtype = copy.deepcopy(sd_g)
        for st_v in c_dtype["state"].values():
            if "h1_m_buf" in st_v:
                st_v["h1_m_buf"] = st_v["h1_m_buf"].float()
                break
        bad_cases.append((og_chk, c_dtype, "FP32 h1_m_buf"))

        c_s6 = copy.deepcopy(sd_d)
        for st_v in c_s6["state"].values():
            if "s6_v" in st_v:
                st_v["s6_v"] = torch.ones(3, dtype=torch.float32)
                break
        bad_cases.append((od_chk, c_s6, "bad s6_v length"))

        for opt_t, bad_sd, desc in bad_cases:
            try:
                opt_t.load_state_dict(bad_sd)
            except ValueError:
                pass
            else:
                raise AssertionError(f"fail-closed schema-4 failed to reject: {desc}")


def test_unified_v20_full_spec_o_and_p_and_zerosync_fresh_ckpt_and_clockfree():
    """Integrated v20-full contract: Spec O + Spec P + #25 zero-sync O2/P1-P5 + fresh-process continuation."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # 1. O2 branchless GPU K=1 direction_blend projection: 0 syncs during projection, exact non-ascent,
    #    lazy 0-d accumulator flush on property access & state_dict round-trip.
    p_param = nn.Parameter(torch.tensor([[1.5, -0.7], [0.4, 2.1]], dtype=torch.float32))
    opt_k1 = UnifiedV20Optimizer(
        [dict(params=[p_param], lr=0.05, betas=(0.9, 0.999), role="generator", algorithm="unified_equil")],
        direction_blend=True,
        h1_h4=False,
        h3_pe=False,
        h6_event=False,
    )
    # Build momentum along (+1, +1) over 3 steps, then flip gradient to (-0.1, -0.1) so momentum
    # displacement conflicts with current gradient (dot > 0) and activates K=1 branchless projection.
    for _ in range(3):
        p_param.grad = torch.ones_like(p_param)
        opt_k1.bind_protected_from_grads(exact_single=False)
        opt_k1.step()

    p_before = p_param.detach().clone()
    n0_vec = -0.1 * torch.ones_like(p_param)
    p_param.grad = n0_vec.clone()
    opt_k1.bind_protected_from_grads(exact_single=False)
    assert opt_k1._protected is not None and opt_k1._protected.shape[0] == 1
    opt_k1.step()
    disp = (p_param.detach() - p_before).reshape(-1).double()
    dot_after = float((n0_vec.reshape(-1).double() * disp).sum().item())
    assert dot_after <= 1e-6, f"O2 branchless K=1 violated non-ascent: <n0, d> = {dot_after}"
    assert opt_k1._pending_k1_cg is not None, "expected lazy K=1 GPU accumulators before flush"
    cg_stats = opt_k1.constraint_geometry_stats
    db_stats = opt_k1.direction_blend_stats
    assert opt_k1._pending_k1_cg is None, "property access must flush lazy K=1 accumulators"
    assert cg_stats["projected_steps"] >= 1, f"expected projected_steps >= 1, got {cg_stats}"
    assert db_stats["conflict_steps"] >= 1, f"expected conflict_steps >= 1, got {db_stats}"
    assert db_stats["blended_steps"] >= 1, f"expected blended_steps >= 1, got {db_stats}"
    assert cg_stats["max_derivative_before"] > 0.0
    assert cg_stats["max_derivative_after"] <= 1e-6
    assert db_stats["retained_norm_ratio_sum"] >= 0.0
    sd_k1 = opt_k1.state_dict()
    opt_k1_re = UnifiedV20Optimizer(
        [dict(params=[nn.Parameter(torch.zeros_like(p_param))], lr=0.05, betas=(0.9, 0.999), role="generator", algorithm="unified_equil")],
        direction_blend=True,
        h1_h4=False,
        h3_pe=False,
        h6_event=False,
    )
    opt_k1_re.load_state_dict(sd_k1)
    assert opt_k1_re.constraint_geometry_stats == cg_stats
    assert opt_k1_re.direction_blend_stats == db_stats

    # 2. P1-P5 + L2656 gate on 2D non-full-table ring16 (P=1024, B=64):
    #    prior.py steady-state <= 1.2 syncs/step, 0 unique/nonzero in prior.py, 0 spurious prior opt_g state.
    g_r = SimpleMLPGenerator(z_dim=2, hidden_dim=64, n_hidden=2, out_dim=2)
    d_r = SimpleMLPDiscriminator(in_dim=2, hidden_dim=64, n_hidden=2, fourier=2)
    pr_r = MoGParticlePrior(num_particles=1024, z_dim=2, sigma=0.05)
    init.deterministic_orthogonal_(g_r, seed=21)
    init.deterministic_orthogonal_(d_r, seed=22)
    init.deterministic_orthogonal_(pr_r, seed=23)
    rec_r = get_recipe("unified_v20").replace(
        z_dim=2, num_particles=1024, prior_kind="mog", training_precision="float32", total_steps=50
    )
    tr_r = GANTrainer(rec_r, g_r, d_r, prior=pr_r, seed=0)
    dr_r = torch.Generator().manual_seed(77)

    def _ring_batch(b: int = 64) -> torch.Tensor:
        ang = (torch.randint(0, 16, (b,), generator=dr_r).float() / 16.0) * (2.0 * math.pi)
        return torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1) * 4.0 + 0.08 * torch.randn(b, 2, generator=dr_r)

    for _ in range(12):
        tr_r.step(_ring_batch())
    st_pr = tr_r.opt_g.state.get(pr_r.z, {})
    assert int(st_pr.get("step", 0)) == 12, (
        f"Part B pullback prior update must record exact opt_g.state[prior.z]['step']==12 (views.py:670), got {st_pr}"
    )
    assert set(st_pr.keys()) == {"step"}, (
        f"L2656 gate must not spuriously allocate zero-grad tensor state into opt_g.state[prior.z], got {set(st_pr.keys())}"
    )

    prior_syncs = 0
    prior_dyn_ops = 0
    orig_item, orig_tolist, orig_bool = torch.Tensor.item, torch.Tensor.tolist, torch.Tensor.__bool__
    orig_nonzero, orig_unique = torch.nonzero, torch.unique
    orig_t_nonzero, orig_t_unique = torch.Tensor.nonzero, torch.Tensor.unique

    def _rec_prior(kind: str) -> None:
        nonlocal prior_syncs, prior_dyn_ops
        f = inspect.currentframe()
        try:
            f = f.f_back.f_back if (f is not None and f.f_back is not None) else None
            while f is not None:
                fn = f.f_code.co_filename
                if "particlegan/" in fn and not fn.endswith("torch/__init__.py"):
                    if "_unified_v20/prior.py" in fn:
                        prior_syncs += 1
                        if kind in ("nonzero", "unique", "t.nonzero", "t.unique"):
                            prior_dyn_ops += 1
                    return
                f = f.f_back
        finally:
            del f

    # Guard against re-entrant counting when a prior test leaves a TorchFunctionMode
    # (e.g. torch.set_default_device('cpu')) on PyTorch's mode stack.
    in_sync_wrap = 0

    def _wrap_sync(kind: str, orig_fn: Any) -> Any:
        def _wrapped(*a: Any, **kw: Any) -> Any:
            nonlocal in_sync_wrap
            if in_sync_wrap == 0:
                _rec_prior(kind)
            in_sync_wrap += 1
            try:
                return orig_fn(*a, **kw)
            finally:
                in_sync_wrap -= 1

        return _wrapped

    torch.Tensor.item = _wrap_sync("item", orig_item)  # type: ignore[method-assign]
    torch.Tensor.tolist = _wrap_sync("tolist", orig_tolist)  # type: ignore[method-assign]
    torch.Tensor.__bool__ = _wrap_sync("bool", orig_bool)  # type: ignore[method-assign]
    torch.nonzero = _wrap_sync("nonzero", orig_nonzero)
    torch.unique = _wrap_sync("unique", orig_unique)
    torch.Tensor.nonzero = _wrap_sync("t.nonzero", orig_t_nonzero)  # type: ignore[method-assign]
    torch.Tensor.unique = _wrap_sync("t.unique", orig_t_unique)  # type: ignore[method-assign]
    try:
        n_meas = 8
        for _ in range(n_meas):
            tr_r.step(_ring_batch())
    finally:
        torch.Tensor.item, torch.Tensor.tolist, torch.Tensor.__bool__ = orig_item, orig_tolist, orig_bool  # type: ignore[method-assign]
        torch.nonzero, torch.unique = orig_nonzero, orig_unique
        torch.Tensor.nonzero, torch.Tensor.unique = orig_t_nonzero, orig_t_unique  # type: ignore[method-assign]
    assert prior_dyn_ops == 0, f"P3/P4/P5 must eliminate all nonzero/unique in prior.py, saw {prior_dyn_ops}"
    assert (prior_syncs / float(n_meas)) <= 1.5, f"expected <=1.5 syncs/step in prior.py, got {prior_syncs / float(n_meas):.2f}"
    assert int(tr_r.opt_g.state.get(pr_r.z, {}).get("step", 0)) == 12 + n_meas

    # Negative control: frozen prior (prior_update='frozen') must keep optimizer_updates['prior'] == 0!
    g_fr = SimpleMLPGenerator(z_dim=2, hidden_dim=32, n_hidden=2, out_dim=2)
    d_fr = SimpleMLPDiscriminator(in_dim=2, hidden_dim=32, n_hidden=2, fourier=2)
    pr_fr = MoGParticlePrior(num_particles=64, z_dim=2, sigma=0.05)
    rec_fr = get_recipe("unified_v20").replace(
        z_dim=2, num_particles=64, prior_kind="mog", prior_update="frozen", training_precision="float32", total_steps=50
    )
    tr_fr = GANTrainer(rec_fr, g_fr, d_fr, prior=pr_fr, seed=0)
    for _ in range(3):
        tr_fr.step(_ring_batch())
    assert int(tr_fr.opt_g.state.get(pr_fr.z, {}).get("step", 0)) == 0, "frozen prior must keep step == 0"

    # 3. Integrated v20-full fresh-process checkpoint continuation + clock-free + zero-forbidden-primitives
    #    exercising Spec O (HBSM + Wiener + PE + S8 + s6_v + H6 skip/fire + O1/O2) AND
    #    Spec P (H2 Hill-Cap + H5 skip/fire boundary + iterative _verify_critic) together!
    with tempfile.TemporaryDirectory() as td:
        driver = Path(td) / "v20_full_ckpt_driver.py"
        ckpt_dc = Path(td) / "ckpt_dc.pt"
        full_dc = Path(td) / "full_dc.pt"
        res_dc = Path(td) / "res_dc.pt"
        ckpt_2d = Path(td) / "ckpt_2d.pt"
        full_2d = Path(td) / "full_2d.pt"
        res_2d = Path(td) / "res_2d.pt"
        driver.write_text(
            "\n".join(
                [
                    "import gc, math, sys, weakref, torch",
                    "from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init",
                    "from experiments.forge.scaling_benchmark import DCGANCritic, DCGANGenerator",
                    "from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator",
                    "mode, kind, ckpt_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]",
                    "torch.use_deterministic_algorithms(True)",
                    "torch.set_num_threads(1)",
                    "def _forbid(name):",
                    "    def _boom(*a, **kw):",
                    "        raise AssertionError(f'forbidden primitive invoked: {name}')",
                    "    return _boom",
                    "torch.autograd.grad = _forbid('autograd.grad')",
                    "torch.linalg.svd = _forbid('linalg.svd')",
                    "torch.linalg.svdvals = _forbid('linalg.svdvals')",
                    "torch.linalg.eigh = _forbid('linalg.eigh')",
                    "torch.linalg.eigvalsh = _forbid('linalg.eigvalsh')",
                    "torch.linalg.pinv = _forbid('linalg.pinv')",
                    "torch.linalg.lstsq = _forbid('linalg.lstsq')",
                    "if kind == 'dcgan':",
                    "    def make_t(total_steps=50):",
                    "        g = DCGANGenerator(16, 8, 16, 32)",
                    "        d = DCGANCritic(16, 16, 32)",
                    "        p = MoGParticlePrior(num_particles=16, z_dim=8, sigma=0.05)",
                    "        init.deterministic_orthogonal_(g, seed=31)",
                    "        init.deterministic_orthogonal_(d, seed=32)",
                    "        init.deterministic_orthogonal_(p, seed=33)",
                    "        with torch.no_grad():",
                    "            for m in d.modules():",
                    "                if isinstance(m, torch.nn.Conv2d) and m.weight.shape[0] >= 16:",
                    "                    m.weight.mul_(2.2)",
                    "        rec = get_recipe('unified_v20').replace(z_dim=8, num_particles=16, prior_kind='mog', training_precision='float32', total_steps=total_steps)",
                    "        return GANTrainer(rec, g, d, prior=p, seed=0)",
                    "    dr = torch.Generator().manual_seed(909)",
                    "    batches = [torch.empty(8, 3, 16, 16).uniform_(-1.0, 1.0, generator=dr) for _ in range(44)]",
                    "    split_idx = 37",
                    "    def _arm_h5(tr):",
                    "        rec_d = tr.opt_d.record",
                    "        rec_d.ema_push_res = 0.02",
                    "        rec_d.p_mem = 0.0",
                    "        rec_d.ema_grad_sq = 0.01",
                    "        rec_d.grad_sq_initialized = True",
                    "        rec_d.margin_initialized = False",
                    "        rec_d.d_action_acc = 0.0",
                    "        rec_d.d_amort_count = 0.0",
                    "else:",
                    "    def make_t(total_steps=50):",
                    "        g = SimpleMLPGenerator(z_dim=2, hidden_dim=64, n_hidden=2, out_dim=2)",
                    "        d = SimpleMLPDiscriminator(in_dim=2, hidden_dim=64, n_hidden=2, fourier=2)",
                    "        p = MoGParticlePrior(num_particles=600, z_dim=2, sigma=0.05)",
                    "        init.deterministic_orthogonal_(g, seed=41)",
                    "        init.deterministic_orthogonal_(d, seed=42)",
                    "        init.deterministic_orthogonal_(p, seed=43)",
                    "        rec = get_recipe('unified_v20').replace(z_dim=2, num_particles=600, prior_kind='mog', training_precision='float32', total_steps=total_steps)",
                    "        return GANTrainer(rec, g, d, prior=p, seed=0)",
                    "    dr = torch.Generator().manual_seed(808)",
                    "    batches = []",
                    "    for _ in range(28):",
                    "        ang = (torch.randint(0, 16, (64,), generator=dr).float() / 16.0) * (2.0 * math.pi)",
                    "        batches.append(torch.stack((torch.cos(ang), torch.sin(ang)), dim=-1) * 4.0 + 0.08 * torch.randn(64, 2, generator=dr))",
                    "    split_idx = 21",
                    "    def _arm_h5(tr):",
                    "        rec_d = tr.opt_d.record",
                    "        rec_d.ema_push_res = 0.02",
                    "        rec_d.p_mem = 0.0",
                    "        rec_d.ema_grad_sq = 0.01",
                    "        rec_d.grad_sq_initialized = True",
                    "        rec_d.margin_initialized = False",
                    "        rec_d.d_action_acc = 0.0",
                    "        rec_d.d_amort_count = 0.0",
                    "if mode == 'full':",
                    "    tr = make_t(50)",
                    "    tr_long = make_t(5000)",
                    "    h5_skips = 0",
                    "    h5_amort_fires = 0",
                    "    for i, b in enumerate(batches):",
                    "        if i == split_idx - 2:",
                    "            _arm_h5(tr)",
                    "            _arm_h5(tr_long)",
                    "        elif i > split_idx - 2:",
                    "            tr.opt_d.record.ema_push_res = 0.02",
                    "            tr_long.opt_d.record.ema_push_res = 0.02",
                    "        out_i = tr.step(b, collect_stats=(i >= split_idx - 2))",
                    "        tr_long.step(b)",
                    "        if i >= split_idx - 2:",
                    "            pstats = out_i['penalty_stats']",
                    "            if bool(pstats.get('fwad_skipped', False)):",
                    "                assert float(tr.opt_d.record.d_amort_count) >= 1.0",
                    "                h5_skips += 1",
                    "            elif float(pstats.get('w_acc', 0.0)) >= 2.0:",
                    "                h5_amort_fires += 1",
                    "        if i == split_idx:",
                    "            assert float(tr.opt_d.record.d_amort_count) >= 1.0, f'expected mid-cycle H5 skip at ckpt boundary on {kind}'",
                    "            torch.save(tr.state_dict(), ckpt_p)",
                    "    assert h5_skips >= 2, f'expected H5 fwad_skipped >= 2 on {kind}, got {h5_skips}'",
                    "    assert h5_amort_fires >= 1, f'expected amortized H5 w_acc>=2 fire on {kind}, got {h5_amort_fires}'",
                    "    if kind == 'dcgan':",
                    "        assert tr.opt_g.h6_probes_skipped >= 2, f'expected H6 skips >= 2, got {tr.opt_g.h6_probes_skipped}'",
                    "        assert tr.opt_d.s6_skipped_power_iter > 0, f'expected s6_v skips > 0'",
                    "    else:",
                    "        assert int(tr.opt_g.state.get(tr.prior.z, {}).get('step', 0)) == len(batches), 'prior optimizer step count mismatch'",
                    "        assert set(tr.opt_g.state[tr.prior.z].keys()) == {'step'}, 'unexpected tensor state in opt_g.state[prior.z]'",
                    "    for k in tr.G.state_dict():",
                    "        assert torch.equal(tr.G.state_dict()[k], tr_long.G.state_dict()[k]), f'clockfree G {kind} {k}'",
                    "    for k in tr.D.state_dict():",
                    "        assert torch.equal(tr.D.state_dict()[k], tr_long.D.state_dict()[k]), f'clockfree D {kind} {k}'",
                    "    for k, v in tr.prior.state_dict().items():",
                    "        v2 = tr_long.prior.state_dict()[k]",
                    "        assert (torch.equal(v, v2) if isinstance(v, torch.Tensor) else v == v2), f'clockfree prior {kind} {k}'",
                    "    payload = {'G': tr.G.state_dict(), 'D': tr.D.state_dict(), 'prior': tr.prior.state_dict(), 'opt_g': tr.opt_g.state_dict(), 'opt_d': tr.opt_d.state_dict()}",
                    "    if hasattr(tr.prior_regularizer, 'state_dict'):",
                    "        payload['prior_reg'] = tr.prior_regularizer.state_dict()",
                    "    torch.save(payload, out_p)",
                    "    # Verify zero reference cycle in iterative _verify_critic (immediate GC on del).",
                    "    d_ref = weakref.ref(tr.D)",
                    "    del tr, tr_long",
                    "    gc.collect()",
                    "    assert d_ref() is None, f'critic leaked reference cycle on {kind}'",
                    "else:",
                    "    tr = make_t(50)",
                    "    tr.load_state_dict(torch.load(ckpt_p, weights_only=False))",
                    "    for b in batches[split_idx + 1:]:",
                    "        tr.opt_d.record.ema_push_res = 0.02",
                    "        tr.step(b)",
                    "    payload = {'G': tr.G.state_dict(), 'D': tr.D.state_dict(), 'prior': tr.prior.state_dict(), 'opt_g': tr.opt_g.state_dict(), 'opt_d': tr.opt_d.state_dict()}",
                    "    if hasattr(tr.prior_regularizer, 'state_dict'):",
                    "        payload['prior_reg'] = tr.prior_regularizer.state_dict()",
                    "    torch.save(payload, out_p)",
                ]
            ),
            encoding="utf-8",
        )
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO_ROOT))
        for kind, ckpt_p, full_p, res_p in (
            ("dcgan", ckpt_dc, full_dc, res_dc),
            ("ring2d", ckpt_2d, full_2d, res_2d),
        ):
            for mode_name, out_p in (("full", full_p), ("resume", res_p)):
                proc = subprocess.run(
                    [sys.executable, str(driver), mode_name, kind, str(ckpt_p), str(out_p)],
                    capture_output=True,
                    text=True,
                    env=env,
                )
                assert proc.returncode == 0, f"v20-full {kind}/{mode_name} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            p_full = torch.load(full_p, weights_only=False)
            p_res = torch.load(res_p, weights_only=False)
            for key in p_full:
                _assert_state_equal(p_full[key], p_res[key], f"v20_full_fresh_ckpt.{kind}.{key}")


def test_unified_v20_phase3b_r2_bounce_annihilator_and_r3_symmetric_h6_fresh_ckpt():
    """Phase 3B R2+R3: m_prev pure bounce annihilation, stride-sketch 50-decade parity, & R3 H6 boosted skips + fresh ckpt."""
    from particlegan._unified_v20.optimizer import _h1_pre_step_batch, _h1_step_update, _h1_step_update_batch

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(202638)

    # 1. R2 pure period-2 bounce annihilation: m_prev_u opposes g_t so (1 - 0.45)*g_u + 0.45*m_prev_u ~ 0.10*g_u!
    v_bnc = torch.randn(32, 32, generator=gen)
    v_bnc = v_bnc / v_bnc.norm()
    p_b1 = nn.Parameter(torch.zeros(32, 32))
    p_b2 = nn.Parameter(torch.zeros(32, 32))
    st_b1: dict[str, object] = {}
    st_b2: dict[str, object] = {}
    u_ratio_last = 1.0
    for t in range(12):
        g_t = (1.0 if (t % 2 == 0) else -1.0) * v_bnc
        _, _, _, _, gm_map, mf_map, mn_map = _h1_pre_step_batch([(p_b1, g_t, st_b1)])
        gn_t = g_t.norm()
        res_batch, u_mod_b = _h1_step_update_batch(
            [(p_b1, g_t, gn_t, st_b1)], gm_map, mf_map, mn_map, shock_reset=False, alpha_t=-0.45
        )
        u_b, chi_b, _ = res_batch[id(p_b1)]
        ok_t = torch.tensor(True)
        u_s, chi_s, u_mod_s = _h1_step_update(
            st_b2, p_b2, g_t, g_t.abs().amax(), gn_t, ok_t, ok_t, shock_reset=False, alpha_t=-0.45
        )
        assert u_mod_b == u_mod_s
        assert torch.allclose(u_b, u_s, atol=5e-5, rtol=1e-3)
        assert torch.allclose(chi_b, chi_s, atol=1e-4, rtol=1e-3)
        if t >= 6:
            u_ratio_last = float(u_b.norm().item() / gn_t.item())
    assert u_ratio_last < 0.20, f"R2 m_prev bounce annihilator failed to attenuate pure (-1)^t flip: ratio={u_ratio_last}"

    # 2. R2 stride-sampled H1 CountSketch (numel = 131,072 > 65,536) preserves exact 50-decade scale parity!
    g_big_seq = [torch.randn(512, 256, generator=gen) for _ in range(4)]
    w_big0 = torch.randn(512, 256, generator=gen) * 0.02
    c1_by_sc = {}
    ce_by_sc = {}
    for sc in (1e-25, 1.0, 1e25):
        p_big = nn.Parameter(w_big0.clone())
        o_big = UnifiedV20Optimizer([p_big], lr=0.01, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=True, h3_pe=True)
        for gt in g_big_seq:
            p_big.grad = gt * sc
            o_big.step()
        c1_by_sc[sc] = o_big._h1_ema_c1
        ce_by_sc[sc] = o_big._h1_ema_cema
    for sc in (1e-25, 1e25):
        assert math.isclose(c1_by_sc[sc], c1_by_sc[1.0], abs_tol=1e-4), f"stride sketch c1 mismatch at {sc}"
        assert math.isclose(ce_by_sc[sc], ce_by_sc[1.0], abs_tol=1e-4), f"stride sketch ce mismatch at {sc}"

    # 3. R3 symmetric H6 under-stepping boost (>1.50 <=16.0), skips while boosted, pre-flush skip, & fresh-process ckpt!
    with tempfile.TemporaryDirectory() as td:
        driver = Path(td) / "r3_h6_ckpt_driver.py"
        ckpt_p = Path(td) / "ckpt.pt"
        full_p = Path(td) / "full.pt"
        res_p = Path(td) / "res.pt"
        driver.write_text(
            "\n".join(
                [
                    "import sys, torch",
                    "import torch.nn as nn",
                    "from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init",
                    "mode, ckpt_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]",
                    "torch.use_deterministic_algorithms(True)",
                    "torch.set_num_threads(1)",
                    "class _SmoothG(nn.Module):",
                    "    def __init__(self):",
                    "        super().__init__()",
                    "        self.net = nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 8), nn.Tanh())",
                    "    def forward(self, z):",
                    "        return 0.45 * self.net(z)",
                    "class _SmoothD(nn.Module):",
                    "    def __init__(self):",
                    "        super().__init__()",
                    "        self.net = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 1))",
                    "    def forward(self, x):",
                    "        return self.net(x)",
                    "def make_t():",
                    "    g = _SmoothG()",
                    "    d = _SmoothD()",
                    "    p = MoGParticlePrior(num_particles=16, z_dim=8, sigma=0.05)",
                    "    init.deterministic_orthogonal_(g, seed=51)",
                    "    init.deterministic_orthogonal_(d, seed=52)",
                    "    init.deterministic_orthogonal_(p, seed=53)",
                    "    rec = get_recipe('unified_v20').replace(z_dim=8, num_particles=16, prior_kind='mog', training_precision='float32', total_steps=60)",
                    "    return GANTrainer(rec, g, d, prior=p, seed=0)",
                    "dr = torch.Generator().manual_seed(4242)",
                    "batches = [torch.randn(16, 8, generator=dr) * 1.0 + 2.0 for _ in range(25)]",
                    "split_i = 10",
                    "if mode == 'full':",
                    "    tr = make_t()",
                    "    max_boost = 1.0",
                    "    skips_while_boosted = 0",
                    "    for i, b in enumerate(batches):",
                    "        prev_sk = tr.opt_g.h6_probes_skipped",
                    "        tr.step(b)",
                    "        b_cur = float(tr.opt_g._h6_adabb_boost)",
                    "        max_boost = max(max_boost, b_cur)",
                    "        if tr.opt_g.h6_probes_skipped > prev_sk and b_cur > 1.50:",
                    "            skips_while_boosted += 1",
                    "        if i == split_i:",
                    "            assert b_cur > 1.50, f'expected under-stepping boost > 1.50 at ckpt split, got {b_cur}'",
                    "            torch.save(tr.state_dict(), ckpt_path)",
                    "    assert 1.50 < max_boost <= 16.0 + 1e-6, f'expected R3 boost in (1.5, 16.0], got {max_boost}'",
                    "    assert skips_while_boosted >= 3, f'expected >=3 H6 skips while boosted > 1.50, got {skips_while_boosted}'",
                    "    # Verify immediate reset to 1.0 when on-manifold (ema_push_res <= 0.18)",
                    "    tr.opt_d.record.ema_push_res = 0.0",
                    "    tr.step(batches[-1])",
                    "    assert tr.opt_g._h6_adabb_boost == 1.0, f'boost failed to reset on-manifold: {tr.opt_g._h6_adabb_boost}'",
                    "    torch.save({'G': tr.G.state_dict(), 'D': tr.D.state_dict(), 'opt_g': tr.opt_g.state_dict(), 'opt_d': tr.opt_d.state_dict()}, out_path)",
                    "else:",
                    "    tr = make_t()",
                    "    tr.load_state_dict(torch.load(ckpt_path, weights_only=False))",
                    "    for b in batches[split_i + 1:]:",
                    "        tr.step(b)",
                    "    tr.opt_d.record.ema_push_res = 0.0",
                    "    tr.step(batches[-1])",
                    "    torch.save({'G': tr.G.state_dict(), 'D': tr.D.state_dict(), 'opt_g': tr.opt_g.state_dict(), 'opt_d': tr.opt_d.state_dict()}, out_path)",
                ]
            ),
            encoding="utf-8",
        )
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO_ROOT))
        for m_name, o_path in (("full", full_p), ("resume", res_p)):
            proc = subprocess.run([sys.executable, str(driver), m_name, str(ckpt_p), str(o_path)], capture_output=True, text=True, env=env)
            assert proc.returncode == 0, f"r3_h6 {m_name} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        pf = torch.load(full_p, weights_only=False)
        pr = torch.load(res_p, weights_only=False)
        for k in pf:
            _assert_state_equal(pf[k], pr[k], f"r3_h6_fresh_ckpt.{k}")


def test_unified_v20_phase3c_c1_grampe3_c2_wide_h1_c3_weyl_s6_and_fresh_ckpt(monkeypatch):
    """Phase 3C C1+C2+C3+C6.3: GramPE3 exactness/70-dec/addmm_, 1KB wide-H1 gate, Weyl s6_sig_ub, 0-sync m<=128, & ckpt."""
    import particlegan._unified_v20.optimizer as o20
    from particlegan._unified_v20.optimizer import (
        _PE_3STEP_COEFFS,
        _polar_express_finish,
        _polar_express_prepare,
        collect_conv_layouts,
    )

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(2026310)

    # 1. C1 + D2a GramPE3 guard (m_dim >= 128 and n_dim >= 3*m_dim):
    #    - Small m_dim < 128 stays on lower-op baddbmm (use_gram_pe=False)
    #    - Wide m_dim >= 128 & n_dim >= 3*m_dim routes to GramPE3, matches direct PE3, direct addmm_, & 70-decade invariance!
    _, pr_small = _polar_express_prepare(
        torch.randn(1, 16, 144, generator=gen), smoothing=0.01, post_settle=True, need_pr=False
    )
    assert pr_small is not None and pr_small["use_gram_pe"] is False, "D2a must keep m_dim < 128 on lower-op baddbmm"

    for shape_g in ((1, 128, 384), (2, 128, 384), (1, 384, 128)):
        m_in = torch.randn(shape_g, generator=gen)
        mult_b = torch.tensor([-0.018, 0.023][: shape_g[0]]).view(shape_g[0], 1, 1)
        s_in = torch.full((shape_g[0],), 0.01)
        frob_in = m_in.flatten(1).norm(dim=1)

        _, pr_gram = _polar_express_prepare(
            m_in, smoothing=s_in, post_settle=True, need_pr=False, precomputed_frob=frob_in, frob_verified=True
        )
        _, pr_direct = _polar_express_prepare(m_in, smoothing=s_in, post_settle=True, need_pr=False)
        assert pr_gram is not None and pr_direct is not None
        assert pr_gram["use_gram_pe"] is True
        pr_direct["use_gram_pe"] = False  # Force explicit X-space 3-step PE reference
        out_gram = _polar_express_finish(pr_gram, _PE_3STEP_COEFFS, mult_batch=mult_b)
        out_direct = _polar_express_finish(pr_direct, _PE_3STEP_COEFFS, mult_batch=mult_b)
        assert out_gram is not None and out_direct is not None
        assert torch.allclose(out_gram, out_direct, atol=1e-5, rtol=1e-4), f"GramPE3 mismatch for {shape_g}"

        if shape_g[0] == 1:
            # Verify direct addmm_ zero-alloc apply matches explicit p + out_gram for both needs_t=False and True
            needs_t = shape_g[1] > shape_g[2]
            mat_canon = m_in[0].T if needs_t else m_in[0]
            p_ref = torch.randn_like(m_in[0])
            p_dir = p_ref.clone()
            _, pr_d1 = _polar_express_prepare(
                mat_canon.unsqueeze(0),
                smoothing=s_in,
                post_settle=True,
                need_pr=False,
                precomputed_frob=frob_in,
                frob_verified=True,
            )
            assert pr_d1 is not None
            ret_dir = _polar_express_finish(
                pr_d1, _PE_3STEP_COEFFS, mult_batch=mult_b, direct_apply_param=p_dir, direct_needs_t=needs_t
            )
            assert ret_dir is None
            p_ref.add_(out_gram[0])
            assert torch.allclose(p_dir, p_ref, atol=1e-5, rtol=1e-4), f"direct addmm_ mismatch needs_t={needs_t}"

    # 70-decade scale invariance on GramPE3 (1e-35 vs 1.0 vs 1e+35)
    m_dec = torch.randn(1, 128, 384, generator=gen)
    outs_70 = {}
    for sc in (1e-35, 1.0, 1e35):
        _, pr_s = _polar_express_prepare(m_dec * sc, smoothing=0.0, post_settle=True, need_pr=False)
        assert pr_s is not None and pr_s["use_gram_pe"] is True
        outs_70[sc] = _polar_express_finish(pr_s, _PE_3STEP_COEFFS)
    for sc in (1e-35, 1e35):
        assert torch.allclose(outs_70[sc], outs_70[1.0], atol=1e-5, rtol=1e-4), f"70-decade GramPE3 failed at {sc}"

    # 3H-1: m <= 128 non-spatial Linear uses fused 5-step Quintic NS ("legacy") with 0 flush syncs!
    lin_128 = nn.Linear(128, 128, bias=False)
    o_128 = UnifiedV20Optimizer(lin_128.parameters(), lr=0.014, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=False, h3_pe=True)
    orig_flush = o_128._flush_pending_dense
    flush_syncs = [0]

    def _counted_flush(*args, **kwargs):
        orig_tl = torch.Tensor.tolist
        orig_it = torch.Tensor.item
        torch.Tensor.tolist = lambda s: (flush_syncs.__setitem__(0, flush_syncs[0] + 1), orig_tl(s))[1]  # type: ignore[method-assign]
        torch.Tensor.item = lambda s: (flush_syncs.__setitem__(0, flush_syncs[0] + 1), orig_it(s))[1]  # type: ignore[method-assign]
        try:
            return orig_flush(*args, **kwargs)
        finally:
            torch.Tensor.tolist = orig_tl  # type: ignore[method-assign]
            torch.Tensor.item = orig_it  # type: ignore[method-assign]

    monkeypatch.setattr(o_128, "_flush_pending_dense", _counted_flush)
    lin_128.weight.grad = torch.randn(128, 128, generator=gen)
    o_128.step()
    assert o_128.pe_step_counts[5] == 1 and flush_syncs[0] == 0, (
        f"3H-1 non-spatial Linear must use fused 5-step NS with 0 flush syncs, got counts={o_128.pe_step_counts}, syncs={flush_syncs[0]}"
    )

    # 2. 3E-D2 hard Law-4 DRAM cap (>131,072 elems NEVER allocates h1_m_buf); narrow (<=131K) keeps BF16 h1_m_buf + schema-4!
    p_wide = nn.Parameter(torch.zeros(256, 513))  # 131,328 > 131,072
    p_small = nn.Parameter(torch.zeros(16, 16))   # 256 <= 131,072
    rec_c2 = UnifiedV20StepRecord()
    rec_c2.ema_push_res = 0.50
    rec_c2.ema_data_scale = 1.0
    o_c2 = UnifiedV20Optimizer([p_wide, p_small], lr=0.01, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=True, h3_pe=True)
    o_c2.record = rec_c2

    # Uncorrelated white-noise steps off-manifold: narrow keeps h1_m_buf, wide allocates 0 B!
    for _ in range(4):
        p_wide.grad = torch.randn(256, 513, generator=gen)
        p_small.grad = torch.randn(16, 16, generator=gen)
        o_c2.step()
    assert "h1_m_buf" in o_c2.state[p_small] and o_c2.state[p_small]["h1_m_buf"].dtype == torch.bfloat16
    assert "h1_m_buf" not in o_c2.state[p_wide], "uncorrelated off-manifold steps must NOT allocate wide h1_m_buf"
    assert o_c2._h1_ema_sketch is not None and tuple(o_c2._h1_ema_sketch.shape) == (256,)

    # Even under strong coherent noisy drift + low push_res, hard 131K Law-4 DRAM cap keeps wide h1_m_buf unallocated!
    rec_c2.ema_push_res = 0.05
    g_w_const = torch.randn(256, 513, generator=gen)
    g_s_const = torch.randn(16, 16, generator=gen)
    for _ in range(8):
        p_wide.grad = g_w_const + 0.65 * torch.randn(256, 513, generator=gen)
        p_small.grad = g_s_const + 0.65 * torch.randn(16, 16, generator=gen)
        o_c2.step()
    assert "h1_m_buf" not in o_c2.state[p_wide], "3E-D2 hard 131K cap must NEVER allocate wide h1_m_buf"
    assert "h1_m_buf" in o_c2.state[p_small] and o_c2.state[p_small]["h1_m_buf"].dtype == torch.bfloat16
    assert float(o_c2.state[p_small]["h1_m_sc"].item()) > 0.0

    # Fail-closed schema-4 checks for h1_ema_sketch
    sd_c2 = o_c2.state_dict()
    assert sd_c2["unified_v20_equil"]["schema"] == 4
    assert isinstance(sd_c2["unified_v20_equil"]["h1_ema_sketch"], list) and len(sd_c2["unified_v20_equil"]["h1_ema_sketch"]) == 256
    for mut_desc, mut_fn in (
        ("missing h1_ema_sketch", lambda d: d["unified_v20_equil"].pop("h1_ema_sketch")),
        ("bad h1_ema_sketch len", lambda d: d["unified_v20_equil"].__setitem__("h1_ema_sketch", [0.0] * 10)),
    ):
        bad_d = copy.deepcopy(sd_c2)
        mut_fn(bad_d)
        try:
            o_c2.validate_state_dict(bad_d)
        except ValueError:
            pass
        else:
            raise AssertionError(f"fail-closed schema-4 failed to reject: {mut_desc}")

    # Shock reset -> clears _h1_ema_sketch and zeroes narrow h1_m_sc cleanly!
    rec_c2.ema_data_scale = 20.0
    p_wide.grad = g_w_const.clone()
    p_small.grad = g_s_const.clone()
    o_c2.step()
    assert "h1_m_buf" not in o_c2.state[p_wide]
    assert o_c2._h1_ema_sketch is None

    # Clean recovery after shock settles: narrow resumes H1, wide stays 0 B & finite!
    rec_c2.ema_data_scale = 20.0
    o_c2._ema_ref_data_scale = 20.0
    for _ in range(8):
        p_wide.grad = g_w_const + 0.65 * torch.randn(256, 513, generator=gen)
        p_small.grad = g_s_const + 0.65 * torch.randn(16, 16, generator=gen)
        o_c2.step()
    assert "h1_m_buf" not in o_c2.state[p_wide] and torch.isfinite(p_wide.detach()).all()
    assert "h1_m_buf" in o_c2.state[p_small] and torch.isfinite(p_small.detach()).all()

    # 3. C3 Weyl spectral deadband (s6_sig_ub): runs _s6_power_step_batch ONCE across 8 steps, refreshes on ceiling breach!
    d_w = nn.Conv2d(32, 64, 4, stride=2, padding=1, bias=False)
    with torch.no_grad():
        nn.init.orthogonal_(d_w.weight.view(64, -1), gain=0.8)
    rec_c3 = UnifiedV20StepRecord()
    o_c3 = UnifiedV20Optimizer(
        [{"params": list(d_w.parameters()), "role": "critic", "lr": 0.01}],
        smoothing=0.0,
        h1_h4=False,
        h3_pe=True,
    )
    o_c3.critic = d_w
    o_c3.record = rec_c3
    o_c3._conv_layouts.update(collect_conv_layouts([d_w]))

    pi_calls = [0]
    orig_pi = o20._s6_power_step_batch

    def _counted_pi(*args, **kwargs):
        pi_calls[0] += 1
        return orig_pi(*args, **kwargs)

    monkeypatch.setattr(o20, "_s6_power_step_batch", _counted_pi)
    ub_trace = []
    for _ in range(8):
        d_w.weight.grad = torch.randn(d_w.weight.shape, generator=gen)
        o_c3.step()
        ub_trace.append(float(o_c3.state[d_w.weight].get("s6_sig_ub", 0.0)))
    assert pi_calls[0] == 1, f"Weyl s6_sig_ub must run _s6_power_step_batch only ONCE across 8 steps, ran {pi_calls[0]}"
    assert o_c3.s6_skipped_power_iter == 7
    assert ub_trace[1] > 0.0 and ub_trace[-1] > ub_trace[1], f"s6_sig_ub must increase monotonically via Weyl bound: {ub_trace}"

    # Breaching 0.95*tau_eff triggers immediate refresh and brings s6_sig_ub back down
    o_c3.state[d_w.weight]["s6_sig_ub"] = 100.0
    d_w.weight.grad = torch.randn(d_w.weight.shape, generator=gen)
    o_c3.step()
    assert pi_calls[0] == 2, f"breaching Weyl ceiling must refresh _s6_power_step_batch, calls={pi_calls[0]}"
    assert float(o_c3.state[d_w.weight]["s6_sig_ub"]) < 5.0

    # Fail-closed validation rejects negative/NaN s6_sig_ub
    sd_c3 = o_c3.state_dict()
    for bad_ub in (-0.1, float("nan")):
        bad_c3 = copy.deepcopy(sd_c3)
        for st_v in bad_c3["state"].values():
            if "s6_sig_ub" in st_v:
                st_v["s6_sig_ub"] = bad_ub
                break
        try:
            o_c3.validate_state_dict(bad_c3)
        except ValueError:
            pass
        else:
            raise AssertionError(f"fail-closed schema-4 failed to reject s6_sig_ub={bad_ub}")

    # 4. Fresh-process checkpoint continuation across C1+C2+C3+C6.1 boundaries
    with tempfile.TemporaryDirectory() as td:
        driver = Path(td) / "phase3c_ckpt_driver.py"
        ckpt_p = Path(td) / "ckpt.pt"
        full_p = Path(td) / "full.pt"
        res_p = Path(td) / "res.pt"
        driver.write_text(
            "\n".join(
                [
                    "import sys, torch",
                    "from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init",
                    "from experiments.forge.scaling_benchmark import DCGANCritic, DCGANGenerator",
                    "mode, ckpt_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]",
                    "torch.use_deterministic_algorithms(True)",
                    "torch.set_num_threads(1)",
                    "def make_t():",
                    "    g = DCGANGenerator(16, 8, 16, 32)",
                    "    d = DCGANCritic(16, 16, 32)",
                    "    p = MoGParticlePrior(num_particles=16, z_dim=8, sigma=0.05)",
                    "    init.deterministic_orthogonal_(g, seed=61)",
                    "    init.deterministic_orthogonal_(d, seed=62)",
                    "    init.deterministic_orthogonal_(p, seed=63)",
                    "    with torch.no_grad():",
                    "        for m in d.modules():",
                    "            if isinstance(m, torch.nn.Conv2d) and m.weight.shape[0] >= 16:",
                    "                m.weight.mul_(2.2)",
                    "    rec = get_recipe('unified_v20').replace(z_dim=8, num_particles=16, prior_kind='mog', training_precision='float32', total_steps=50)",
                    "    return GANTrainer(rec, g, d, prior=p, seed=0)",
                    "dr = torch.Generator().manual_seed(31415)",
                    "batches = [torch.empty(8, 3, 16, 16).uniform_(-1.0, 1.0, generator=dr) for _ in range(12)]",
                    "if mode == 'full':",
                    "    tr = make_t()",
                    "    for i, b in enumerate(batches):",
                    "        tr.step(b)",
                    "        if i == 5:",
                    "            assert any(st.get('s6_sig_ub', 0.0) > 0.0 for st in tr.opt_d.state.values())",
                    "            assert tr.opt_g._h1_ema_sketch is not None",
                    "            torch.save(tr.state_dict(), ckpt_path)",
                    "    assert tr.opt_g.pe_step_counts[3] > 0 and tr.opt_d.pe_step_counts[3] > 0",
                    "    torch.save({'G': tr.G.state_dict(), 'D': tr.D.state_dict(), 'opt_g': tr.opt_g.state_dict(), 'opt_d': tr.opt_d.state_dict()}, out_path)",
                    "else:",
                    "    tr = make_t()",
                    "    tr.load_state_dict(torch.load(ckpt_path, weights_only=False))",
                    "    for b in batches[6:]:",
                    "        tr.step(b)",
                    "    torch.save({'G': tr.G.state_dict(), 'D': tr.D.state_dict(), 'opt_g': tr.opt_g.state_dict(), 'opt_d': tr.opt_d.state_dict()}, out_path)",
                ]
            ),
            encoding="utf-8",
        )
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO_ROOT))
        for m_name, o_path in (("full", full_p), ("resume", res_p)):
            proc = subprocess.run([sys.executable, str(driver), m_name, str(ckpt_p), str(o_path)], capture_output=True, text=True, env=env)
            assert proc.returncode == 0, f"phase3c {m_name} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        pf = torch.load(full_p, weights_only=False)
        pr = torch.load(res_p, weights_only=False)
        for k in pf:
            _assert_state_equal(pf[k], pr[k], f"phase3c_fresh_ckpt.{k}")


def test_unified_v20_phase3d_m1_psn_parity_d2_c2_bn_foreach_and_fresh_ckpt():
    """Phase 3D 3D-M1 + D2b/D2c + D3: GN/BN/NoNorm spatial polar parity, BN foreach, C2 wide gate, & fresh ckpt."""
    from particlegan._unified_v20.optimizer import (
        _h1_pre_step_batch,
        _project_bn_weight_tangent_grad,
        _project_bn_weight_tangent_grads_batch,
        _retract_bn_weight_unit_rms,
        _retract_bn_weights_unit_rms_batch,
        _sketch_grad_256,
    )

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(2026340)

    # 1. 3D-M1 Law 4.1 Per-Sample-Norm Spatial Parity (G & D both disable spatial Conv Polar NS on GN/LN/IN non-BN critics;
    #    BN, mixed BN+GN, and NoNorm critics keep spatial Conv Polar NS ON!)
    def _make_conv_g():
        return nn.Sequential(
            nn.ConvTranspose2d(8, 16, 4, 2, 1, bias=False),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1),
        )

    def _make_conv_d(kind: str):
        layers = [nn.Conv2d(3, 16, 4, 2, 1, bias=False)]
        if kind == "gn":
            layers.append(nn.GroupNorm(4, 16))
        elif kind == "bn":
            layers.append(nn.BatchNorm2d(16))
        elif kind == "bn+gn":
            layers.extend([nn.BatchNorm2d(16), nn.GroupNorm(4, 16)])
        layers.extend([nn.SiLU(), nn.Conv2d(16, 16, 4, 2, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 1)])
        return nn.Sequential(*layers)

    for kind, exp_psn, exp_bn, exp_polar in (
        ("gn", True, False, False),
        ("bn", False, True, True),
        ("bn+gn", True, True, True),
        ("nonorm", False, False, True),
    ):
        g_m = _make_conv_g()
        d_m = _make_conv_d(kind)
        rec_k = get_recipe("unified_v20", num_particles=16, z_dim=8, batch_size=4)
        og_k, od_k = rec_k.make_optimizers(g_m, d_m, rec_k.make_prior())
        r_obj = od_k.record
        assert r_obj._critic_has_per_sample_norm is exp_psn, f"{kind}: _critic_has_per_sample_norm mismatch"
        assert r_obj._critic_has_batchnorm is exp_bn, f"{kind}: _critic_has_batchnorm mismatch"
        assert og_k._use_spatial_polar(r_obj) is exp_polar, f"{kind}: G _use_spatial_polar mismatch"
        assert od_k._use_spatial_polar(r_obj) is exp_polar, f"{kind}: D _use_spatial_polar mismatch"
        # Deepcopy preserves _critic_has_per_sample_norm
        assert copy.deepcopy(r_obj)._critic_has_per_sample_norm is exp_psn
        # Step G & D with spatial conv grads only (no 2D linear) to confirm exact two-player Polar NS routing!
        for p in g_m.parameters():
            p.grad = torch.randn(p.shape, generator=gen)
        for p in d_m.parameters():
            if p.ndim == 4:
                p.grad = torch.randn(p.shape, generator=gen)
        og_k.bind_protected_from_grads(exact_single=True)
        og_k.step()
        od_k.step()
        if exp_polar:
            assert og_k.ns_2d_activations >= 2 and od_k.ns_2d_activations >= 2, f"{kind}: expected spatial Conv Polar NS ON"
        else:
            assert og_k.ns_2d_activations == 0 and od_k.ns_2d_activations == 0, f"{kind}: expected spatial Conv Polar NS OFF on BOTH G & D"

    # 2. D2b Foreach BN tangent projection & unit-RMS retraction exact parity vs per-param helpers
    bn_ws_ref = [nn.Parameter(torch.randn(c, generator=gen) * 0.35) for c in (16, 32, 64, 128)]
    bn_ws_bat = [nn.Parameter(p.detach().clone()) for p in bn_ws_ref]
    bn_gs = [torch.randn(p.shape, generator=gen) for p in bn_ws_ref]
    ref_proj = [_project_bn_weight_tangent_grad(p, g) for p, g in zip(bn_ws_ref, bn_gs)]
    bat_proj_map = _project_bn_weight_tangent_grads_batch(list(zip(bn_ws_bat, bn_gs)))
    for p_b, r_g in zip(bn_ws_bat, ref_proj):
        assert torch.allclose(bat_proj_map[id(p_b)], r_g, atol=1e-6, rtol=1e-5)
    with torch.no_grad():
        for p_r in bn_ws_ref:
            _retract_bn_weight_unit_rms(p_r)
        _retract_bn_weights_unit_rms_batch(bn_ws_bat)
    for p_r, p_b in zip(bn_ws_ref, bn_ws_bat):
        assert torch.allclose(p_b, p_r, atol=1e-6, rtol=1e-5)

    # 3. D2c Batched GEMM _h1_pre_step_batch CountSketch parity + NaN isolation + neutral DCGAN wide=False!
    p_a = nn.Parameter(torch.zeros(64))
    p_b = nn.Parameter(torch.zeros(1024))
    p_c = nn.Parameter(torch.zeros(300, 256))  # >256 rows -> stride-sampled!
    g_a = torch.randn(64, generator=gen) * 1e-25
    g_b = torch.randn(1024, generator=gen) * 1e25
    g_c = torch.randn(300, 256, generator=gen)
    items_sk = [(p_a, g_a, {}), (p_b, g_b, {}), (p_c, g_c, {})]
    sk_bat, *_ = _h1_pre_step_batch(items_sk)
    sk_ref = sum(_sketch_grad_256(g_i, (i * 37) % 256) for i, (_, g_i, _) in enumerate(items_sk))
    assert torch.allclose(sk_bat, sk_ref, atol=1e-5, rtol=1e-4), "D2c GEMM CountSketch mismatch vs reference"
    # NaN in one param must NOT contaminate other params via 0 * NaN in GEMM!
    g_bad = g_b.clone()
    g_bad[0] = float("nan")
    sk_nan, *_ = _h1_pre_step_batch([(p_a, g_a, {}), (p_b, g_bad, {}), (p_c, g_c, {})])
    sk_nan_ref = _sketch_grad_256(g_a, 0) + _sketch_grad_256(g_c, (2 * 37) % 256)
    assert torch.isfinite(sk_nan).all() and torch.allclose(sk_nan, sk_nan_ref, atol=1e-5, rtol=1e-4)

    # Neutral B=16 U(-1,1) DCGAN with wide (>131K) conv must keep wide h1_m_buf unallocated (pr=0.25 must NOT trigger wide!)
    p_w2 = nn.Parameter(torch.zeros(256, 513))
    p_s2 = nn.Parameter(torch.zeros(16, 16))
    rec_n = UnifiedV20StepRecord()
    rec_n.ema_push_res = 0.25  # B=16 U(-1,1) equilibrium value that previously forced wide=True!
    rec_n.ema_data_scale = 1.0
    o_n = UnifiedV20Optimizer([p_w2, p_s2], lr=0.01, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=True, h3_pe=True)
    o_n.record = rec_n
    for _ in range(4):
        p_w2.grad = torch.randn(256, 513, generator=gen)
        p_s2.grad = torch.randn(16, 16, generator=gen)
        o_n.step()
    assert "h1_m_buf" in o_n.state[p_s2]
    assert "h1_m_buf" not in o_n.state[p_w2], "D2c: neutral pr=0.25 must NOT allocate wide h1_m_buf"

    # 4. Fresh-process checkpoint continuation on GroupNorm spatial critic (3D-M1 + 3D-M2 + D3 observe_scale dedup)
    with tempfile.TemporaryDirectory() as td:
        driver = Path(td) / "phase3d_gn_ckpt_driver.py"
        ckpt_p = Path(td) / "ckpt.pt"
        full_p = Path(td) / "full.pt"
        res_p = Path(td) / "res.pt"
        driver.write_text(
            "\n".join(
                [
                    "import sys, torch, torch.nn as nn",
                    "from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init",
                    "mode, ckpt_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]",
                    "torch.use_deterministic_algorithms(True)",
                    "torch.set_num_threads(1)",
                    "def make_t():",
                    "    g = nn.Sequential(nn.Linear(8, 16*4*4), nn.Unflatten(1, (16, 4, 4)), nn.ConvTranspose2d(16, 16, 4, 2, 1), nn.ReLU(), nn.ConvTranspose2d(16, 3, 4, 2, 1))",
                    "    d = nn.Sequential(nn.Conv2d(3, 16, 4, 2, 1), nn.GroupNorm(4, 16), nn.SiLU(), nn.Conv2d(16, 16, 4, 2, 1), nn.GroupNorm(4, 16), nn.SiLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 1))",
                    "    p = MoGParticlePrior(num_particles=16, z_dim=8, sigma=0.05)",
                    "    init.deterministic_orthogonal_(g, seed=71)",
                    "    init.deterministic_orthogonal_(d, seed=72)",
                    "    init.deterministic_orthogonal_(p, seed=73)",
                    "    rec = get_recipe('unified_v20').replace(z_dim=8, num_particles=16, prior_kind='mog', training_precision='float32', total_steps=40)",
                    "    return GANTrainer(rec, g, d, prior=p, seed=0)",
                    "dr = torch.Generator().manual_seed(202634)",
                    "batches = [torch.empty(8, 3, 16, 16).uniform_(-1.0, 1.0, generator=dr) for _ in range(8)]",
                    "if mode == 'full':",
                    "    tr = make_t()",
                    "    assert tr.opt_d.record._critic_has_per_sample_norm is True",
                    "    assert tr.opt_g._use_spatial_polar(tr.opt_d.record) is False",
                    "    for i, b in enumerate(batches):",
                    "        tr.step(b)",
                    "        if i == 3:",
                    "            torch.save(tr.state_dict(), ckpt_path)",
                    "    torch.save({'G': tr.G.state_dict(), 'D': tr.D.state_dict(), 'opt_g': tr.opt_g.state_dict(), 'opt_d': tr.opt_d.state_dict()}, out_path)",
                    "else:",
                    "    tr = make_t()",
                    "    tr.load_state_dict(torch.load(ckpt_path, weights_only=False))",
                    "    for b in batches[4:]:",
                    "        tr.step(b)",
                    "    torch.save({'G': tr.G.state_dict(), 'D': tr.D.state_dict(), 'opt_g': tr.opt_g.state_dict(), 'opt_d': tr.opt_d.state_dict()}, out_path)",
                ]
            ),
            encoding="utf-8",
        )
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(REPO_ROOT))
        for m_name, o_path in (("full", full_p), ("resume", res_p)):
            proc = subprocess.run([sys.executable, str(driver), m_name, str(ckpt_p), str(o_path)], capture_output=True, text=True, env=env)
            assert proc.returncode == 0, f"phase3d_gn {m_name} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        pf = torch.load(full_p, weights_only=False)
        pr = torch.load(res_p, weights_only=False)
        for k in pf:
            _assert_state_equal(pf[k], pr[k], f"phase3d_gn_fresh_ckpt.{k}")


def test_unified_v20_phase3e_m1_h1_parity_d2_hard_cap_sync_and_p2_reuse(monkeypatch):
    """Phase 3E 3E-M1 + 3E-D2 + 3E-P2: GN-critic H1 parity, hard 131K cap + 0 list-indexing syncs, PE aug fast prep, Laguerre/FW/BI reuse."""
    from particlegan._unified_v20.charts import laguerre_hard_commitment
    from particlegan._unified_v20.loss import _UnifiedV20CouplingBase
    from particlegan._unified_v20.optimizer import (
        _PE_4STEP_COEFFS,
        _h1_pre_step_batch,
        _polar_express_finish,
        _polar_express_prepare,
    )

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(2026350)

    # 1. 3E-M1 Two-Player Spatial Momentum Parity:
    #    - GroupNorm spatial critic (use_spatial_polar=False) disables H1/H4 on G (0 B h1_m_buf & _h1_ema_sketch=None).
    #    - BatchNorm and NoNorm spatial critics keep H1/H4 enabled on G (BF16 h1_m_buf on <=131K layers).
    for has_bn, has_psn, expect_h1 in ((False, True, False), (True, False, True), (False, False, True)):
        p_g = nn.Parameter(torch.zeros(16, 16))
        rec_p = UnifiedV20StepRecord()
        rec_p._critic_has_batchnorm = has_bn
        rec_p._critic_has_per_sample_norm = has_psn
        rec_p.ema_push_res = 0.10
        opt_g = UnifiedV20Optimizer([p_g], lr=0.01, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=True, h3_pe=True)
        opt_g.record = rec_p
        g_const = torch.randn(16, 16, generator=gen)
        for _ in range(4):
            p_g.grad = g_const + 0.25 * torch.randn(16, 16, generator=gen)
            opt_g.step()
        if expect_h1:
            assert "h1_m_buf" in opt_g.state[p_g] and opt_g.state[p_g]["h1_m_buf"].dtype == torch.bfloat16
            assert opt_g._h1_ema_sketch is not None
        else:
            assert "h1_m_buf" not in opt_g.state[p_g], "3E-M1 GN critic must disable H1 on G for parity"
            assert opt_g._h1_ema_sketch is None

    # 2. 3E-D2: _h1_pre_step_batch with partial cos_indices uses unbind+stack (ZERO Python-list tensor indexing!).
    p1 = nn.Parameter(torch.randn(8, 8, generator=gen))
    p2 = nn.Parameter(torch.randn(8, 8, generator=gen))
    p3 = nn.Parameter(torch.randn(8, 8, generator=gen))
    g1 = torch.randn(8, 8, generator=gen)
    g2 = torch.randn(8, 8, generator=gen)
    g3 = torch.randn(8, 8, generator=gen)
    st1: dict[str, Any] = {"h1_m_buf": torch.randn(8, 8, generator=gen).to(torch.bfloat16), "h1_m_sc": torch.tensor(1.0)}
    st2: dict[str, Any] = {}  # Missing h1_m_buf -> forces len(cos_indices) < n_items!
    st3: dict[str, Any] = {"h1_m_buf": torch.randn(8, 8, generator=gen).to(torch.bfloat16), "h1_m_sc": torch.tensor(0.5)}
    list_index_hits = [0]
    orig_getitem = torch.Tensor.__getitem__

    def _guarded_getitem(self_t, idx):
        if isinstance(idx, list):
            list_index_hits[0] += 1
        return orig_getitem(self_t, idx)

    monkeypatch.setattr(torch.Tensor, "__getitem__", _guarded_getitem)
    sk_s, csum, ccnt, covf, _, _, _ = _h1_pre_step_batch([(p1, g1, st1), (p2, g2, st2), (p3, g3, st3)])
    monkeypatch.undo()
    assert list_index_hits[0] == 0, f"3E-D2 _h1_pre_step_batch must NOT index tensors with Python list (got {list_index_hits[0]})"
    assert sk_s.shape == (256,) and csum is not None and ccnt is not None and covf is not None
    assert float(ccnt.item()) == 2.0 and float(covf.item()) == 0.0

    # 3. 3E-P2: Verified-frob use_aug Polar Express prep matches unverified abs().amax() path exactly.
    m_aug = torch.randn(2, 64, 128, generator=gen)
    s_aug = torch.tensor([0.008, 0.015])
    frob_aug = m_aug.norm(dim=(1, 2))
    _, pr_fast = _polar_express_prepare(
        m_aug, smoothing=s_aug, post_settle=False, need_pr=False, precomputed_frob=frob_aug, frob_verified=True
    )
    _, pr_ref = _polar_express_prepare(m_aug, smoothing=s_aug, post_settle=False, need_pr=False)
    assert pr_fast is not None and pr_ref is not None
    out_fast = _polar_express_finish(pr_fast, _PE_4STEP_COEFFS)
    out_ref = _polar_express_finish(pr_ref, _PE_4STEP_COEFFS)
    assert out_fast is not None and out_ref is not None
    assert torch.allclose(out_fast, out_ref, atol=1e-5, rtol=1e-4), "3E-P2 verified-frob use_aug PE mismatch"

    # 4. 3E-P2: laguerre_hard_commitment _d_xc_u/_scale reuse + adaptive _blocked_floyd_warshall_sym exactness.
    xf_c = torch.randn(32, 8, generator=gen)
    cf_c = torch.randn(10, 8, generator=gen)
    w_c = torch.rand(10, generator=gen)
    w_c = w_c / w_c.sum()
    rad_c = torch.full((10,), 0.4)
    ell_c = torch.tensor(0.25)
    sc_c = torch.maximum(torch.maximum(xf_c.abs().amax(), cf_c.abs().amax()), ell_c).clamp_min(1e-12)
    d_u_c = torch.cdist(xf_c / sc_c, cf_c / sc_c, p=2.0)
    lag_ref = laguerre_hard_commitment(xf_c, cf_c, w_c, rad_c, ell_c)
    lag_re = laguerre_hard_commitment(xf_c, cf_c, w_c, rad_c, ell_c, _d_xc_u=d_u_c, _scale=sc_c)
    assert torch.equal(lag_ref[2], lag_re[2]) and torch.allclose(lag_ref[0], lag_re[0], atol=1e-6)

    for n_fw in (64, 128, 320):
        pts_fw = torch.randn(n_fw, 4, generator=gen)
        d_fw = torch.cdist(pts_fw, pts_fw, p=2.0)
        g_fw = d_fw * (1.0 + d_fw.square())
        fw_ad = _UnifiedV20CouplingBase._blocked_floyd_warshall_sym(g_fw)
        fw_16 = _UnifiedV20CouplingBase._blocked_floyd_warshall_sym(g_fw, block_size=16)
        assert torch.allclose(fw_ad, fw_16, atol=1e-5, rtol=1e-5), f"3E-P2 adaptive FW mismatch at n={n_fw}"

    # 5. 3E-P2: UnifiedGANLoss g_loss macro-deficit block reuses self.t1c's (c_hat, d_xy) with 0 duplicate _born_infeld_c_hat_detached calls!
    import particlegan as pg

    g_bi = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 4))
    d_bi = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
    tr_bi = pg.GANTrainer(pg.get_recipe("unified_v20", z_dim=4), g_bi, d_bi, seed=0)
    xr_bi = torch.cat((torch.randn(16, 4, generator=gen) - 4.0, torch.randn(16, 4, generator=gen) + 4.0), dim=0)
    loss_bi = tr_bi.loss
    bi_det_calls = [0]
    orig_bi_det = loss_bi.t1c._born_infeld_c_hat_detached

    def _count_bi_det(*args, **kwargs):
        bi_det_calls[0] += 1
        return orig_bi_det(*args, **kwargs)

    # d_loss calls _born_infeld_c_hat_detached once; g_loss macro-deficit path must add 0 extra calls!
    monkeypatch.setattr(loss_bi.t1c, "_born_infeld_c_hat_detached", _count_bi_det)
    res_bi = tr_bi.step(xr_bi)
    monkeypatch.undo()
    assert all(math.isfinite(float(v)) for v in res_bi.values() if isinstance(v, (int, float))) and bi_det_calls[0] <= 1, (
        f"3E-P2 g_loss macro-deficit must reuse t1c (c_hat, d_xy) (<=1 d_loss call total), got {bi_det_calls[0]}"
    )


def test_unified_v20_phase3f_cooling_h1_h6_sync_and_bit_exact_fusion(monkeypatch):
    """Phase 3F 3F-P1 + P3F-1..P3F-5: thermal-cooling H1/H6 gating, zero-sync scatter one-hot, ETC batch+short-circuit, fused singular BI & d_yy reuse."""
    import torch.nn.functional as F

    from particlegan._unified_v20.charts import (
        _one_hot_f32,
        deconflicted_chart_routing,
        update_streaming_charts,
    )
    from particlegan._unified_v20.critic import _etc_both_half_chords, _etc_half_chords
    from particlegan._unified_v20.loss import _UnifiedV20CouplingBase
    from particlegan._unified_v20.obs_metric import (
        is_singular_local_manifold_batch,
        local_manifold_det_ratio,
        singular_submanifold_normal_bi_if_singular,
        singular_submanifold_normal_bi_loss,
    )

    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(2026360)

    # 1. 3F-P1: Cooling-phase H1 momentum fade (s_therm <= 0.15 kills H1 momentum bounce; s_therm >= 0.5 bit-exact unchanged!).
    def _run_h1_step_at_s_therm(s_therm_val: float) -> torch.Tensor:
        g_local = torch.Generator().manual_seed(777)
        p = nn.Parameter(torch.zeros(16, 16))
        rec = UnifiedV20StepRecord()
        rec._thermal_scale = 1.0
        rec.ema_push_res = 0.50
        opt = UnifiedV20Optimizer([p], lr=0.02, betas=(0.0, 0.999), smoothing=0.0, h1_h4=True, h3_pe=True)
        opt.record = rec
        # Inject a non-collinear gradient after 6 coherent noisy drift steps so H1 momentum rotates the polar direction
        # when hot (s_therm >= 0.5) and vanishes cleanly when cooled (s_therm <= 0.15)!
        g_dir = torch.randn(16, 16, generator=g_local)
        g_orth = torch.randn(16, 16, generator=g_local)
        for _ in range(6):
            p.grad = g_dir + 0.5 * torch.randn(16, 16, generator=g_local)
            opt.step()
        rec._thermal_scale = s_therm_val
        p_before = p.detach().clone()
        p.grad = g_dir + 0.7 * g_orth
        opt.step()
        return p.detach() - p_before

    d_hot1 = _run_h1_step_at_s_therm(1.0)
    d_hot05 = _run_h1_step_at_s_therm(0.5)
    d_cool = _run_h1_step_at_s_therm(0.10)
    assert torch.allclose(d_hot1, d_hot05, atol=1e-7), "3F-P1 H1 cooling fade must be bit-exact unchanged for s_therm >= 0.5"
    assert not torch.allclose(d_hot1, d_cool, atol=1e-4), "3F-P1 H1 cooling fade must damp stale momentum at s_therm <= 0.15"

    # Also verify H6 probe skipping is strictly disabled when s_therm < 0.5!
    g_h6 = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 4))
    rec_h6 = UnifiedV20StepRecord()
    rec_h6.ema_data_scale = 1.0
    rec_h6.ema_push_res = 0.10
    rec_h6._thermal_scale = 0.25  # Cooling (< 0.5) -> H6 must NOT skip probes!
    opt_h6 = UnifiedV20Optimizer(g_h6.parameters(), lr=0.01, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=True, h3_pe=True, h6_event=True)
    opt_h6.record = rec_h6
    opt_h6._ema_pullback_L = 0.5
    opt_h6._g_probe_arc = 0.0
    z_h6 = torch.randn(16, 4, generator=gen)
    y_pre = g_h6(z_h6)
    rec_h6._g_probe_cache = (g_h6, (z_h6,), {}, y_pre.detach())
    y_pre.square().mean().backward()
    opt_h6.step()
    assert opt_h6.h6_probes_skipped == 0, "3F-P1 H6 must NOT skip trust-band probes while cooling (s_therm < 0.5)"

    # 2. P3F-1: Zero-sync _one_hot_f32 matches F.one_hot & charts routing makes 0 F.one_hot calls!
    idx_oh = torch.randint(0, 12, (32,), generator=gen)
    assert torch.equal(_one_hot_f32(idx_oh, 12), F.one_hot(idx_oh, 12).float())
    oh_hits = [0]
    orig_oh = F.one_hot

    def _no_oh(*args, **kwargs):
        oh_hits[0] += 1
        return orig_oh(*args, **kwargs)

    monkeypatch.setattr(F, "one_hot", _no_oh)
    y_ch = torch.randn(32, 4, generator=gen)
    x_ch = torch.randn(32, 4, generator=gen)
    d_sc_out: list[float] = []
    c_ch, w_ch, r_ch, bc_ch, ns_ch, nc_ch, nsq_ch, fm_ch, ph_ch, rv_ch = update_streaming_charts(
        y_ch, None, None, None, None, 0.0, 0, max_charts=8, _out_d_scale=d_sc_out
    )
    c_ch, w_ch, r_ch, bc_ch, ns_ch, nc_ch, nsq_ch, fm_ch, ph_ch, rv_ch = update_streaming_charts(
        y_ch, ns_ch, nc_ch, nsq_ch, fm_ch, ph_ch, rv_ch, max_charts=8, _out_d_scale=d_sc_out
    )
    deconflicted_chart_routing(x_ch, c_ch, w_ch, r_ch, bc_ch, fm_ch, torch.tensor(0.3), w_valley=0.8, s_thermal=1.0)
    monkeypatch.undo()
    assert oh_hits[0] == 0, f"P3F-1 charts must make 0 F.one_hot calls, got {oh_hits[0]}"
    assert len(d_sc_out) == 1 and abs(d_sc_out[0] - float(y_ch.abs().amax().clamp_min(1e-6).item())) < 1e-6

    # 3. P3F-2: Batched _etc_both_half_chords matches 2x _etc_half_chords on even & odd halves (CUDA-deterministic sort median!) & zero-eff_rho short-circuits!
    for half_n in (15, 16):
        x_e = torch.randn(2 * half_n, 8, generator=gen)
        va1, ma1, da1, ra1 = _etc_half_chords(x_e[:half_n], x_e[:half_n])
        vb1, mb1, db1, rb1 = _etc_half_chords(x_e[half_n:], x_e[half_n:])
        va2, vb2, m2, d2, r2 = _etc_both_half_chords(x_e, x_e, half_n)
        assert torch.allclose(va1, va2, atol=1e-6) and torch.allclose(vb1, vb2, atol=1e-6)
        assert torch.allclose(torch.stack((ma1, mb1)), m2, atol=1e-6)
        assert torch.allclose(torch.stack((da1, db1)), d2, atol=1e-6)
        assert torch.allclose(torch.stack((ra1, rb1)), r2, atol=1e-6)

    # Static AST guard: forbid CUDA-nondeterministic median-with-indices (.median(dim=...) / torch.median(x, dim)) in particlegan/_unified_v20/!
    v20_pkg = REPO_ROOT / "particlegan" / "_unified_v20"
    for py_path in sorted(v20_pkg.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "median":
                has_dim_kw = any(kw.arg == "dim" for kw in node.keywords)
                is_torch_med = isinstance(node.func.value, ast.Name) and node.func.value.id == "torch"
                has_dim_pos = (len(node.args) >= 2) if is_torch_med else (len(node.args) >= 1)
                assert not (has_dim_kw or has_dim_pos), (
                    f"CUDA-nondeterministic median(dim=...) forbidden in {py_path.name}:{node.lineno}"
                )

    rec_etc = UnifiedV20StepRecord()
    rec_etc.ema_push_res = 0.05
    rec_etc.p_mem = 0.50
    # Duplicate batch (dup_frac == 1.0 -> eff_rho == 0.0) must short-circuit with _etc_active=False!
    x_dup = torch.ones(16, 4)
    rec_etc.prepare_step_etc(x_dup)
    assert rec_etc._etc_active is False, "P3F-2 prepare_step_etc must short-circuit when eff_rho == 0"

    # 4. P3F-5: Fused singular_submanifold_normal_bi_if_singular matches standalone on BOTH cache-miss & cache-hit!
    t_s = torch.randn(48, 2, generator=gen)
    a_s = torch.randn(2, 6, generator=gen)
    yr_s = t_s @ a_s
    xf_s = (torch.randn(48, 6, generator=gen) * 0.2).requires_grad_(True)
    ref_is = local_manifold_det_ratio(yr_s) < 1e-3
    ref_l = singular_submanifold_normal_bi_loss(xf_s, yr_s, weight=1.5)
    rec_s1 = UnifiedV20StepRecord()
    got_is1, got_l1 = singular_submanifold_normal_bi_if_singular(xf_s, yr_s, weight=1.5, record=rec_s1)
    assert got_is1 is ref_is and got_l1 is not None and torch.allclose(got_l1, ref_l, atol=1e-6)
    rec_s2 = UnifiedV20StepRecord()
    assert is_singular_local_manifold_batch(yr_s, record=rec_s2) is True
    got_is2, got_l2 = singular_submanifold_normal_bi_if_singular(xf_s, yr_s, weight=1.5, record=rec_s2)
    assert got_is2 is True and got_l2 is not None and torch.allclose(got_l2, ref_l, atol=1e-6)

    # 5. P3F-3: _split_two_sample_residuals with _precomputed_d_yy + packed r_tail matches standalone!
    xf_r = torch.randn(32, 4, generator=gen)
    yr_r = torch.randn(32, 4, generator=gen)
    ell_r = torch.tensor(0.3)
    sc_yr = yr_r.abs().amax().clamp_min(1.0)
    d_yy_r = torch.cdist(yr_r / sc_yr, yr_r / sc_yr, p=2.0) * sc_yr
    res_ref = _UnifiedV20CouplingBase._split_two_sample_residuals(xf_r, yr_r, ell=ell_r)
    res_p3f = _UnifiedV20CouplingBase._split_two_sample_residuals(
        xf_r, yr_r, ell=ell_r, _precomputed_d_yy=d_yy_r, wv_tail_gain=0.4, return_tail=True
    )
    for k_i in range(5):
        assert abs(res_ref[k_i] - res_p3f[k_i]) < 1e-5


def test_unified_v20_phase3g_m1_h6_parity_and_p3g_1_2_3_4_exactness() -> None:
    """Phase 3G: 3G-M1 wide non-BN PSN H6 parity + P3G-1 scalar-bias 50-decade/ckpt + P3G-2/3/4 bit-exact parity."""
    from particlegan._unified_v19 import charts as v19_charts, obs_metric as v19_obs
    from particlegan._unified_v20 import charts as v20_charts, obs_metric as v20_obs
    from particlegan._unified_v20.loss import _UnifiedV20CouplingBase

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    gen = torch.Generator().manual_seed(2026370)

    # 1. 3G-M1 (Law 2.4): wide non-BN PSN critic disables H6 probe skipping & AdaBB predictive boost,
    #    while BN, NoNorm, and narrow GN (Arm B / spatial_cap=0.0) retain full H6 event skipping!
    for has_psn, has_bn, sp_cap, exp_skip in (
        (True, False, 1.0, False),  # Wide GN ResNet (Arm A/C) -> H6 skip & AdaBB boost OFF!
        (True, True, 1.0, True),    # BN DCGAN -> H6 active
        (False, False, 1.0, True),  # NoNorm DCGAN -> H6 active
        (True, False, 0.0, True),   # Narrow GN (Arm B) / MLP -> H6 active
    ):
        g_m = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 4))
        rec_m = UnifiedV20StepRecord()
        rec_m._critic_has_per_sample_norm = has_psn
        rec_m._critic_has_batchnorm = has_bn
        rec_m._critic_spatial_cap = sp_cap
        rec_m.ema_data_scale = 1.0
        rec_m.ema_push_res = 0.10
        rec_m._thermal_scale = 1.0
        opt_m = UnifiedV20Optimizer(
            g_m.parameters(), lr=0.01, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=True, h3_pe=True, h6_event=True
        )
        opt_m.record = rec_m
        opt_m._ema_pullback_L = 0.5
        opt_m._g_probe_arc = 0.0
        opt_m._h6_adabb_boost = 2.0
        z_m = torch.randn((16, 4), generator=gen)
        y_pre = g_m(z_m)
        rec_m._g_probe_cache = (g_m, (z_m,), {}, y_pre.detach())
        y_pre.square().mean().backward()
        opt_m.step()
        if exp_skip:
            assert opt_m.h6_probes_skipped == 1, f"3G-M1 expected H6 skip for {(has_psn, has_bn, sp_cap)}"
        else:
            assert opt_m.h6_probes_skipped == 0, "3G-M1 wide non-BN PSN must NOT skip trust-band probes"
            assert opt_m._h6_adabb_boost == 1.0, "3G-M1 wide non-BN PSN must reset _h6_adabb_boost to 1.0"
            assert opt_m._g_probe_arc == 0.0, "3G-M1 wide non-BN PSN must NOT accumulate _g_probe_arc"

    # 2. P3G-1: Scalar bias (p.numel()==1) host-float fast path matches slow tensor path across 70 decades
    #    (1e-35, 1.0, 1e+35) AND preserves schema-4 checkpoint parity (0 *_val leakage, exact round-trip!).
    for scale in (1e-35, 1.0, 1e35):
        m_fast = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 1))
        m_slow = copy.deepcopy(m_fast)
        m_slow[1].bias.data = m_slow[1].bias.data.double()
        opt_f = UnifiedV20Optimizer(
            [{"params": list(m_fast.parameters()), "role": "critic", "algorithm": "unified_v20_equil"}],
            lr=1e-2,
            smoothing=0.05,
        )
        opt_f.critic = m_fast
        opt_s = UnifiedV20Optimizer(
            [{"params": list(m_slow.parameters()), "role": "critic", "algorithm": "unified_v20_equil"}],
            lr=1e-2,
            smoothing=0.05,
        )
        opt_s.critic = m_slow
        for st_i in range(10):
            gw0 = torch.randn(m_fast[0].weight.shape, generator=gen)
            gb0 = torch.randn(m_fast[0].bias.shape, generator=gen)
            gw1 = torch.randn(m_fast[1].weight.shape, generator=gen)
            gb1 = torch.randn(m_fast[1].bias.shape, generator=gen) * scale
            for mod in (m_fast, m_slow):
                mod[0].weight.grad = gw0.clone()
                mod[0].bias.grad = gb0.clone()
                mod[1].weight.grad = gw1.clone()
            m_fast[1].bias.grad = gb1.clone()
            m_slow[1].bias.grad = gb1.double().clone()
            opt_f.step()
            opt_s.step()
            if st_i == 4:
                sd_f = opt_f.state_dict()
                st_b = sd_f["state"][3]
                assert "m_unit" in st_b and "m_scale" in st_b and "v_rms" in st_b and "v_scale" in st_b
                assert not any(k in st_b for k in ("m_unit_val", "m_scale_val", "v_rms_val", "v_scale_val"))
                opt_f2 = UnifiedV20Optimizer(
                    [{"params": list(m_fast.parameters()), "role": "critic", "algorithm": "unified_v20_equil"}],
                    lr=1e-2,
                    smoothing=0.05,
                )
                opt_f2.critic = m_fast
                opt_f2.load_state_dict(sd_f)
                opt_f = opt_f2
        diff_b = abs(float(m_fast[1].bias.item()) - float(m_slow[1].bias.item()))
        assert diff_b < 1e-6, f"P3G-1 scalar-bias parity mismatch at scale={scale:.0e}: diff={diff_b:.3e}"

    # 3. P3G-2: NumPy FP32 Sinkhorn + Monge quota matches v19 Torch reference bit-for-bit!
    x_c = torch.randn((64, 4), generator=gen)
    mu_c = torch.randn((32, 4), generator=gen)
    w_c = torch.rand((32,), generator=gen) + 0.1
    rad_c = torch.rand((32,), generator=gen) + 0.5
    ell_c = torch.tensor(1.2)
    out20 = v20_charts.laguerre_hard_commitment(x_c, mu_c, w_c, rad_c, ell_c)
    out19 = v19_charts.laguerre_hard_commitment(x_c, mu_c, w_c, rad_c, ell_c)
    for a20, a19 in zip(out20, out19):
        if a20.is_floating_point():
            assert torch.allclose(a20, a19, atol=1e-6)
        else:
            assert torch.equal(a20, a19), "P3G-2 laguerre_hard_commitment index mismatch vs v19!"

    # 4. P3G-3: NumPy FP64 Cholesky/solve obs_metric matches v19 Torch FP64 reference (<1e-11 det, <1e-6 loss & grad)!
    u_m = torch.randn((64, 2), generator=gen)
    y_sing = torch.cat([u_m, 0.5 * u_m[:, :1] - 0.3 * u_m[:, 1:], u_m[:, :1] + u_m[:, 1:]], dim=1)
    xf20 = torch.randn((64, 4), generator=gen).requires_grad_(True)
    xf19 = xf20.detach().clone().requires_grad_(True)
    assert abs(v20_obs.local_manifold_det_ratio(y_sing) - v19_obs.local_manifold_det_ratio(y_sing)) < 1e-11
    act20, l20 = v20_obs.singular_submanifold_normal_bi_if_singular(xf20, y_sing)
    l19 = v19_obs.singular_submanifold_normal_bi_loss(xf19, y_sing)
    assert act20 is True and l20 is not None
    assert abs(float(l20.detach().item()) - float(l19.detach().item())) < 1e-6
    g20 = torch.autograd.grad(l20, xf20)[0]
    g19 = torch.autograd.grad(l19, xf19)[0]
    assert torch.allclose(g20, g19, atol=1e-6), "P3G-3 singular submanifold normal BI gradient mismatch!"

    # 5. P3G-4: _born_infeld_pair_fp32 (x is y) forward+grad parity & _split_two_sample_residuals low-D NumPy parity!
    xb = torch.randn((32, 4), generator=gen).requires_grad_(True)
    xb_dup = xb.detach().clone().requires_grad_(True)
    ell_b = torch.tensor(0.35)
    cp_same, ch_same, d_same = _UnifiedV20CouplingBase._born_infeld_pair_fp32(xb, xb, ell_b, return_dist=True)
    cp_pair, ch_pair, d_pair = _UnifiedV20CouplingBase._born_infeld_pair_fp32(xb_dup, xb_dup.clone(), ell_b, return_dist=True)
    assert torch.allclose(cp_same, cp_pair, atol=1e-6)
    assert torch.allclose(ch_same, ch_pair, atol=1e-6)
    assert torch.allclose(d_same, d_pair, atol=1e-6)
    g_same = torch.autograd.grad(cp_same.sum(), xb)[0]
    g_pair = torch.autograd.grad(cp_pair.sum(), xb_dup)[0]
    assert torch.allclose(g_same, g_pair, atol=1e-6)

    # Compare low-D NumPy path (dim=4) vs PyTorch path (forced via zero-padded dim=20 with identical Euclidean distances!)
    xr_lo = torch.randn((48, 4), generator=gen)
    yr_lo = torch.randn((48, 4), generator=gen) + 0.25
    xr_hi = torch.cat((xr_lo, torch.zeros(48, 16)), dim=1)
    yr_hi = torch.cat((yr_lo, torch.zeros(48, 16)), dim=1)
    res_np = _UnifiedV20CouplingBase._split_two_sample_residuals(
        xr_lo, yr_lo, ell=ell_b, cvx_mu_gain=0.58, wv_tail_gain=0.95, return_tail=True
    )
    res_pt = _UnifiedV20CouplingBase._split_two_sample_residuals(
        xr_hi, yr_hi, ell=ell_b, cvx_mu_gain=0.58, wv_tail_gain=0.95, return_tail=True
    )
    for a_v, b_v in zip(res_np, res_pt):
        assert abs(a_v - b_v) < 1e-5, f"P3G-4 _split_two_sample_residuals NumPy vs Torch mismatch: {res_np} vs {res_pt}"


def test_unified_v20_phase3h_fused_ns5_spatial_h3_and_deep_g_h1_gate() -> None:
    """Phase 3H 3H-1 + 3H-2: _quintic_ns5_fused 70-decade parity, spatial-only H3, & deep non-spatial G H1 gate."""
    from particlegan._unified_v20.optimizer import (
        _quintic_ns5_fused,
        collect_conv_layouts,
        quintic_orthogonalize_batched,
    )

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    gen = torch.Generator().manual_seed(2026380)

    # 1. 3H-1: _quintic_ns5_fused matches quintic_orthogonalize_batched(..., steps=5) across 70 decades,
    #    both augmented (post_settle=False) & post_settle=True, tall/wide shapes, precomputed_frob, & mult_batch!
    for shape in ((2, 16, 32), (1, 32, 16), (2, 24, 24)):
        mats = torch.randn(shape, generator=gen)
        for post_settle in (False, True):
            for s_base in (0.0, 0.05):
                for sc in (1e-35, 1.0, 1e35):
                    m_sc = mats * sc
                    s_sc = s_base * sc
                    mult_f = -0.014
                    ref = quintic_orthogonalize_batched(m_sc, steps=5, smoothing=s_sc, post_settle=post_settle) * mult_f
                    got = _quintic_ns5_fused(m_sc, smoothing=s_sc, post_settle=post_settle, mult_batch=mult_f)
                    rel = float((got - ref).norm().item() / max(float(ref.norm().item()), 1e-12))
                    assert rel < 5.5e-5, f"_quintic_ns5_fused parity failed for {shape} ps={post_settle} s={s_base} sc={sc}: {rel}"
                    if sc == 1.0:
                        frob_v = m_sc.flatten(1).norm(dim=1)
                        got_pf = _quintic_ns5_fused(
                            m_sc,
                            smoothing=s_sc,
                            post_settle=post_settle,
                            precomputed_frob=frob_v,
                            frob_verified=True,
                            s_nonneg=True,
                            mult_batch=mult_f,
                        )
                        rel_pf = float((got_pf - ref).norm().item() / max(float(ref.norm().item()), 1e-12))
                        assert rel_pf < 5.5e-5, f"_quintic_ns5_fused precomputed_frob parity failed: {rel_pf}"

    # 2. 3H-1: Spatial Conv2d keeps PE_2step/3step while non-spatial 2D Linear & 1x1 Conv2d route to fused 5-step NS!
    c_sp = nn.Conv2d(16, 16, 3, padding=1, bias=False)
    c_1x1 = nn.Conv2d(16, 16, 1, bias=False)
    lin_2d = nn.Linear(16, 16, bias=False)
    m_mix = nn.Sequential(c_sp, c_1x1, lin_2d)
    opt_mix = UnifiedV20Optimizer(m_mix.parameters(), lr=0.01, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=False, h3_pe=True)
    opt_mix._conv_layouts.update(collect_conv_layouts([m_mix]))
    for p in m_mix.parameters():
        p.grad = torch.randn(p.shape, generator=gen)
    opt_mix.step()
    assert opt_mix.pe_step_counts[3] == 1, f"spatial Conv2d must keep PE_3step, got {opt_mix.pe_step_counts}"
    assert opt_mix.pe_step_counts[5] == 2, f"1x1 Conv2d & Linear must route to fused 5-step NS, got {opt_mix.pe_step_counts}"

    # 3. 3H-2: Deep (>=8L) non-spatial generator disables H1 momentum (0 h1_m_buf allocated),
    #    while shallow 3L MLP & spatial Conv2d generator retain H1 BF16 h1_m_buf cleanly!
    deep_g = nn.Sequential(*[nn.Linear(16, 16, bias=False) for _ in range(10)])
    shallow_g = nn.Sequential(*[nn.Linear(16, 16, bias=False) for _ in range(3)])
    conv_g = nn.Sequential(*[nn.Conv2d(16, 16, 3, padding=1, bias=False) for _ in range(10)])
    for mod, expect_h1, label in ((deep_g, False, "10L MLP"), (shallow_g, True, "3L MLP"), (conv_g, True, "10L Conv2d")):
        opt_g = UnifiedV20Optimizer(mod.parameters(), lr=0.01, betas=(0.0, 0.999), smoothing=0.0061, h1_h4=True, h3_pe=True)
        opt_g._conv_layouts.update(collect_conv_layouts([mod]))
        for _ in range(3):
            for p in mod.parameters():
                p.grad = torch.randn(p.shape, generator=gen)
            opt_g.step()
        has_buf = any("h1_m_buf" in opt_g.state[p] for p in mod.parameters())
        assert has_buf is expect_h1, f"3H-2 H1 gate mismatch for {label}: got has_buf={has_buf}, expected {expect_h1}"


def test_unified_v20_phase3j_1_multi_obj_direction_blend_bounce_gate() -> None:
    """Phase 3J 3J-1 (M1_ece_gate): e_ce bounce gate applies ONLY on multi-objective direction_blend (K>=2); K=1 stays universal."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    gen = torch.Generator().manual_seed(2026391)

    drift = torch.randn(16, 16, generator=gen)
    drift = drift / drift.norm()
    bounce_v = torch.randn(16, 16, generator=gen)
    bounce_v = bounce_v - (bounce_v * drift).sum() * drift
    bounce_v = bounce_v / bounce_v.norm()

    # 1. Weak-drift antipodal flip (e_ce <= 0):
    #    - Single-objective (K=1, _protected is None): universal H1 bounce damping boosts drift cosine!
    #    - Multi-objective (K=2, _protected.shape[0] == 2): M1_ece_gate disables bounce cancellation (e_ce <= 0)!
    cos_by_k: dict[int, float] = {}
    for k_obj in (1, 2):
        p_t = nn.Parameter(torch.zeros(16, 16))
        opt_t = UnifiedV20Optimizer(
            [p_t], lr=0.02, betas=(0.0, 0.999), smoothing=0.0, direction_blend=True, h1_h4=True, h3_pe=True
        )
        cos_last = 0.0
        for t in range(16):
            sign = 1.0 if (t % 2 == 0) else -1.0
            gt = 0.08 * drift + sign * bounce_v
            w0 = p_t.detach().clone()
            opt_t.zero_grad()
            if k_obj == 1:
                loss_1 = (p_t * gt).sum()
                opt_t.backward_with_protected(loss_1, None)
                assert opt_t._protected is None and opt_t._protected_single_exact is True
            else:
                # Two aligned protected objectives summing to gt -> _protected.shape[0] == 2, total grad == gt
                loss_a = (p_t * (0.5 * gt)).sum()
                loss_b = (p_t * (0.5 * gt)).sum()
                opt_t.bind_protected_losses([loss_a, loss_b])
                assert opt_t._protected is not None and int(opt_t._protected.shape[0]) == 2
                (loss_a + loss_b).backward()
            opt_t.step()
            dw = p_t.detach() - w0
            cos_last = float((dw * (-drift)).sum().item() / max(float(dw.norm().item()), 1e-12))
        assert opt_t._h1_ema_c1 < -0.50 and opt_t._h1_ema_cema <= 0.0
        cos_by_k[k_obj] = cos_last

    assert cos_by_k[2] < 0.15, f"3J-1 multi-objective e_ce<=0 should not damp mode gradient: {cos_by_k}"
    assert cos_by_k[1] > cos_by_k[2] + 0.15, (
        f"3J-1 single-objective universal bounce damping must strongly boost drift cosine vs K=2: {cos_by_k}"
    )

    # 2. Multi-objective (K=2) WITH coherent positive drift (e_ce > 0.10) STILL engages bounce damping!
    p_m = nn.Parameter(torch.zeros(16, 16))
    opt_m = UnifiedV20Optimizer(
        [p_m], lr=0.02, betas=(0.0, 0.999), smoothing=0.0, direction_blend=True, h1_h4=True, h3_pe=True
    )
    cos_raw_m = 0.0
    cos_step_m = 0.0
    for t in range(16):
        sign = 1.0 if (t % 2 == 0) else -1.0
        gt = 0.60 * drift + sign * bounce_v
        w0 = p_m.detach().clone()
        opt_m.zero_grad()
        loss_a = (p_m * (0.5 * gt)).sum()
        loss_b = (p_m * (0.5 * gt)).sum()
        opt_m.bind_protected_losses([loss_a, loss_b])
        (loss_a + loss_b).backward()
        opt_m.step()
        dw = p_m.detach() - w0
        cos_raw_m = float((-gt * (-drift)).sum().item() / gt.norm().item())
        cos_step_m = float((dw * (-drift)).sum().item() / max(float(dw.norm().item()), 1e-12))
    assert opt_m._h1_ema_c1 < -0.25 and opt_m._h1_ema_cema > 0.10
    assert cos_step_m > cos_raw_m + 0.10, f"3J-1 multi-obj drift-consistent bounce failed: {cos_step_m} vs {cos_raw_m}"

    # 3. Verify clean reversion of 3I-1's transient _step_is_singular_manifold flag on record
    rec_chk = UnifiedV20StepRecord()
    assert not hasattr(rec_chk, "_step_is_singular_manifold")


if __name__ == "__main__":
    for run_mode in ("trainer", "bounce"):
        info = measure_synthetic_dcgan_opt_state_bytes("unified_v20", mode=run_mode)
        print(json.dumps(info, sort_keys=True))
