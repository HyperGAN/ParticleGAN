"""CPU-only contract, invariant, continuation, clockfree, DCGAN opt-state, and Pillar A tests for ``unified_v20``."""
from __future__ import annotations

import ast
import copy
from dataclasses import asdict
import gc
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from typing import Any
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
        trainer = GANTrainer(recipe, gen, disc, prior=prior, seed=seed)
        opt_g, opt_d = trainer.opt_g, trainer.opt_d
        for _ in range(steps):
            trainer.step(real)
            if hasattr(opt_d, "_ema_flip_cos"):
                min_ema_flip_cos = min(min_ema_flip_cos, float(opt_d._ema_flip_cos))
            if hasattr(opt_d, "_critic_flip_gain"):
                min_critic_flip_gain = min(min_critic_flip_gain, float(opt_d._critic_flip_gain))
    else:
        opt_g, opt_d = recipe.make_optimizers(gen, disc, prior)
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
    return {
        "recipe": recipe_name,
        "mode": mode,
        "steps": steps,
        "d_param_count": int(d_info["param_count"]),
        "d_state_tensor_bytes": int(d_info["state_tensor_bytes"]),
        "d_state_scalar_tensor_bytes": int(d_info["state_scalar_tensor_bytes"]),
        "d_total_state_bytes": int(d_info["total_state_bytes"]),
        "d_bytes_per_param": float(d_info["state_bytes_per_param"]),
        "d_per_key_bytes": dict(d_info["per_key_bytes"]),
        "projected_dcgan_r256_d_bytes": projected_r256_d_bytes,
        "projected_dcgan_r256_d_mb": float(projected_r256_d_bytes) / float(1024 * 1024),
        "g_total_state_bytes": int(g_info["total_state_bytes"]),
        "total_state_bytes": int(d_info["total_state_bytes"] + g_info["total_state_bytes"]),
        "min_ema_flip_cos": float(min_ema_flip_cos),
        "min_critic_flip_gain": float(min_critic_flip_gain),
    }


def test_unified_v20_recipe_resolution_public_api_and_forge_wiring():
    assert pg.DEFAULT_RECIPE == "unified_v19"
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
    tr.load_state_dict(torch.load({str(ckpt_path)!r}, weights_only=False))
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
    for report in (healthy, bounce):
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
    assert healthy["d_total_state_bytes"] == 0
    assert healthy["total_state_bytes"] == 8
    assert bounce["d_total_state_bytes"] == 0
    assert bounce["projected_dcgan_r256_d_bytes"] == 0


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


if __name__ == "__main__":
    for run_mode in ("trainer", "bounce"):
        info = measure_synthetic_dcgan_opt_state_bytes("unified_v20", mode=run_mode)
        print(json.dumps(info, sort_keys=True))
