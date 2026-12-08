"""CPU-only contract, invariant, continuation, clockfree, and DCGAN opt-state tests for ``unified_v19``."""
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

import torch
from torch import nn

import particlegan as pg
import particlegan._unified_v19.critic as c19
from particlegan._unified_v19.obs_metric import (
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
    UnifiedV19StepRecord,
    get_recipe,
    get_recipe_fields,
    init,
    learning_rate_scales,
)
from particlegan._unified_v19.critic import _etc_splitmix_randn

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
    recipe_name: str = "unified_v19",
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
    """Measure CPU DCGAN Conv2d discriminator & generator optimizer tensor state bytes.

    Modes:
      - ``"trainer"``: end-to-end ``GANTrainer.step()`` on ``DCGANGenerator`` + ``DCGANCritic``.
      - ``"bounce"``: direct period-2 alternating critic gradient stress on ``DCGANCritic``
        (reproduces the ``_CRITIC_WHOLE_FLIP_*`` bounce trigger that allocates ``8 B/param``
        = ``89.25 MB`` on ``dcgan_r256`` in ``unified_v18``).
    """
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


def test_unified_v19_recipe_resolution_public_api_and_forge_wiring():
    assert pg.DEFAULT_RECIPE == "unified_v19"
    recipe = get_recipe("unified_v19")
    assert get_recipe_fields("unified_v19") == asdict(recipe)

    idea_path = REPO_ROOT / "configs/forge/ideas/unified-v19.json"
    idea = json.loads(idea_path.read_text())
    assert idea["schema_version"] == 3
    assert idea["id"] == "unified-v19"
    assert idea["parent"] == "unified-v18"
    assert idea["trainer_family"] == "unified"

    actual = json.loads(json.dumps(asdict(recipe)))
    for field, value in idea["recipe_overrides"].items():
        if field != "name":
            assert actual[field] == value, f"recipe field mismatch on {field}: {actual[field]!r} != {value!r}"

    assert actual["optimizer_family"] == "unified_v19_equil"
    assert actual["critic_formulation"] == "unified_v19"
    assert actual["prior_regularizer"] == "unified_v19"
    assert actual["rhbi_self_coupling"] == "feydy_atomic_v19"

    # Strictly constant LR contract
    assert actual["lr_floor"] == 1.0
    assert actual["network_lr_floor"] == 1.0
    r_sched = recipe.replace(total_steps=1000)
    for step in (0, 1, 500, 999, 1000):
        net_s, prior_s = learning_rate_scales(step, r_sched)
        assert math.isclose(net_s, 1.0, abs_tol=1e-12)
        assert math.isclose(prior_s, 1.0, abs_tol=1e-12)

    for export_name in (
        "UnifiedV19CondFiberBank",
        "UnifiedV19CouplingLoss",
        "UnifiedV19CriticAdam",
        "UnifiedV19CriticPenalty",
        "UnifiedV19GANLoss",
        "UnifiedV19Optimizer",
        "UnifiedV19PriorRegularizer",
        "UnifiedV19StepRecord",
        "bind_unified_v19_record",
        "record_unified_v19_generator_probe",
    ):
        assert hasattr(pg, export_name), f"missing top-level export {export_name}"

    # Public API construction drops caller ema_critic and binds UnifiedV19CondFiberBank
    gen = SimpleMLPGenerator(z_dim=2, hidden_dim=16, n_hidden=1, out_dim=2)
    disc = SimpleMLPDiscriminator(in_dim=2, hidden_dim=16, n_hidden=1, fourier=2)
    prior = MoGParticlePrior(num_particles=16, z_dim=2, sigma=0.05)
    for opt_family in ("unified_v19_equil", "formulation", "adam"):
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
        assert isinstance(opt_d.record.cond_fiber_bank, UnifiedV19CondFiberBank)

    # Strict schema isolation: v19 rejects v18 packets and tampered bounds
    t18 = _make_mlp_trainer("unified_v18", seed=0)
    t19 = _make_mlp_trainer("unified_v19", seed=0)
    try:
        t19.opt_d.record.load_state_dict(t18.opt_d.record.state_dict())
    except ValueError:
        pass
    else:
        raise AssertionError("unified_v19 observer record must reject unified_v18 packet")
    try:
        t19.opt_d.load_state_dict(t18.opt_d.state_dict())
    except ValueError:
        pass
    else:
        raise AssertionError("UnifiedV19Optimizer must reject UnifiedV18Optimizer state_dict")

    rec = UnifiedV19StepRecord()
    valid = rec.state_dict()
    assert valid["formulation"] == "unified_v19"
    assert "etc_phase" in valid["unified_v19"]
    for bad_key, bad_vals in (
        ("etc_phase", (-0.1, 1.0, float("nan"), float("inf"), True)),
        ("ema_rt", (-1.1, 1.1, float("nan"), float("inf"), True)),
        ("p_mem", (-0.1, 1.1, float("nan"), float("inf"), True)),
    ):
        for bad_val in bad_vals:
            tampered = copy.deepcopy(valid)
            tampered["unified_v19"][bad_key] = bad_val
            try:
                rec.load_state_dict(tampered)
            except ValueError:
                pass
            else:
                raise AssertionError(f"UnifiedV19StepRecord must reject {bad_key}={bad_val!r}")

    # Forge wiring: techniques, clockfree source_audit, and adapter preflight
    loaded_idea = planning.load_idea(REPO_ROOT, "unified-v19")
    sig = techniques.technique_signature(recipe)
    assert sig["mechanisms"]["unified_v19_equil_optimizer"] is True
    assert sig["mechanisms"]["unified_v19_pullback"] is True

    audit = clockfree.source_audit(asdict(recipe), {})
    assert audit["unexplained_clock_dependencies"] == []
    for name in (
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
        assert f"particlegan/_unified_v19/{name}" in audit["source_sha256"]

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


def test_unified_v19_zero_forbidden_primitives_static_and_runtime(monkeypatch):
    forbidden_attrs = {"svd", "svdvals", "eigh", "eigvalsh", "pinv", "pinverse"}
    v19_dir = REPO_ROOT / "particlegan/_unified_v19"
    py_files = sorted(v19_dir.glob("*.py"))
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

    # Runtime semantic guard: forbid autograd.grad and svd/eigh/pinv during actual MLP + Conv2d training steps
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

    # 1. MLP trainer steps
    tr_mlp = _make_mlp_trainer("unified_v19", seed=0)
    rng = torch.Generator().manual_seed(77)
    for _ in range(3):
        tr_mlp.step(torch.randn(32, 2, generator=rng))

    # 2. Wide spatial Conv2d trainer steps across ETC + p_mem + critic_dom_gate + cov_down_gate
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
    recipe = get_recipe("unified_v19").replace(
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
    tr_conv.step(0.25 * x_hi)  # scale-down shock exercising cov_down_gate


def test_unified_v19_fresh_process_checkpoint_continuation_across_boundaries():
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
        # First 4 batches at unit scale (builds ema_data_scale ~ ref_ds);
        # steps 4..7 apply a 0.20x scale-down shock while ETC, p_mem, and critic_dom_gate are active!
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
    recipe = get_recipe("unified_v19").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    return GANTrainer(recipe, gen, disc, prior=prior, seed=seed)

mode = sys.argv[1]
batches = torch.load({str(batches_path)!r}, weights_only=True)
if mode == "ref":
    tr = make_spatial_trainer(seed=0)
    for i in range(4):
        tr.step(batches[i])
    # Position state right at the ETC + p_mem + critic_dom_gate + cov_down_gate activation boundary
    rec = tr.opt_d.record
    rec.ema_push_res = 0.12
    rec.ema_margin = 0.55
    rec.margin_initialized = True
    rec.ema_rt = 0.55
    rec.p_mem = 0.80
    rec._thermal_scale = 1.0
    ref_ds = float(rec.ema_data_scale)
    assert ref_ds > 0.0
    # Seed ref scale high so step 4 (0.20x shock batch) genuinely crosses cov_down_gate > 0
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

    # Confirm all four mechanism boundaries were genuinely active across the checkpoint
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


def test_unified_v19_clockfree_invariance_and_determinism():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # 1. Zero global RNG pollution from ETC SplitMix64 Box-Muller
    cpu_before = torch.get_rng_state()
    py_before = random.getstate()
    z1 = _etc_splitmix_randn((32, 32), 0.3712, 0, torch.device("cpu"))
    z2 = _etc_splitmix_randn((32, 32), 0.3712, 0, torch.device("cpu"))
    z3 = _etc_splitmix_randn((32, 32), 0.3712, 1, torch.device("cpu"))
    assert torch.equal(z1, z2)
    assert not torch.equal(z1, z3)
    assert torch.equal(cpu_before, torch.get_rng_state())
    assert py_before == random.getstate()

    # 2. Exact determinism (seed=0 vs seed=0) AND clock-free horizon invariance (total_steps=50 vs 5000)
    t_a = _make_mlp_trainer("unified_v19", seed=0, total_steps=50)
    t_b = _make_mlp_trainer("unified_v19", seed=0, total_steps=50)
    t_long = _make_mlp_trainer("unified_v19", seed=0, total_steps=5000)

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


def test_unified_v19_synthetic_dcgan_opt_state_bytes_helper():
    healthy = measure_synthetic_dcgan_opt_state_bytes("unified_v19", mode="trainer", steps=10)
    bounce = measure_synthetic_dcgan_opt_state_bytes("unified_v19", mode="bounce", steps=16)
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


def test_unified_v19_singular_manifold_weakref_cache_and_continuation():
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

    recipe = get_recipe("unified_v19").replace(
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

    # GC address-recycling stress test + in-place mutation invalidation + restore/deepcopy clear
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

    # O(d), shift, scale, and 4D-singleton invariance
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

    # Fresh-process exact checkpoint continuation across singular 2D-in-R^6 submanifold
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
    r = get_recipe("unified_v19").replace(z_dim=4, num_particles=32, prior_kind="mog", training_precision="float32", total_steps=50)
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


def test_unified_v19_bn_eval_probe_zero_mutation_and_continuation(monkeypatch):
    """Verify BN D.eval() probe: 0 calls off-manifold, 0 BN/RNG mutation, canonical Karras 0.60/0.25 gating, & fresh-process ckpt parity."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    gen = DCGANGenerator(32, 16, 16, 64)
    disc = DCGANCritic(32, 16, 64)
    prior = MoGParticlePrior(num_particles=32, z_dim=16, sigma=0.05)
    init.deterministic_orthogonal_(gen, seed=0)
    init.deterministic_orthogonal_(disc, seed=1)
    init.deterministic_orthogonal_(prior, seed=2)
    recipe = get_recipe("unified_v19").replace(
        z_dim=16, num_particles=32, prior_kind="mog", training_precision="float32", total_steps=100
    )
    tr = GANTrainer(recipe, gen, disc, prior=prior, seed=0)

    disc_eval_calls = [0]
    orig_eval = c19._eval_v19_probe_forward

    def _wrapped_eval(mod, *args, **kwargs):
        if mod is disc:
            disc_eval_calls[0] += 1
        return orig_eval(mod, *args, **kwargs)

    monkeypatch.setattr(c19, "_eval_v19_probe_forward", _wrapped_eval)

    rng = torch.Generator().manual_seed(42)
    real = torch.empty(8, 3, 32, 32).uniform_(-1.0, 1.0, generator=rng)
    for _ in range(5):
        assert tr.opt_d.record._ema_push_res_t is None
        tr.step(real)
    assert tr.opt_d.record.ema_push_res > 0.26
    assert disc_eval_calls[0] == 0, "BN D.eval() probe must not fire off-manifold (pr >= 0.26)"

    # Active pr < 0.26 probe: verify zero BN buffer mutation & zero RNG mutation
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

    # Semantic control for 13652ec51 BN canonical Karras threshold (0.60/0.25):
    # On-manifold (fake_onman close to real so ema_push_res stays < 0.26):
    # moderate transient eval separation (r_t = 0.50 > non-BN 0.27, < BN 0.60) keeps p_mem == 0.0,
    # whereas genuine memorization (r_t = 1.0 > 0.60) drives p_mem > 0.50.
    rec_bn = tr.opt_d.record
    rec_bn.ema_push_res = 0.14
    rec_bn.ema_margin = 0.30
    rec_bn.margin_initialized = True
    rec_bn.ema_rt = 0.0
    rec_bn.p_mem = 0.0
    fake_onman = real + 0.05 * torch.empty_like(real).uniform_(-1.0, 1.0, generator=rng)
    n_bn = int(real.shape[0])
    r_tr = torch.cat((torch.full((6, 1), 0.25), torch.full((n_bn - 6, 1), -0.25)), dim=0)  # r_t = (6-2)/8 = 0.50
    f_tr = -r_tr
    monkeypatch.setattr(c19, "_eval_v19_probe_forward", lambda _m, _a, _k, _r: torch.cat((r_tr, f_tr), dim=0))
    for _ in range(40):
        rec_bn.observe_margin_and_scale(rl, fl, x_real=real, x_fake=fake_onman)
    assert rec_bn.ema_rt > 0.35, f"BN eval probe did not feed ema_rt: {rec_bn.ema_rt}"
    assert rec_bn.p_mem == 0.0, f"BN transient r_t=0.50 falsely latched p_mem={rec_bn.p_mem}"

    r_mem = torch.full((n_bn, 1), 0.35)
    f_mem = torch.full((n_bn, 1), -0.35)
    monkeypatch.setattr(c19, "_eval_v19_probe_forward", lambda _m, _a, _k, _r: torch.cat((r_mem, f_mem), dim=0))
    for _ in range(30):
        rec_bn.observe_margin_and_scale(rl, fl, x_real=real, x_fake=fake_onman)
    assert rec_bn.p_mem > 0.50, f"genuine BN memorization failed to climb: p_mem={rec_bn.p_mem}"
    monkeypatch.setattr(c19, "_eval_v19_probe_forward", orig_eval)

    # Fresh-process exact checkpoint continuation on BN DCGANCritic across pr < 0.26 boundary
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
    r = get_recipe("unified_v19").replace(z_dim=16, num_particles=32, prior_kind="mog", training_precision="float32", total_steps=50)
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


if __name__ == "__main__":
    for run_mode in ("trainer", "bounce"):
        info = measure_synthetic_dcgan_opt_state_bytes("unified_v19", mode=run_mode)
        print(json.dumps(info, sort_keys=True))
