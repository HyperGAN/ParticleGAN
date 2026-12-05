"""Scaffold, invariant, Forge-wiring, and fresh-process continuation tests for ``unified_v18``."""
from __future__ import annotations

import ast
import copy
from dataclasses import asdict, fields
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import torch
from torch import nn
import torch.autograd.forward_ad as fwAD

import particlegan as pg
from experiments.forge import adapters, clockfree, planning, techniques, views
from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator
from particlegan import (
    DEFAULT_RECIPE,
    GANTrainer,
    MoGParticlePrior,
    Recipe,
    UnifiedV18CondFiberBank,
    UnifiedV18StepRecord,
    get_recipe,
    get_recipe_fields,
    init,
    unwrap_prior,
)
from particlegan._unified_v18.critic import _etc_splitmix_randn

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_trainer(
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


def test_unified_v18_preset_idea_and_exports():
    assert DEFAULT_RECIPE == "unified_v17"
    assert len(fields(Recipe)) == 179
    assert get_recipe_fields("unified_v18") == asdict(get_recipe("unified_v18"))

    idea = json.loads((REPO_ROOT / "configs/forge/ideas/unified-v18.json").read_text())
    assert idea["schema_version"] == 3
    assert idea["id"] == "unified-v18"
    assert idea["parent"] == "unified-v17"
    assert idea["trainer_family"] == "unified"

    actual = json.loads(json.dumps(asdict(get_recipe("unified_v18"))))
    for field, value in idea["recipe_overrides"].items():
        if field != "name":
            assert actual[field] == value, f"recipe field mismatch on {field}"

    assert actual["optimizer_family"] == "unified_v18_equil"
    assert actual["critic_formulation"] == "unified_v18"
    assert actual["prior_regularizer"] == "unified_v18"
    assert actual["rhbi_self_coupling"] == "feydy_atomic_v18"

    for export_name in (
        "UnifiedV18CondFiberBank",
        "UnifiedV18CouplingLoss",
        "UnifiedV18CriticAdam",
        "UnifiedV18CriticPenalty",
        "UnifiedV18GANLoss",
        "UnifiedV18Optimizer",
        "UnifiedV18PriorRegularizer",
        "UnifiedV18StepRecord",
        "bind_unified_v18_record",
        "record_unified_v18_generator_probe",
    ):
        assert hasattr(pg, export_name), f"missing top-level export {export_name}"


def test_unified_v18_drops_caller_ema_critic():
    gen = SimpleMLPGenerator(z_dim=2, hidden_dim=16, n_hidden=1, out_dim=2)
    disc = SimpleMLPDiscriminator(in_dim=2, hidden_dim=16, n_hidden=1, fourier=2)
    prior = MoGParticlePrior(num_particles=16, z_dim=2, sigma=0.05)

    for opt_family in ("unified_v18_equil", "formulation", "adam"):
        recipe = get_recipe("unified_v18").replace(
            z_dim=2,
            num_particles=16,
            optimizer_family=opt_family,
            optimizer_smoothing=(0.0 if opt_family in ("formulation", "adam") else 0.0061),
            constraint_geometry_mode=("none" if opt_family in ("formulation", "adam") else "direction_blend"),
        )
        _, opt_d = recipe.make_optimizers(gen, disc, prior, ema_critic=copy.deepcopy(disc))
        assert opt_d.ema_critic is None, f"ema_critic was retained for optimizer_family={opt_family}"
        assert "ema" not in opt_d.state_dict()
        assert isinstance(opt_d.record.cond_fiber_bank, UnifiedV18CondFiberBank)


def test_unified_v18_schema_rejects_v17_and_tampered_packets():
    t17 = _make_trainer("unified_v17", seed=0)
    t18 = _make_trainer("unified_v18", seed=0)
    # Cross-version checkpoint must be rejected (strict schema isolation)
    try:
        t18.opt_d.record.load_state_dict(t17.opt_d.record.state_dict())
    except ValueError:
        pass
    else:
        raise AssertionError("unified_v18 observer record must reject unified_v17 packet")

    # UnifiedV18StepRecord rejects missing/invalid etc_phase and wrong formulation tag
    rec = UnifiedV18StepRecord()
    valid = rec.state_dict()
    assert valid["formulation"] == "unified_v18"
    assert "etc_phase" in valid["unified_v18"]

    bad_form = copy.deepcopy(valid)
    bad_form["formulation"] = "unified_v17"
    try:
        rec.load_state_dict(bad_form)
    except ValueError:
        pass
    else:
        raise AssertionError("UnifiedV18StepRecord must reject non-unified_v18 formulation")

    for bad_phase in (-0.1, 1.0, float("nan"), float("inf"), True):
        tampered = copy.deepcopy(valid)
        tampered["unified_v18"]["etc_phase"] = bad_phase
        try:
            rec.load_state_dict(tampered)
        except ValueError:
            pass
        else:
            raise AssertionError(f"UnifiedV18StepRecord must reject etc_phase={bad_phase!r}")


def test_unified_v18_etc_invariants_and_hygiene():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    # 1. SplitMix64 Box-Muller determinism & zero global RNG pollution
    cpu_before = torch.get_rng_state()
    py_before = random.getstate()
    z1 = _etc_splitmix_randn((32, 32), 0.3712, 0, torch.device("cpu"))
    z2 = _etc_splitmix_randn((32, 32), 0.3712, 0, torch.device("cpu"))
    z3 = _etc_splitmix_randn((32, 32), 0.3712, 1, torch.device("cpu"))
    assert torch.equal(z1, z2)
    assert not torch.equal(z1, z3)
    assert torch.equal(cpu_before, torch.get_rng_state())
    assert py_before == random.getstate()

    # 2. 2D-vs-4D reshape parity, duplicate-atom guard, clustered guard, fwAD dual guard, & clean capture hygiene
    disc_4d = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 1))
    disc_2d = copy.deepcopy(disc_4d)
    gen_dummy = nn.Linear(4, 3 * 8 * 8)
    prior_dummy = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    recipe = get_recipe("unified_v18").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    _, opt_d4 = recipe.make_optimizers(gen_dummy, disc_4d, prior_dummy)
    _, opt_d2 = recipe.make_optimizers(gen_dummy, disc_2d, prior_dummy)
    rec4, rec2 = opt_d4.record, opt_d2.record
    rec4.ema_push_res = 0.10
    rec2.ema_push_res = 0.10

    g = torch.Generator().manual_seed(77)
    x4 = torch.randn(16, 3, 8, 8, generator=g)
    x2 = x4.reshape(16, -1).clone()

    # Global RNG check across prepare_step_etc + forward
    cpu_before = torch.get_rng_state()
    py_before = random.getstate()
    rec4.prepare_step_etc(x4)
    rec2.prepare_step_etc(x2)
    assert rec4._etc_active and rec2._etc_active
    assert float(rec4._etc_eff_rho.item()) > 0.50
    assert torch.allclose(rec4._etc_eff_rho, rec2._etc_eff_rho, atol=1e-6, rtol=1e-6)

    seen_4: list[torch.Tensor] = []
    seen_2: list[torch.Tensor] = []
    h4 = disc_4d[0].register_forward_pre_hook(lambda _m, inp: seen_4.append(inp[0].detach().clone()))
    h2 = disc_2d[0].register_forward_pre_hook(lambda _m, inp: seen_2.append(inp[0].detach().clone()))
    try:
        out4 = disc_4d(x4)
        out2 = disc_2d(x2)
        assert torch.allclose(seen_4[0].reshape(16, -1), seen_2[0], atol=1e-6, rtol=1e-6)
        assert torch.allclose(out4, out2, atol=1e-5, rtol=1e-5)
        # Perturbation is nonzero on high-r_nn continuous data
        assert float((seen_4[0] - x4).abs().max().item()) > 1e-3
        # Law 2 fwAD live capture pairs D(x_tilde) with its exact perturbed endpoint x_tilde,
        # while Law 3 t1c OT capture receives clean raw_x (zero tangent noise leak into OT coupling!).
        assert rec4._live_captures and torch.equal(rec4._live_captures[-1][3], seen_4[0])
        t1c_entry = next(iter(rec4._capture_ring.values()))
        assert torch.equal(t1c_entry[0].detach(), x4)

        # fwAD dual-tensor guard: dual forward MUST NOT be perturbed by ETC
        with fwAD.dual_level():
            tangent = torch.randn(x4.shape, generator=g)
            x_dual = fwAD.make_dual(x4, tangent)
            _ = disc_4d(x_dual)
            p_seen, t_seen = fwAD.unpack_dual(seen_4[-1])
            assert torch.equal(p_seen, x4)
            assert t_seen is None or torch.equal(t_seen, tangent)
    finally:
        h4.remove()
        h2.remove()
        rec4.clear_step_etc()
        rec2.clear_step_etc()
    assert torch.equal(cpu_before, torch.get_rng_state())
    assert py_before == random.getstate()

    # O(d) orthogonal rotation equivariance on flat dim <= 8192: Q @ delta(x) == delta(Q @ x)
    q_mat, _ = torch.linalg.qr(torch.randn(16, 16, generator=torch.Generator().manual_seed(11)))
    x_rot_base = torch.randn(12, 16, generator=torch.Generator().manual_seed(12))
    x_rot_q = x_rot_base @ q_mat.T
    d_lin_a = nn.Linear(16, 1)
    d_lin_b = copy.deepcopy(d_lin_a)
    _, opt_ra = recipe.make_optimizers(nn.Linear(4, 16), d_lin_a, prior_dummy)
    _, opt_rb = recipe.make_optimizers(nn.Linear(4, 16), d_lin_b, prior_dummy)
    opt_ra.record.ema_push_res = 0.10
    opt_rb.record.ema_push_res = 0.10
    opt_ra.record.prepare_step_etc(x_rot_base)
    opt_rb.record.prepare_step_etc(x_rot_q)
    seen_a: list[torch.Tensor] = []
    seen_b: list[torch.Tensor] = []
    ha = d_lin_a.register_forward_pre_hook(lambda _m, inp: seen_a.append(inp[0].detach().clone()))
    hb = d_lin_b.register_forward_pre_hook(lambda _m, inp: seen_b.append(inp[0].detach().clone()))
    try:
        _ = d_lin_a(x_rot_base)
        _ = d_lin_b(x_rot_q)
        delta_a = seen_a[0] - x_rot_base
        delta_b = seen_b[0] - x_rot_q
        assert float(delta_a.abs().max().item()) > 1e-3
        assert torch.allclose(delta_a @ q_mat.T, delta_b, atol=1e-5, rtol=1e-5)
    finally:
        ha.remove()
        hb.remove()
        opt_ra.record.clear_step_etc()
        opt_rb.record.clear_step_etc()

    # Duplicate-atom guard (discrete codebook / ByteGAN): dup_frac > 0.05 -> eff_rho == 0.0
    atoms = torch.randn(4, 3, 8, 8, generator=torch.Generator().manual_seed(9))
    x_dup = atoms[torch.arange(16) % 4]
    rec4.prepare_step_etc(x_dup)
    assert float(rec4._etc_eff_rho.item()) == 0.0
    rec4.clear_step_etc()

    # Law 4.1 dominance-gated spatial critic capacity control:
    # non-spatial MLPs & narrow critics (max_spatial_m <= 48) have zero cubic decay;
    # wide spatial critics (max_spatial_m >= 128) decay spatial Conv2d & head while keeping 0 B opt_d state.
    wide_d = nn.Sequential(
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
    narrow_d = nn.Sequential(
        nn.Conv2d(3, 24, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(24, 48, 3, stride=2, padding=1),
        nn.SiLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(48, 1),
    )
    init.deterministic_orthogonal_(wide_d, seed=3)
    init.deterministic_orthogonal_(narrow_d, seed=4)
    for is_wide, mod_proto in ((True, wide_d), (False, narrow_d)):
        mod_dom = copy.deepcopy(mod_proto)
        mod_off = copy.deepcopy(mod_proto)
        _, opt_dom = recipe.make_optimizers(gen_dummy, mod_dom, prior_dummy)
        _, opt_off = recipe.make_optimizers(gen_dummy, mod_off, prior_dummy)
        for opt_c, mod_c, em in ((opt_dom, mod_dom, 0.50), (opt_off, mod_off, -0.10)):
            opt_c.record.ema_push_res = 0.10
            opt_c.record.ema_margin = em
            opt_c.record.margin_initialized = True
            opt_c.zero_grad()
            mod_c(x4).square().mean().backward()
            opt_c.step()
        # Zero tensor state on every multi-element weight (Conv2d & Linear weights -> 0 B/param)
        for p_c, st in opt_dom.state.items():
            if isinstance(p_c, torch.Tensor) and p_c.numel() > 1 and isinstance(st, dict):
                tb = sum(v.numel() * v.element_size() for v in st.values() if isinstance(v, torch.Tensor))
                assert tb == 0, f"multi-element critic weight allocated {tb} tensor state bytes"
        # Semantic control: wide spatial critic activates Law 4.1 dominance decay; narrow (<=48) stays untouched
        w_dom = mod_dom[-1].weight.detach()
        w_off = mod_off[-1].weight.detach()
        if is_wide:
            assert float(w_dom.norm().item()) < float(w_off.norm().item())
        else:
            assert torch.equal(w_dom, w_off)


def test_unified_v18_step_determinism_and_fresh_process_continuation():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    t18_a = _make_trainer("unified_v18", seed=0)
    t18_b = _make_trainer("unified_v18", seed=0)

    gen_rng = torch.Generator().manual_seed(12345)
    batches = [torch.randn(32, 2, generator=gen_rng) for _ in range(6)]

    for step_idx in range(3):
        out_a = t18_a.step(batches[step_idx], collect_stats=True)
        out_b = t18_b.step(batches[step_idx], collect_stats=True)
        assert set(out_a.keys()) == set(out_b.keys())
        for key in out_a:
            if key == "penalty_stats":
                continue
            va, vb = out_a[key], out_b[key]
            if isinstance(va, torch.Tensor):
                assert torch.equal(va, vb), f"step {step_idx + 1} mismatch on {key}"
            else:
                assert va == vb, f"step {step_idx + 1} mismatch on {key}"

    # Fresh-process subprocess continuation across active ETC + Law 4.1 dominance boundary on wide spatial Conv2d critic
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        ckpt_path = tmp / "ckpt.pt"
        ref_path = tmp / "ref.pt"
        res_path = tmp / "res.pt"
        batches_path = tmp / "batches.pt"

        # 8 batches of high-r_nn 16x16x3 images so ETC is active once ema_push_res < 0.35
        bg = torch.Generator().manual_seed(2026)
        img_batches = [torch.randn(8, 3, 8, 8, generator=bg) for _ in range(8)]
        torch.save(img_batches, batches_path)

        driver = f"""
import sys, torch
from torch import nn
from pathlib import Path
from particlegan import GANTrainer, MoGParticlePrior, get_recipe, init

torch.use_deterministic_algorithms(True)
torch.set_num_threads(1)

def make_spatial_trainer(seed=0):
    gen = nn.Sequential(nn.Linear(4, 16), nn.Unflatten(1, (1, 4, 4)), nn.ConvTranspose2d(1, 3, 4, stride=2, padding=1))
    disc = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1), nn.SiLU(),
        nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.SiLU(),
        nn.Conv2d(128, 128, 3, stride=2, padding=1), nn.SiLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 1),
    )
    prior = MoGParticlePrior(num_particles=16, z_dim=4, sigma=0.05)
    init.deterministic_orthogonal_(gen, seed=seed)
    init.deterministic_orthogonal_(disc, seed=seed + 1)
    init.deterministic_orthogonal_(prior, seed=seed + 2)
    recipe = get_recipe("unified_v18").replace(
        z_dim=4, num_particles=16, prior_kind="mog", training_precision="float32", total_steps=50
    )
    return GANTrainer(recipe, gen, disc, prior=prior, seed=seed)

mode = sys.argv[1]
batches = torch.load({str(batches_path)!r}, weights_only=True)
if mode == "ref":
    tr = make_spatial_trainer(seed=0)
    # Seed record into active ETC + Law 4.1 dominance boundary on step 4 -> step 5 transition
    for i in range(4):
        tr.step(batches[i])
    tr.opt_d.record.ema_push_res = 0.12
    tr.opt_d.record.ema_margin = 0.45
    tr.opt_d.record.margin_initialized = True
    torch.save(tr.state_dict(), {str(ckpt_path)!r})
    for i in range(4, 8):
        tr.step(batches[i])
    assert tr.opt_d.record.etc_phase > 0.0
    torch.save({{"G": tr.G.state_dict(), "D": tr.D.state_dict(), "prior": tr.prior.state_dict(),
                 "opt_g": tr.opt_g.state_dict(), "opt_d": tr.opt_d.state_dict()}}, {str(ref_path)!r})
else:
    tr = make_spatial_trainer(seed=99)
    tr.load_state_dict(torch.load({str(ckpt_path)!r}, weights_only=False))
    for i in range(4, 8):
        tr.step(batches[i])
    torch.save({{"G": tr.G.state_dict(), "D": tr.D.state_dict(), "prior": tr.prior.state_dict(),
                 "opt_g": tr.opt_g.state_dict(), "opt_d": tr.opt_d.state_dict()}}, {str(res_path)!r})
"""
        p1 = subprocess.run([sys.executable, "-c", driver, "ref"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p1.returncode == 0, f"ref subprocess failed:\n{p1.stdout}\n{p1.stderr}"
        p2 = subprocess.run([sys.executable, "-c", driver, "resume"], cwd=str(REPO_ROOT), capture_output=True, text=True)
        assert p2.returncode == 0, f"resume subprocess failed:\n{p2.stdout}\n{p2.stderr}"

        ref_state = torch.load(ref_path, weights_only=False)
        res_state = torch.load(res_path, weights_only=False)
        for key in ("G", "D", "prior", "opt_g", "opt_d"):
            _assert_state_equal(ref_state[key], res_state[key], key)


def test_unified_v18_no_forbidden_primitives_and_forge_wiring():
    forbidden_attrs = {"svd", "svdvals", "eigh", "eigvalsh", "pinv"}
    v18_dir = REPO_ROOT / "particlegan/_unified_v18"
    py_files = sorted(v18_dir.glob("*.py"))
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

    idea = planning.load_idea(REPO_ROOT, "unified-v18")
    recipe = get_recipe("unified_v18")
    sig = techniques.technique_signature(recipe)
    assert sig["mechanisms"]["unified_v18_equil_optimizer"] is True
    assert sig["mechanisms"]["unified_v18_pullback"] is True

    audit = clockfree.source_audit(asdict(recipe), {})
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
        assert f"particlegan/_unified_v18/{name}" in audit["source_sha256"]

    tasks = views.load_tasks(REPO_ROOT)
    for tid in (
        "cap_finite_sample_critic_memorization",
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
