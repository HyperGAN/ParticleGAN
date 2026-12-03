"""Integration, fail-closed checkpoint, fresh-process continuation & CUDA tests for WFR-Core."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest
import torch
from torch import nn

from benchmarks.toy_audit.api_four_laws_123 import ResNetGroupNormViTCritic
from experiments.forge import adapters as forge_adapters
from experiments.forge import aligned_laws_adapter
from experiments.forge.mechanisms import MechanismAudit, mechanism_blockers
from particlegan import (
    GANTrainer,
    ParticlePrior,
    WFRCoreOptimizer,
    WFRCoreState,
    bind_formulation_records,
    critic_g_step_mode,
    get_recipe,
    init,
)
from particlegan._wfr_core import RESERVOIR_CAP, SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[1]


def _make_mlp_pair(z_dim: int, x_dim: int, hidden: int = 64, *, seed: int = 0):
    g = init.deterministic_orthogonal_(
        nn.Sequential(nn.Linear(z_dim, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, x_dim)), seed=seed
    )
    d = init.deterministic_orthogonal_(
        nn.Sequential(nn.Linear(x_dim, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, 1)), seed=seed + 1
    )
    return g, d


def test_wfr_core_end_to_end_gan_trainer_and_horizon_invariance():
    """GANTrainer runs cleanly across d=2, d=64, sparse zero-sigma prior & proves horizon invariance."""
    r100 = get_recipe("wfr_core", total_steps=100, batch_size=32, num_particles=64, z_dim=4)
    r5000 = get_recipe("wfr_core", total_steps=5000, batch_size=32, num_particles=64, z_dim=4)
    g1, d1 = _make_mlp_pair(4, 2)
    g2, d2 = deepcopy(g1), deepcopy(d1)
    p1 = init.deterministic_orthogonal_(r100.make_prior(), seed=2)
    p2 = deepcopy(p1)
    t1 = GANTrainer(r100, g1, d1, prior=p1, seed=0)
    t2 = GANTrainer(r5000, g2, d2, prior=p2, seed=0)
    gen = torch.Generator().manual_seed(99)
    for _ in range(5):
        real = torch.randn(32, 2, generator=gen)
        s1 = t1.step(real)
        s2 = t2.step(real)
        assert torch.isfinite(s1["loss_d"]) and torch.isfinite(s1["loss_g"])
        assert torch.equal(s1["loss_g"], s2["loss_g"])
    for a, b in zip(g1.parameters(), g2.parameters()):
        assert torch.equal(a, b)
    assert t1.opt_d.record.res_count == 5 * 32
    # Sparse zero-sigma ParticlePrior triggers sparse_chart_loss cleanly.
    r_sp = get_recipe("wfr_core", total_steps=50, batch_size=16, num_particles=16, z_dim=2, prior_kind="particles")
    g_sp, d_sp = _make_mlp_pair(2, 2)
    p_sp = init.deterministic_orthogonal_(ParticlePrior(16, 2), seed=3)
    t_sp = GANTrainer(r_sp, g_sp, d_sp, prior=p_sp, seed=0)
    st_sp = t_sp.step(torch.randn(16, 2, generator=gen))
    assert torch.isfinite(st_sp["loss_g"])
    # High-D spatial image (3x32x32, d=3072 > 64) keeps reservoir empty & runs cleanly.
    r_img = get_recipe("wfr_core", total_steps=20, batch_size=8, num_particles=16, z_dim=8)
    g_img = init.deterministic_orthogonal_(
        nn.Sequential(nn.Linear(8, 3 * 32 * 32), nn.Unflatten(1, (3, 32, 32))), seed=4
    )
    d_img = init.deterministic_orthogonal_(
        nn.Sequential(nn.Conv2d(3, 8, 3, stride=2, padding=1), nn.SiLU(), nn.Flatten(), nn.Linear(8 * 16 * 16, 1)),
        seed=5,
    )
    t_img = GANTrainer(r_img, g_img, d_img, prior=init.deterministic_orthogonal_(r_img.make_prior(), seed=6), seed=0)
    s_img = t_img.step(torch.randn(8, 3, 32, 32, generator=gen))
    assert torch.isfinite(s_img["loss_d"]) and torch.isfinite(s_img["loss_g"])
    assert t_img.opt_d.record.res_count == 0


def test_wfr_core_fail_closed_checkpoint_validation_and_bf16_fp32_state():
    """Reject corrupt/incompatible schema-1 checkpoints without mutating live state & preserve FP32 under BF16."""
    w = nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    rec = WFRCoreState()
    rec.push_reservoir(torch.randn(16, 4))
    opt = WFRCoreOptimizer([w], lr=1e-3, betas=(0.0, 0.999), record=rec)
    w.grad = torch.randn(8, 8, dtype=torch.bfloat16)
    opt.step()
    sd = opt.state_dict()
    assert sd["wfr_core"]["schema"] == SCHEMA_VERSION == 2
    assert sd["state"][0]["v_unit"].dtype == torch.float32
    assert sd["state"][0]["log2_ref"].dtype == torch.float64
    assert "m_unit" not in sd["state"][0]
    # Reload into a fresh BF16 parameter preserves FP32 v_unit & FP64 log2_ref.
    w2 = nn.Parameter(w.detach().clone())
    opt2 = WFRCoreOptimizer([w2], lr=1e-3, betas=(0.0, 0.999), record=WFRCoreState())
    opt2.load_state_dict(deepcopy(sd))
    assert opt2.state[w2]["v_unit"].dtype == torch.float32
    assert isinstance(opt2.state[w2]["log2_ref"], float)
    assert opt2.state_dict()["state"][0]["log2_ref"].dtype == torch.float64
    # Reject bad schemas, missing/extra keys, NaN, and m_unit when beta1==0.
    live_snap = deepcopy(opt2.state_dict())
    bad_cases = []
    for bad_schema in (0, 1, 999):
        c = deepcopy(sd)
        c["wfr_core"]["schema"] = bad_schema
        bad_cases.append(c)
    c_extra = deepcopy(sd)
    c_extra["wfr_core"]["extra"] = 1
    bad_cases.append(c_extra)
    c_nan = deepcopy(sd)
    c_nan["state"][0]["v_unit"][0, 0] = float("nan")
    bad_cases.append(c_nan)
    c_m = deepcopy(sd)
    c_m["state"][0]["m_unit"] = torch.zeros_like(c_m["state"][0]["v_unit"])
    bad_cases.append(c_m)
    c_res_nan = deepcopy(sd)
    c_res_nan["regularizer"]["record"]["res_x"][0, 0] = float("nan")
    bad_cases.append(c_res_nan)
    for bad in bad_cases:
        with pytest.raises(ValueError):
            opt2.load_state_dict(bad)
    # Live state untouched after all rejected loads.
    assert opt2.state_dict()["wfr_core"]["schema"] == live_snap["wfr_core"]["schema"]
    assert torch.equal(opt2.state[w2]["v_unit"], live_snap["state"][0]["v_unit"])


def test_wfr_core_fresh_process_exact_continuation_across_reservoir_and_pareto(tmp_path):
    """Exact bit-for-bit fresh-process continuation across reservoir wraparound & pending Pareto boundary."""
    ckpt = tmp_path / "wfr_ckpt.pt"
    out_ref = tmp_path / "ref.pt"
    out_res = tmp_path / "res.pt"
    script = f"""
import sys, torch
from torch import nn
from particlegan import GANTrainer, get_recipe, init

mode = sys.argv[1]
recipe = get_recipe("wfr_core", total_steps=40, batch_size=64, num_particles=64, z_dim=4)
g = init.deterministic_orthogonal_(nn.Sequential(nn.Linear(4, 32), nn.LeakyReLU(0.2), nn.Linear(32, 4)), seed=0)
d = init.deterministic_orthogonal_(nn.Sequential(nn.Linear(4, 32), nn.LeakyReLU(0.2), nn.Linear(32, 1)), seed=1)
prior = init.deterministic_orthogonal_(recipe.make_prior(), seed=2)
trainer = GANTrainer(recipe, g, d, prior=prior, seed=0)
data_gen = torch.Generator().manual_seed(123)
batches = [torch.randn(64, 4, generator=data_gen) for _ in range(12)]
if mode == "full":
    for b in batches:
        trainer.step(b)
    torch.save({{"g": g.state_dict(), "d": d.state_dict(), "rec": trainer.opt_d.record.state_dict()}}, {str(out_ref)!r})
elif mode == "save":
    for b in batches[:9]:  # 9*64 = 576 > RESERVOIR_CAP=512 (wraps FIFO ring!)
        trainer.step(b)
    torch.save(trainer.state_dict(), {str(ckpt)!r})
elif mode == "resume":
    trainer.load_state_dict(torch.load({str(ckpt)!r}, weights_only=False))
    for b in batches[9:]:
        trainer.step(b)
    torch.save({{"g": g.state_dict(), "d": d.state_dict(), "rec": trainer.opt_d.record.state_dict()}}, {str(out_res)!r})
"""
    for mode in ("full", "save", "resume"):
        subprocess.run([sys.executable, "-c", script, mode], check=True, cwd=str(ROOT))
    ref = torch.load(out_ref, weights_only=False)
    res = torch.load(out_res, weights_only=False)
    assert ref["rec"]["res_count"] == RESERVOIR_CAP
    assert ref["rec"]["res_cursor"] == res["rec"]["res_cursor"]
    assert torch.equal(ref["rec"]["res_x"], res["rec"]["res_x"])
    for k in ref["g"]:
        assert torch.equal(ref["g"][k], res["g"][k]), f"G mismatch {k}"
    for k in ref["d"]:
        assert torch.equal(ref["d"][k], res["d"][k]), f"D mismatch {k}"
    # Pending Pareto checkpoint boundary continuation.
    w1, w2 = nn.Parameter(torch.tensor([1.5, -0.5, 0.8])), nn.Parameter(torch.tensor([1.5, -0.5, 0.8]))
    o1 = WFRCoreOptimizer([w1], lr=0.05, direction_blend=True)
    o2 = WFRCoreOptimizer([w2], lr=0.05, direction_blend=True)
    l1 = (w1 * torch.tensor([1.0, 0.0, 0.0])).sum()
    o1.bind_protected_losses((l1,))
    (l1 + (w1 * torch.tensor([-2.0, 1.0, 0.5])).sum()).backward()
    pending_sd = deepcopy(o1.state_dict())
    o2.load_state_dict(pending_sd)
    w2.grad = w1.grad.detach().clone()
    o1.step()
    o2.step()
    assert torch.equal(w1, w2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wfr_core_cuda_deterministic_and_grid100_speed():
    """Verify deterministic CUDA across vector/ViT/masked/BiGAN regimes and fast RTX A6000 step speed."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True, warn_only=False)
        dev = torch.device("cuda:0")
        # 1. Deterministic CUDA across vector + ViT critic.
        r = get_recipe("wfr_core", total_steps=300, batch_size=256, num_particles=256, z_dim=2)
        g, d = _make_mlp_pair(2, 2, hidden=64)
        g, d = g.to(dev), d.to(dev)
        p = init.deterministic_orthogonal_(r.make_prior(), seed=2).to(dev)
        trainer = GANTrainer(r, g, d, prior=p, seed=0)
        x_batch = torch.randn(256, 2, device=dev, generator=torch.Generator(device=dev).manual_seed(0))
        for _ in range(30):
            st = trainer.step(x_batch)
            assert torch.isfinite(st["loss_d"]) and torch.isfinite(st["loss_g"])
        # Verify deepcopy((disc, penalty)) + deepcopy(record.__dict__) compatibility with v4 cos_ror probe.
        from copy import deepcopy

        d_clone, p_clone = deepcopy((d, trainer.penalty))
        rec_snap = deepcopy(p_clone.regularizer.record.__dict__)
        assert d_clone is not d and isinstance(rec_snap, dict) and "chord_phase" in rec_snap
        torch.cuda.synchronize(dev)
        # Benchmark 100 steps on grid100-shaped MLP (256 batch, 2D, 64 hidden) under deterministic CUDA.
        t0 = time.perf_counter()
        n_bench = 100
        for _ in range(n_bench):
            trainer.step(x_batch)
        torch.cuda.synchronize(dev)
        ms_per_step_det = (time.perf_counter() - t0) * 1000.0 / n_bench
        assert ms_per_step_det < 15.0, f"grid100 deterministic step speed {ms_per_step_det:.3f} ms/step >= 15.0 ms/step"
        # Also verify non-deterministic fast-path throughput stays well under 10 ms/step.
        torch.use_deterministic_algorithms(False)
        for _ in range(10):
            trainer.step(x_batch)
        torch.cuda.synchronize(dev)
        t1 = time.perf_counter()
        for _ in range(50):
            trainer.step(x_batch)
        torch.cuda.synchronize(dev)
        ms_per_step_fast = (time.perf_counter() - t1) * 1000.0 / 50
        assert ms_per_step_fast < 10.0, f"grid100 fast step speed {ms_per_step_fast:.3f} ms/step >= 10.0 ms/step"
        torch.use_deterministic_algorithms(True)
        # 2. Deterministic CUDA on ResNetGroupNormViTCritic (SDPBackend.MATH exact RoR).
        vit = init.deterministic_orthogonal_(
            ResNetGroupNormViTCritic(in_ch=3, base_ch=16, vit_dim=32, vit_heads=4), seed=0
        ).to(dev)
        opt_v = r.make_critic_optimizer(vit)
        pen_v = r.make_critic_penalty(opt_v, collect_stats=True)
        xr_v = torch.randn(8, 3, 16, 16, device=dev, generator=torch.Generator(device=dev).manual_seed(1))
        xf_v = torch.randn(8, 3, 16, 16, device=dev, generator=torch.Generator(device=dev).manual_seed(2))
        pv = pen_v(vit, xr_v, xf_v)
        pv.backward()
        opt_v.step()
        assert torch.isfinite(pv) and pen_v.last_stats["regime"] == "ror_math"
        # 3. Deterministic CUDA on masked + BiGAN custom loop.
        loss_fn = r.make_loss()
        dm = init.deterministic_orthogonal_(nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 1)), seed=3).to(dev)
        opt_dm = r.make_critic_optimizer(dm)
        bind_formulation_records(r, opt_dm, loss_fn)
        xm_r = torch.randn(32, 4, device=dev, generator=torch.Generator(device=dev).manual_seed(4))
        mm = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 1]], device=dev, dtype=torch.float32)
        mr = mm[torch.arange(32, device=dev) % 4]
        mf = mm[(torch.arange(32, device=dev) + 1) % 4]
        xm_f = torch.randn(32, 4, device=dev, requires_grad=True)
        ld = loss_fn.d_loss(dm(torch.cat((xm_r * mr, mr), 1)), dm(torch.cat((xm_f.detach() * mf, mf), 1)))
        ld.backward()
        opt_dm.step()
        with critic_g_step_mode(dm):
            lg = loss_fn.g_loss(dm(torch.cat((xm_f * mf, mf), 1)), dm(torch.cat((xm_r * mr, mr), 1)))
        lg.backward()
        assert torch.isfinite(ld) and torch.isfinite(lg) and xm_f.grad is not None
        # 4. Deterministic CUDA on BiGAN joint_g_loss.
        db = init.deterministic_orthogonal_(nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 1)), seed=5).to(dev)
        opt_db = r.make_critic_optimizer(db)
        loss_b = r.make_loss()
        bind_formulation_records(r, opt_db, loss_b)
        xb_r = torch.randn(32, 2, device=dev, generator=torch.Generator(device=dev).manual_seed(6))
        zb_f = torch.randn(32, 2, device=dev, generator=torch.Generator(device=dev).manual_seed(7))
        xb_f = (zb_f * 0.5).detach().requires_grad_(True)
        zb_r = (xb_r * 0.5).detach().requires_grad_(True)
        with critic_g_step_mode(db):
            lj = loss_b.joint_g_loss(db(torch.cat((xb_f, zb_f), 1)), db(torch.cat((xb_r, zb_r), 1)))
        lj.backward()
        assert torch.isfinite(lj) and xb_f.grad is not None and zb_r.grad is not None
    finally:
        torch.use_deterministic_algorithms(prev_det)


def test_wfr_core_mechanism_audit_and_forge_adapter_smokes(tmp_path):
    """Verify MechanismAudit attributes on WFRCoreOptimizer + 4-step smokes on Law 5 and grid100."""
    recipe = get_recipe("wfr_core", total_steps=20, batch_size=16, num_particles=32, z_dim=2)
    g, d = _make_mlp_pair(2, 2, hidden=32)
    prior = init.deterministic_orthogonal_(recipe.make_prior(), seed=2)
    trainer = GANTrainer(recipe, g, d, prior=prior, seed=0)
    for attr in (
        "ema_critic",
        "anchor",
        "guard",
        "latent_damping",
        "latent_history",
        "direct_response",
        "direct_history",
    ):
        assert hasattr(trainer.opt_d, attr) and getattr(trainer.opt_d, attr) is None
        assert hasattr(trainer.opt_g, attr) and getattr(trainer.opt_g, attr) is None
    audit = MechanismAudit(recipe, trainer.opt_d, [trainer.opt_g])
    st = trainer.step(torch.randn(16, 2, generator=torch.Generator().manual_seed(0)), collect_stats=True)
    audit.observe_penalty(st["penalty_stats"])
    assert mechanism_blockers(audit.receipt()) == []

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    cand = json.loads((ROOT / "configs/forge/ideas/wfr-core.json").read_text())
    protocol = json.loads((ROOT / "configs/forge/protocols/screening.json").read_text())
    req = {"candidate": cand, "protocol": protocol, "request_id": "test-wfr-smoke"}

    # 4-step aligned_laws_adapter.run smoke on fl_law5_energy_action_frontier (primary + conv64 aux).
    law5_task = json.loads((ROOT / "configs/forge/tasks/fl_law5_energy_action_frontier.json").read_text())
    law5_task["id"] = "fl_law5_energy_action_frontier-software-prefix"
    law5_task["execution"]["steps"] = 4
    law5_task["execution"]["host_definition"]["steps"] = 4
    law5_task["evaluation"]["observations"] = 2
    law5_task["evaluation"]["eval_samples"] = 128
    law5_res = aligned_laws_adapter.run(req, law5_task, tmp_path / "law5", dev)
    guards = law5_res["evidence"]["guards"]
    assert guards["all_finite"] is True
    assert guards["hooks_exercised"] is True
    assert mechanism_blockers(guards["mechanism_audit"]) == []
    assert law5_res["evidence"]["live"]["conv_opt_state_bytes_per_param"] <= 8.0

    # 4-step Forge native100 adapter smoke on grid100 (proves MechanismAudit has zero AttributeError).
    grid_task = json.loads((ROOT / "configs/forge/tasks/grid100.json").read_text())
    grid_task["execution"]["steps"] = 4
    grid_task["execution"]["resources"] = {"num_particles": 512, "z_dim": 2, "batch_size": 128}
    grid_task["evaluation"]["eval_interval"] = 4
    grid_task["evaluation"]["early_eval_steps"] = [0, 4]
    grid_task["evaluation"]["eval_samples"] = 512
    grid_task["evaluation"]["holdout_samples"] = 512
    grid_res = forge_adapters._native(req, grid_task, tmp_path / "grid100", dev)
    assert grid_res["cost"]["completed_steps"] == 4
    assert grid_res["evidence"]["guards"]["all_finite"] is True
    assert mechanism_blockers(grid_res["evidence"]["guards"]["mechanism_audit"]) == []


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_wfr_core_bf16_channels_last_conv_bn_uses_fwad_without_ror_fallback():
    """Verify Conv2d+BatchNorm2d critic under bf16_channels_last runs fwAD (never poisons _fwad_unsupported)."""
    dev = torch.device("cuda:0")
    recipe = get_recipe(
        "wfr_core",
        total_steps=20,
        batch_size=8,
        num_particles=32,
        z_dim=16,
        training_precision="bf16_channels_last",
    )
    g = init.deterministic_orthogonal_(
        nn.Sequential(
            nn.Unflatten(1, (16, 1, 1)),
            nn.ConvTranspose2d(16, 64, 4, 1, 0, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False),
            nn.Tanh(),
        ),
        seed=0,
    ).to(dev)
    d = init.deterministic_orthogonal_(
        nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 1, 4, 1, 0, bias=False),
            nn.Flatten(),
        ),
        seed=1,
    ).to(dev)
    prior = init.deterministic_orthogonal_(recipe.make_prior(), seed=2).to(dev)
    trainer = GANTrainer(recipe, g, d, prior=prior, seed=0)
    assert trainer._noisy_D.bf16 is True
    x_batch = torch.randn(8, 3, 16, 16, device=dev, generator=torch.Generator(device=dev).manual_seed(0))
    for _ in range(4):
        st = trainer.step(x_batch, collect_stats=True)
        assert torch.isfinite(st["loss_d"]) and torch.isfinite(st["loss_g"])
        assert st["penalty_stats"]["regime"] == "fwad"
    assert trainer.penalty.regularizer._fwad_unsupported == set()
