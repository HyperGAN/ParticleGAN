"""Fast deterministic 3-curve 4D spatial reproducer for finite-sample critic memorization.

Hermetic, 100% offline 32x32x3 RGB continuous manifold benchmark (`d = 3,072`,
`pooled8 med_nn/med_all = 0.591`, `spatial_contrast_confidence = 0.0 < 0.05`,
`low_contrast_spatial == True`, `grad_mode == "fwad_debiased"`, spatial Conv2d
Frobenius-MP fast path `s6_norm_idx == -1`) built on `sample_continuous_rgb32`
and executed strictly through the public `particlegan.GANTrainer` / `Recipe` API.

Isolates three matched capacity/sample-size arms under identical generator `G`,
protocol seed `0`, `particlegan.init.deterministic_orthogonal_`, and stock recipe:
- Arm A (`Large D=128`, 3.16M params, streaming `N = inf`): fast convergence on
  held-out `D_test`, `r_v ~ 0`, `nn_gen_ratio ~ 0.99`.
- Arm B (`Small D=24`, 113K params, finite `N = 256`): slower early, stays
  healthy (`gap ~ +0.10`, `r_v ~ 0.31`, `nn_gen_ratio ~ 0.98`), clean `D_test`.
- Arm C (`Large D=128`, 3.16M params, finite `N = 256`): beats Small D early,
  then abruptly breaks out (`D(train)=+1.02`, `D(test)=-1.49`, `D(fake)=-0.22`,
  `gap=+2.52`, `r_v=+2.03`, `acc(train>fake)=0.93` vs `acc(test>fake)=0.03`),
  forcing generator training-set collapse (`nn_gen_ratio` drops `0.99 -> 0.58`)
  while raw `||grad_x D||` stays modest (`~0.85-0.95`).

Usage (for fast hill-climbing on any recipe preset or override):
    CUDA_VISIBLE_DEVICES=0 python -m benchmarks.toy_audit.api_finite_sample_memorization \
        --recipe unified_v17 --arms ABC --steps 1600 --finite-n 256
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.cifar_toy.metrics import (
    compute_class_coverage,
    compute_fid,
    compute_pixel_diversity_ratio,
    feature_moments,
)
from benchmarks.toy_audit.api_bn_dcgan_rgb32 import (
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    NUM_CLASSES,
    OfflineMultiScaleImageEvaluator,
    RadfordBNGenerator,
    pooled8_med_nn_ratio,
    sample_continuous_rgb32,
)
from particlegan import GANTrainer, Recipe, get_recipe, init, unwrap_prior
from particlegan._unified_v17.loss import (
    compute_spatial_contrast_confidence,
    project_transport_features,
)

TASK_ID = "cap_finite_sample_critic_memorization"
CAPABILITY_ID = "resist_finite_sample_critic_memorization"
LAW_ID = "law2_gen"


def _seed_int(tag: str, seed: int = 0) -> int:
    digest = hashlib.sha256(f"lean_3curve:{int(seed)}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


def _group_norm(ch: int) -> nn.GroupNorm:
    groups = max(1, min(8, int(ch) // 4))
    while int(ch) % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, int(ch))


class LeanGNResBlock(nn.Module):
    """GroupNorm + SiLU residual block (zero SN, zero BN, pure Conv2d)."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.n1 = _group_norm(in_ch)
        self.c1 = nn.Conv2d(in_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.n2 = _group_norm(out_ch)
        self.c2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=True)
        self.skip = (
            nn.Conv2d(in_ch, out_ch, 1, stride=1, padding=0, bias=False)
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.silu(self.n1(x)))
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class LeanGNResCritic32(nn.Module):
    """Width-scalable GroupNorm + SiLU 32x32x3 ResNet critic (zero SN, zero BN).

    Identical architecture scaled strictly by width `base_ch`:
    - `base_ch = 24`: 113,017 trainable parameters (~441 params/sample at N=256)
    - `base_ch = 128`: 3,158,657 trainable parameters (~12,339 params/sample at N=256)
    """

    def __init__(self, base_ch: int = 128) -> None:
        super().__init__()
        c = int(base_ch)
        self.base_channels = c
        self.stem = nn.Conv2d(IMAGE_CHANNELS, c, 4, stride=2, padding=1, bias=True)
        self.b1 = LeanGNResBlock(c, c * 2)
        self.b2 = LeanGNResBlock(c * 2, c * 2)
        self.d3 = nn.Conv2d(c * 2, c * 2, 4, stride=2, padding=1, bias=True)
        self.head = nn.Linear((c * 2) * 4 * 4, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.b1(self.stem(x))
        h = F.avg_pool2d(h, 2)
        h = self.b2(h)
        h = F.silu(self.d3(h))
        return self.head(h.flatten(1)).reshape(-1, 1)


def build_reference(*, ref_samples: int = 2048, ref_seed: int = 777) -> dict[str, Any]:
    """Build cached offline multi-scale reference statistics on held-out `p_data`."""
    ev = OfflineMultiScaleImageEvaluator(seed=202611)
    gen = torch.Generator(device="cpu").manual_seed(int(ref_seed))
    imgs, lbls = sample_continuous_rgb32(ref_samples, gen, device="cpu", return_labels=True)
    ff, fs = ev.extract(imgs)
    f_mu = ff.mean(dim=0, keepdim=True)
    f_std = ff.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-3)
    fn = (ff - f_mu) / f_std
    mu_r, cov_r = feature_moments(fn)
    centroids = torch.stack([fn[lbls == c].mean(dim=0) for c in range(NUM_CLASSES)], dim=0)
    return {
        "ev": ev,
        "images": imgs,
        "f_mu": f_mu,
        "f_std": f_std,
        "mu_r": mu_r,
        "cov_r": cov_r,
        "centroids": centroids,
        "spec_mean": fs.mean(dim=0),
        "med_nn": float(pooled8_med_nn_ratio(imgs[:256], max_samples=256)),
    }


def run_arm(
    name: str,
    ref: dict[str, Any],
    x_tr_pool: torch.Tensor,
    x_te_probe: torch.Tensor,
    *,
    recipe_name: str = "unified_v17",
    recipe: Recipe | None = None,
    recipe_overrides: dict[str, Any] | None = None,
    d_base: int = 128,
    finite_n: int | None = 256,
    steps: int = 1600,
    batch_size: int = 64,
    eval_every: int = 200,
    num_particles: int = 128,
    prior_sigma: float = 0.25,
    g_base: int = 48,
    z_dim: int = 64,
    seed: int = 0,
    device: str | torch.device = "cuda:0",
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute one deterministic arm through public `GANTrainer` and return full trajectory."""
    dev = torch.device(device)
    base_recipe = get_recipe(recipe_name) if recipe is None else recipe
    updates: dict[str, Any] = {
        "num_particles": int(num_particles),
        "z_dim": int(z_dim),
        "batch_size": int(batch_size),
        "prior_kind": "mog",
        "sigma_rel": 0.0,
        "standardize": False,
        **(recipe_overrides or {}),
    }
    if base_recipe.total_steps is not None:
        updates["total_steps"] = int(steps)
    resolved = base_recipe.replace(**updates)

    g_mod = RadfordBNGenerator(z_dim=z_dim, base_channels=g_base).to(dev)
    d_mod = LeanGNResCritic32(base_ch=d_base).to(dev)
    for comp, mod in (("g", g_mod), ("d", d_mod)):
        seeds = {
            k: _seed_int(f"{comp}:{k}", seed)
            for k, p in mod.named_parameters()
            if p.requires_grad and p.numel()
        }
        init.deterministic_orthogonal_(mod, parameter_seeds=seeds)

    g_params = sum(p.numel() for p in g_mod.parameters() if p.requires_grad)
    d_params = sum(p.numel() for p in d_mod.parameters() if p.requires_grad)

    prng = torch.Generator(device=dev).manual_seed(_seed_int("prior:init", seed))
    prior = resolved.replace(prior_update="learned").make_prior(
        device=dev, dtype=torch.float32, sigma=float(prior_sigma), generator=prng, init_std=1.0
    )
    bp = unwrap_prior(prior)
    pseeds = {
        k: _seed_int(f"prior:{k}", seed)
        for k, p in bp.named_parameters()
        if p.requires_grad and p.numel()
    }
    if pseeds:
        init.deterministic_orthogonal_(bp, parameter_seeds=pseeds)
    resolved.apply_prior_policy(prior)

    trainer = GANTrainer(
        resolved,
        g_mod,
        d_mod,
        prior=prior,
        seed=seed,
        max_steps=steps,
        latent_generator=torch.Generator(device=dev).manual_seed(_seed_int("l", seed)),
        penalty_generator=torch.Generator(device=dev).manual_seed(_seed_int("p", seed)),
        noise_generator=torch.Generator(device=dev).manual_seed(_seed_int("n", seed)),
        input_noise_generator=torch.Generator(device=dev).manual_seed(_seed_int("in", seed)),
        model_generator=torch.Generator(device=dev).manual_seed(_seed_int("m", seed)),
        eval_generator=torch.Generator(device=dev).manual_seed(_seed_int("e", seed)),
        prior_noise_generator=torch.Generator(device=dev).manual_seed(_seed_int("pn", seed)),
    )

    data_rng = torch.Generator(device="cpu").manual_seed(_seed_int("stream", seed))
    idx_rng = torch.Generator(device="cpu").manual_seed(_seed_int("idx", seed))
    tr_gpu = x_tr_pool[:finite_n].to(dev) if finite_n is not None else None
    tr_probe = x_tr_pool[: min(256, finite_n or 256)]
    tr_fn = (ref["ev"].extract(tr_probe)[0] - ref["f_mu"]) / ref["f_std"]
    te_fn = (ref["ev"].extract(x_te_probe)[0] - ref["f_mu"]) / ref["f_std"]

    contrast = float(
        compute_spatial_contrast_confidence(project_transport_features(x_tr_pool[:batch_size], max_spatial=8))
    )
    low_contrast_spatial = bool(contrast < 0.05)

    if verbose:
        ratio_s = f"{d_params / finite_n:.0f}" if finite_n else "0(inf)"
        print(
            f"\n=== {name} | recipe={resolved.name} D={d_base} ({d_params:,}) G={g_base} ({g_params:,}) "
            f"N={finite_n or 'inf'} P_D/N={ratio_s} med_nn={ref['med_nn']:.3f} "
            f"contrast={contrast:.4f} low_contrast_spatial={low_contrast_spatial} ===",
            flush=True,
        )

    perm = None
    pos = 0
    t0 = time.perf_counter()
    history: list[dict[str, Any]] = []

    for step in range(1, steps + 1):
        if tr_gpu is None:
            x_real = sample_continuous_rgb32(batch_size, data_rng, device=dev)
        else:
            n_tr = int(tr_gpu.shape[0])
            if perm is None or pos + batch_size > n_tr:
                perm = torch.randperm(n_tr, generator=idx_rng)
                pos = 0
            x_real = tr_gpu[perm[pos : pos + batch_size].to(dev)]
            pos += batch_size

        collect = step == 1 or step % eval_every == 0 or step == steps
        trainer.step(x_real, collect_stats=collect)

        if collect:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            g_mod.eval()
            d_mod.eval()
            with torch.no_grad():
                eg = torch.Generator(device=dev).manual_seed(4242)
                zo = unwrap_prior(trainer.prior).sample(1024, generator=eg)
                z = zo[0] if isinstance(zo, tuple) else zo
                fks = torch.cat([g_mod(z[s : s + 256]).float() for s in range(0, 1024, 256)], dim=0)
                fcpu = fks.cpu()
                ff, fs = ref["ev"].extract(fcpu)
                ffn = (ff - ref["f_mu"]) / ref["f_std"]
                mu_f, cov_f = feature_moments(ffn)
                fid = float(compute_fid(ref["mu_r"], ref["cov_r"], mu_f, cov_f))
                pdr = float(compute_pixel_diversity_ratio(ref["images"], fcpu))
                ccov = compute_class_coverage(ffn, ref["centroids"], min_mass_threshold=0.02)
                spec_l1 = float((fs.mean(dim=0) - ref["spec_mean"]).abs().mean().item())
                d_to_tr = float(torch.cdist(ffn[:256], tr_fn).amin(dim=1).median().item())
                d_to_te = float(torch.cdist(ffn[:256], te_fn).amin(dim=1).median().item())
                nn_ratio = float(d_to_tr / max(d_to_te, 1e-6))
                te_rec = float(torch.cdist(te_fn, ffn).amin(dim=1).median().item())

                np_ = min(256, int(tr_probe.shape[0]))
                d_tr = d_mod(tr_probe[:np_].to(dev)).float().reshape(-1)
                d_te = d_mod(x_te_probe[:np_].to(dev)).float().reshape(-1)
                d_fk = d_mod(fks[:np_].to(dev)).float().reshape(-1)
                mtr, mte, mfk = float(d_tr.mean()), float(d_te.mean()), float(d_fk.mean())
                gap = mtr - mte
                marg = mtr - mfk
                rv = gap / marg if marg > 0.05 else 0.0
                acc_tr = float((d_tr > d_fk).float().mean())
                acc_te = float((d_te > d_fk).float().mean())

                pen = trainer.penalty
                reg = getattr(pen, "regularizer", None)
                pstats = getattr(pen, "last_stats", {}) or {}
                gn = float(pstats.get("mean_grad_norm", float("nan")))
                gmode = str(getattr(reg, "_last_image_grad_mode", "unknown"))
            g_mod.train()
            d_mod.train()

            ep = (step * batch_size) / float(finite_n) if finite_n else 0.0
            dt = time.perf_counter() - t0
            row = {
                "step": step,
                "epoch": ep,
                "wall_s": dt,
                "feature_fid": fid,
                "pixel_diversity_ratio": pdr,
                "class_coverage": float(ccov["class_coverage"] / NUM_CLASSES),
                "class_mass_tv": float(ccov["class_mass_tv"]),
                "spectral_l1": spec_l1,
                "nn_gen_ratio": nn_ratio,
                "test_recall_dist": te_rec,
                "D_train": mtr,
                "D_test": mte,
                "D_fake": mfk,
                "train_test_gap": gap,
                "train_fake_margin": marg,
                "r_v": rv,
                "acc_train_gt_fake": acc_tr,
                "acc_test_gt_fake": acc_te,
                "raw_grad_norm": gn,
                "grad_mode": gmode,
            }
            history.append(row)
            if verbose:
                print(
                    f"  step={step:4d} ep={ep:5.1f} t={dt:4.1f}s | "
                    f"FID={fid:6.1f} pdr={pdr:.2f} cov={row['class_coverage']:.2f} "
                    f"nn={nn_ratio:.2f} rec={te_rec:.2f} | "
                    f"D(tr/te/fk)={mtr:+5.2f}/{mte:+5.2f}/{mfk:+5.2f} gap={gap:+5.2f} r_v={rv:+5.2f} "
                    f"acc(tr/te)={acc_tr:.2f}/{acc_te:.2f} | gn={gn:.3f} mode={gmode}",
                    flush=True,
                )

    return {
        "name": name,
        "recipe": resolved.name,
        "d_base": int(d_base),
        "d_params": int(d_params),
        "g_params": int(g_params),
        "finite_n": finite_n,
        "low_contrast_spatial": low_contrast_spatial,
        "spatial_contrast_confidence": contrast,
        "grad_mode": history[-1]["grad_mode"] if history else "unknown",
        "history": history,
        "final": history[-1] if history else {},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 3-curve finite-sample critic memorization reproducer.")
    ap.add_argument("--recipe", type=str, default="unified_v17")
    ap.add_argument("--arms", type=str, default="ABC")
    ap.add_argument("--finite-n", type=int, default=256)
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--small-d", type=int, default=24)
    ap.add_argument("--large-d", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--json-out", type=str, default="")
    args = ap.parse_args()

    ref = build_reference()
    g0 = torch.Generator(device="cpu").manual_seed(_seed_int("pool", args.seed))
    g1 = torch.Generator(device="cpu").manual_seed(_seed_int("test", args.seed))
    x_tr = sample_continuous_rgb32(max(args.finite_n, 256), g0, device="cpu")
    x_te = sample_continuous_rgb32(256, g1, device="cpu")

    results: dict[str, Any] = {}
    if "A" in args.arms:
        results["arm_a"] = run_arm(
            "Arm A (Large D, N=inf)", ref, x_tr, x_te,
            recipe_name=args.recipe, d_base=args.large_d, finite_n=None,
            steps=args.steps, batch_size=args.batch_size, eval_every=args.eval_every,
            seed=args.seed, device=args.device,
        )
    if "B" in args.arms:
        results["arm_b"] = run_arm(
            "Arm B (Small D, finite N)", ref, x_tr, x_te,
            recipe_name=args.recipe, d_base=args.small_d, finite_n=args.finite_n,
            steps=args.steps, batch_size=args.batch_size, eval_every=args.eval_every,
            seed=args.seed, device=args.device,
        )
    if "C" in args.arms:
        results["arm_c"] = run_arm(
            "Arm C (Large D, finite N)", ref, x_tr, x_te,
            recipe_name=args.recipe, d_base=args.large_d, finite_n=args.finite_n,
            steps=args.steps, batch_size=args.batch_size, eval_every=args.eval_every,
            seed=args.seed, device=args.device,
        )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
