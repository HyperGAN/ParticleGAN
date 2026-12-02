"""Unassisted continuous 2D multimodal joint BiGAN (G(z), E(x), D(x, z)) benchmark.

Scientific question:
Can an unassisted joint BiGAN (G(z), E(x), D(x, z)) with a continuous
MoGParticlePrior(num_particles=256, z_dim=2, sigma=0.10, standardize=False)
simultaneously learn all 16 Gaussian modes on a radius-3 ring (sigma=0.10) and
achieve faithful paired continuous round-trip reconstruction x -> G(E(x))
(recon_rmse <= 0.12, mode_consistency >= 0.98) purely through the resolved
public Recipe objective (with zero host-added ALICE cycle-loss hacks or oracle
shortcuts)?
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from typing import Any

import torch

from particlegan import (
    InputNoise,
    MoGParticlePrior,
    Recipe,
    UpdatePolicy,
    bind_formulation_records,
    critic_g_step_mode,
    get_recipe,
    init,
    unwrap_prior,
)
from particlegan.optim.constraint_geometry import constraint_geometry_backward

from .api_ring16 import BiGANEncoder, BiGANGenerator, BiGANJointCritic, score_bigan
from .reproducibility import DEFAULT_SEED, construction_rng

VERSION = "bigan-continuous-ring16-v1"
CASE_ID = "api-ring16-bigan-continuous-v2"
KIND = "ring16_bigan_continuous"
NUM_MODES = 16
RING_RADIUS = 3.0
TARGET_SIGMA = 0.10
PRIOR_SIGMA = 0.10

_NO_EMA_FORMULATIONS = frozenset({
    "bispf",
    "empf",
    "rhbi",
    "t1_coupling",
    "t2_secant",
    "rgdt",
    "t4_nash",
    "t4_nash_v3",
    "unified",
    "unified_v4",
    "unified_v11",
    "unified_v15",
    "r4_autograd_critic",
    "cond_fiber",
    "axiom",
    "minimal",
})

HOST_DEFINITION = {
    "case_id": CASE_ID,
    "target": "16-Gaussian ring",
    "radius": RING_RADIUS,
    "sigma": TARGET_SIGMA,
    "modes": NUM_MODES,
    "batch": 128,
    "z_dim": 2,
    "particles": 256,
    "resources": {
        "num_particles": 256,
        "z_dim": 2,
        "batch_size": 128,
    },
    "model": {
        "family": "continuous_joint_bigan",
        "generator": "mlp_2_128_128_128_2",
        "encoder": "fourier3_mlp_14_128_128_128_2",
        "discriminator": "fourier3_joint_mlp_16_128_128_128_1",
        "fourier": 3,
        "hidden": 128,
        "layers": 3,
    },
    "steps": 4000,
    "eval_samples": 4096,
}

THRESHOLDS = [
    ["modes", ">=", 16],
    ["hq", ">=", 0.85],
    ["mass_tv", "<=", 0.15],
    ["recon_rmse", "<=", 0.12],
    ["mode_consistency", ">=", 0.98],
]


def _seed_int(label: str, seed: int) -> int:
    digest = hashlib.sha256(f"{label}:{int(seed)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


def _join_pair(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    return torch.cat([x, z], dim=1)


def ring16_centers(
    *,
    radius: float = RING_RADIUS,
    modes: int = NUM_MODES,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    angles = torch.linspace(0.0, 2.0 * math.pi, modes + 1, device=device, dtype=dtype)[:modes]
    return torch.stack([float(radius) * torch.cos(angles), float(radius) * torch.sin(angles)], dim=1)


def sample_ring16(
    n: int,
    generator: torch.Generator,
    *,
    centers: torch.Tensor | None = None,
    sigma: float = TARGET_SIGMA,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    gen_dev = generator.device
    if centers is None:
        c = ring16_centers(device=gen_dev, dtype=torch.float32)
    else:
        c = centers.to(device=gen_dev, dtype=torch.float32)
    idx = torch.randint(0, len(c), (int(n),), generator=generator, device=gen_dev)
    noise = torch.randn(int(n), 2, generator=generator, device=gen_dev, dtype=torch.float32)
    pts = c[idx] + float(sigma) * noise
    return pts.to(device=device)


def build_models_for_spec(
    spec: dict | None = None,
) -> tuple[BiGANGenerator, BiGANEncoder, BiGANJointCritic]:
    spec = HOST_DEFINITION if spec is None else spec
    res = spec["resources"]
    model = spec["model"]
    z_dim = int(res["z_dim"])
    hidden = int(model["hidden"])
    layers = int(model["layers"])
    fourier = int(model["fourier"])
    g = BiGANGenerator(z_dim=z_dim, out_dim=2, hidden=hidden, layers=layers)
    e = BiGANEncoder(in_dim=2, z_dim=z_dim, hidden=hidden, layers=layers, fourier=fourier)
    d = BiGANJointCritic(in_dim=2, z_dim=z_dim, hidden=hidden, layers=layers, fourier=fourier)
    return g, e, d


@torch.no_grad()
def score_ring16_bigan(
    samples: torch.Tensor,
    target: torch.Tensor,
    reconstructed: torch.Tensor,
    *,
    centers: torch.Tensor | None = None,
    sigma: float = TARGET_SIGMA,
) -> dict:
    return score_bigan(samples, target, reconstructed, centers=centers, sigma=sigma)


@torch.no_grad()
def bigan_continuous_oracle_controls() -> dict[str, dict]:
    """Deterministic Level-1 oracle and Level-3 destructive controls for ring16_bigan_continuous."""
    centers = ring16_centers(device="cpu", dtype=torch.float32)
    rng = torch.Generator(device="cpu").manual_seed(20261128)
    n = 4096
    samples = sample_ring16(n, rng, centers=centers, sigma=TARGET_SIGMA, device="cpu")
    target = sample_ring16(n, rng, centers=centers, sigma=TARGET_SIGMA, device="cpu")
    recon = target + 0.02 * torch.randn(n, 2, generator=rng)

    controls = {}

    def _rec(name: str, gen: torch.Tensor, tgt: torch.Tensor, rec: torch.Tensor, expected_pass: bool) -> None:
        obs = score_ring16_bigan(gen, tgt, rec, centers=centers, sigma=TARGET_SIGMA)
        controls[name] = {
            "expected_pass": expected_pass,
            "passed": obs["passed"],
            "failed_bounds": obs["failed_bounds"],
            "metrics": obs["metrics"],
        }

    _rec("oracle_clean", samples, target, recon, True)

    # Missing mode 15
    nearest = torch.cdist(samples, centers).argmin(dim=1)
    missing = samples.clone()
    missing[nearest == 15] = centers[0]
    _rec("missing_mode", missing, target, recon, False)

    # Low HQ (diffuse)
    low_hq = samples + 0.50 * torch.randn(n, 2, generator=rng)
    _rec("low_hq", low_hq, target, recon, False)

    # Skewed mode mass (50% on mode 0)
    skewed = samples.clone()
    skewed[: n // 2] = centers[0] + TARGET_SIGMA * torch.randn(n // 2, 2, generator=rng)
    _rec("skewed_mass", skewed, target, recon, False)

    # Poor continuous reconstruction RMSE
    _rec("bad_recon_rmse", samples, target, target + 0.25, False)

    # Discrete center collapse: reconstructing each point to its nearest mode center
    # yields RMSE ~ sqrt(2) * 0.10 = 0.1414 > 0.12, proving continuous intra-mode encoding is tested.
    nearest_tgt = torch.cdist(target, centers).argmin(dim=1)
    _rec("discrete_center_recon", samples, target, centers[nearest_tgt], False)

    # Scrambled mode consistency (shifted to adjacent mode)
    scrambled = centers[(nearest_tgt + 1) % NUM_MODES] + (target - centers[nearest_tgt])
    _rec("scrambled_mode_consistency", samples, target, scrambled, False)

    # Nonfinite fail-closed
    bad = samples.clone()
    bad[0, 0] = float("nan")
    _rec("nonfinite", bad, target, recon, False)

    return controls


def list_cases() -> list[dict]:
    return [
        {
            "id": CASE_ID,
            "legacy_ids": ["develop-ring16-bigan-continuous"],
            "title": "Sixteen Gaussian clusters: unassisted continuous multimodal joint BiGAN",
            "goal": (
                "Train an unassisted continuous joint BiGAN (G(z), E(x), D(x, z)) with "
                "MoGParticlePrior(sigma=0.10) on the 16-Gaussian ring (R=3.0, sigma=0.10) "
                "using only the resolved public Recipe objective."
            ),
            "kind": KIND,
            "scope": (
                "Clean public_components Tier-4 joint BiGAN benchmark without host-added ALICE "
                "cycle-loss hacks or oracle shortcuts."
            ),
            "default_steps": int(HOST_DEFINITION["steps"]),
            "batch_size": int(HOST_DEFINITION["resources"]["batch_size"]),
            "eval_samples": int(HOST_DEFINITION["eval_samples"]),
            "default_recipe": "axiom",
            "protocol_seed": DEFAULT_SEED,
            "terminal_observations": 5,
            "evaluation_observations": 24,
            "sampling": (
                "Clean live MoGParticlePrior(256, z_dim=2, sigma=0.10, standardize=False) "
                "forward samples G(z) and paired round-trip reconstructions G(E(x)) without output noise."
            ),
            "thresholds": deepcopy(THRESHOLDS),
            "host_definition": deepcopy(HOST_DEFINITION),
        }
    ]


class ContinuousBiGANFixture:
    """Unassisted public-components joint BiGAN (G(z), E(x), D(x, z)) on the 16-Gaussian ring.

    Executes only the resolved public Recipe objective:
    - Critic step: ``loss.d_loss(D(x_real, E(x_real)), D(G(z), z)) + penalty(D, real_pair, fake_pair)``
    - Generator/Encoder/Prior step: ``loss.joint_g_loss(D(G(z), z), D(x_real, E(x_real)))``
      plus ``recipe.prior_regularization(...)`` and, strictly when declared by the recipe,
      ``recipe.joint_reconstruction_loss(...)`` or ``OutputMarginalTransport``.
    Zero host-side ALICE cycle losses or post-optimizer repairs exist here.
    """

    api_components = (
        "particlegan.Recipe",
        "particlegan.Recipe.make_prior",
        "particlegan.Recipe.make_optimizers",
        "particlegan.Recipe.make_loss",
        "particlegan.Recipe.make_prior_regularizer",
        "particlegan.Recipe.make_critic_penalty",
        "particlegan.GANLoss.joint_g_loss",
        "particlegan.bind_formulation_records",
        "particlegan.UpdatePolicy",
        "particlegan.InputNoise",
        "particlegan.init.deterministic_orthogonal_",
        "particlegan.optim.constraint_geometry.constraint_geometry_backward",
    )

    def __init__(
        self,
        case: dict | None = None,
        *,
        recipe_name: str | None = "axiom",
        recipe: Recipe | None = None,
        recipe_overrides: dict | None = None,
        device: str | torch.device = "cpu",
        seed: int = DEFAULT_SEED,
        max_steps: int | None = None,
        components: Any = None,
    ) -> None:
        self.case = deepcopy(list_cases()[0] if case is None else case)
        self.case_id = self.case["id"]
        self.kind = KIND
        self.spec = deepcopy(HOST_DEFINITION)
        self.device = torch.device(device)
        self.seed = int(seed)
        self.max_steps = int(self.spec["steps"] if max_steps is None else max_steps)
        if type(self.max_steps) is not int or self.max_steps < 1 or self.seed < 0:
            raise ValueError("ring16_bigan_continuous max_steps/seed must be positive/nonnegative integers")

        res = self.spec["resources"]
        if components is not None:
            self.recipe = components.recipe
        else:
            base_recipe = get_recipe(recipe_name or "axiom") if recipe is None else recipe
            updates = {
                "num_particles": int(res["num_particles"]),
                "z_dim": int(res["z_dim"]),
                "batch_size": int(res["batch_size"]),
                "prior_kind": "mog",
                "sigma_rel": 0.0,
                "standardize": False,
                **(recipe_overrides or {}),
            }
            if base_recipe.total_steps is not None:
                updates["total_steps"] = self.max_steps
            self.recipe = base_recipe.replace(**updates)

        if (
            self.recipe.model != "gan"
            or self.recipe.conditioning != "scalar"
            or self.recipe.encoder_mode != "none"
            or self.recipe.row_policy != "independent"
        ):
            raise ValueError(
                "ring16_bigan_continuous requires model='gan', conditioning='scalar', "
                "encoder_mode='none', row_policy='independent'"
            )
        if self.recipe.prior_code_law != "table":
            raise ValueError("ring16_bigan_continuous requires Recipe.prior_code_law == 'table'")
        if (self.recipe.num_particles, self.recipe.z_dim, self.recipe.batch_size) != (
            int(res["num_particles"]),
            int(res["z_dim"]),
            int(res["batch_size"]),
        ):
            raise ValueError("ring16_bigan_continuous resources contradict the frozen host specification")

        self.transport = None
        if self.recipe.kinetic_transport_weight or self.recipe.kinetic_transport_local_weight:
            if components is not None and components.component_transport != "output_marginal_v1":
                raise ValueError("ring16_bigan_continuous transport requires an explicit output_marginal_v1 consumer")
            from particlegan.conditional_transport import OutputMarginalTransport
            self.transport = OutputMarginalTransport(self.recipe)

        devices = (
            [self.device.index if self.device.index is not None else torch.cuda.current_device()]
            if self.device.type == "cuda"
            else []
        )
        with torch.random.fork_rng(devices=devices):
            if components is None:
                with construction_rng(self.seed, self.device):
                    g_mod, e_mod, d_mod = build_models_for_spec(self.spec)
                self.G = g_mod.to(self.device)
                self.E = e_mod.to(self.device)
                self.D = d_mod.to(self.device)
                for comp, mod in (("generator", self.G), ("discriminator", self.D), ("encoder", self.E)):
                    seeds = {
                        name: _seed_int(f"bigan_cont:init:{comp}:{name}", self.seed)
                        for name, p in mod.named_parameters()
                        if p.requires_grad and p.numel()
                    }
                    init.deterministic_orthogonal_(mod, parameter_seeds=seeds)
                prior_rng = torch.Generator(device=self.device).manual_seed(
                    _seed_int("bigan_cont:init:prior:locations", self.seed)
                )
                self.prior = self.recipe.replace(prior_update="learned").make_prior(
                    sigma=PRIOR_SIGMA,
                    device=self.device,
                    dtype=torch.float32,
                    generator=prior_rng,
                    init_std=1.0,
                )
                init.deterministic_orthogonal_(
                    unwrap_prior(self.prior),
                    parameter_seeds={"z": _seed_int("bigan_cont:init:prior:z", self.seed)},
                )
                self.recipe.apply_prior_policy(self.prior)
            else:
                self.G = components.construct(
                    lambda: build_models_for_spec(self.spec)[0], component="generator"
                ).to(self.device)
                self.E = components.construct(
                    lambda: build_models_for_spec(self.spec)[1], component="encoder"
                ).to(self.device)
                self.D = components.construct(
                    lambda: build_models_for_spec(self.spec)[2], component="discriminator"
                ).to(self.device)
                for mod, role in ((self.G, "generator"), (self.D, "discriminator"), (self.E, "encoder")):
                    components.initialize(mod, component=role)
                self.prior = components.build_prior()

            if type(unwrap_prior(self.prior)) is not MoGParticlePrior:
                raise ValueError("ring16_bigan_continuous requires a continuous MoGParticlePrior")

            ema_critic = (
                None
                if self.recipe.effective_critic_formulation in _NO_EMA_FORMULATIONS
                else deepcopy(self.D)
            )
            self.opt_g, self.opt_d = self.recipe.make_optimizers(
                self.G,
                self.D,
                self.prior,
                encoder=self.E,
                ema_critic=ema_critic,
                separate_encoder_groups=True,
            )
            self.loss = self.recipe.make_loss()
            self.spread = self.recipe.make_prior_regularizer(prior=self.prior, reference=self.prior)
            self.penalty = self.recipe.make_critic_penalty(self.opt_d, collect_stats=components is not None)
            bind_formulation_records(self.recipe, self.opt_d, self.loss, self.spread, generator=self.G)

            policy_streams = (
                {
                    "latent_generator": torch.Generator(device=self.device).manual_seed(
                        _seed_int("bigan_cont:prior:latent", self.seed)
                    ),
                    "penalty_generator": torch.Generator(device=self.device).manual_seed(
                        _seed_int("bigan_cont:noise:penalty", self.seed)
                    ),
                    "eval_generator": torch.Generator(device=self.device).manual_seed(
                        _seed_int("bigan_cont:eval:sampler", self.seed)
                    ),
                    "noise_generator": torch.Generator(device=self.device).manual_seed(
                        _seed_int("bigan_cont:noise:output", self.seed)
                    ),
                }
                if components is None
                else {
                    "latent_generator": components.streams.generator("prior", component="latent", purpose="indices"),
                    "penalty_generator": components.streams.generator("noise", component="penalty", purpose="training"),
                    "eval_generator": components.streams.generator("eval", component="sampler", purpose="samples"),
                    "noise_generator": components.streams.generator("noise", component="generator", purpose="output"),
                }
            )
            self.policy = UpdatePolicy(
                self.recipe,
                self.G,
                self.D,
                prior=self.prior,
                encoder=self.E,
                generator_optimizer=self.opt_g,
                critic_optimizer=self.opt_d,
                row_semantics="conditional",
                seed=self.seed,
                penalty=self.penalty,
                streams=policy_streams,
            )
            self.prior_noise_rng = (
                torch.Generator(device=self.device).manual_seed(_seed_int("bigan_cont:noise:prior", self.seed))
                if components is None
                else components.streams.generator("noise", component="prior", purpose="gaussian")
            )
            self.input_noise_generator = (
                torch.Generator(device=self.device).manual_seed(_seed_int("bigan_cont:noise:input", self.seed))
                if components is None
                else components.streams.generator("noise", component="critic", purpose="input")
            )
            self.noisy_critic = InputNoise(self.D, generator=self.input_noise_generator)

        self.centers_cpu = ring16_centers(radius=RING_RADIUS, modes=NUM_MODES, device="cpu", dtype=torch.float32)
        self.centers = self.centers_cpu.to(self.device)
        self.data_rng = (
            torch.Generator(device="cpu").manual_seed(_seed_int("bigan_cont:data:target:training", self.seed))
            if components is None
            else components.streams.generator("data", component="target", purpose="training", device="cpu")
        )
        self.eval_rng = (
            torch.Generator(device=self.device).manual_seed(_seed_int("bigan_cont:eval:live", self.seed))
            if components is None
            else components.streams.generator("eval", component="live", purpose="samples")
        )
        self.eval_noise_rng = (
            torch.Generator(device=self.device).manual_seed(_seed_int("bigan_cont:eval:prior_noise", self.seed))
            if components is None
            else components.streams.generator("eval", component="live", purpose="prior_noise")
        )
        self.eval_target_rng = (
            torch.Generator(device="cpu").manual_seed(_seed_int("bigan_cont:eval:target", self.seed))
            if components is None
            else components.streams.generator("eval", component="live", purpose="target_reference", device="cpu")
        )
        self._batch_sequence_sha256 = hashlib.sha256(b"ring16-bigan-continuous-batches-v1").hexdigest()
        self.metadata = {
            "checkpoint_capabilities": {
                "round_trip": True,
                "preserves_rng": True,
                "owner": "UpdatePolicy.state_dict + prior_regularizer + transport + caller RNGs",
            }
        }

    @property
    def completed_steps(self) -> int:
        return self.policy.completed_steps

    @property
    def batch_sequence_sha256(self) -> str:
        return self._batch_sequence_sha256

    def _draw_prior(
        self,
        batch_size: int,
        *,
        generator: torch.Generator | None = None,
        noise_generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.LongTensor]:
        gen = self.policy.latent_generator if generator is None else generator
        ngen = self.prior_noise_rng if noise_generator is None else noise_generator
        return self.prior.sample(batch_size, generator=gen, noise_generator=ngen)

    def step(self) -> dict:
        if self.completed_steps >= self.max_steps:
            raise RuntimeError("ring16_bigan_continuous execution budget exhausted")
        real_cpu = sample_ring16(
            self.recipe.batch_size,
            self.data_rng,
            centers=self.centers_cpu,
            sigma=TARGET_SIGMA,
            device="cpu",
        )
        step_hash = hashlib.sha256(real_cpu.numpy().tobytes()).digest()
        self._batch_sequence_sha256 = hashlib.sha256(
            bytes.fromhex(self._batch_sequence_sha256) + step_hash
        ).hexdigest()
        real_x = real_cpu.to(self.device)

        modes = [(m, m.training) for root in (self.G, self.E, self.D) for m in root.modules()]
        base_prior = unwrap_prior(self.prior)
        postproc = bool(getattr(self.prior, "postprocesses_generated", False))
        try:
            with torch.autograd.set_multithreading_enabled(False):
                self.D.train()
                self.G.eval()
                self.E.eval()
                with torch.no_grad():
                    encoded_d = self.E(real_x)
                joint_real = _join_pair(real_x, encoded_d)
                noise = self.policy.begin_step(joint_real, execution_limit=self.max_steps)
                self.noisy_critic.std = noise.input_sigma
                with torch.no_grad():
                    latent_d, rows_d = self._draw_prior(len(real_x))
                    fake_x_d = self.policy.generate(latent_d, sigma=noise.output_sigma, rows=rows_d)
                    if postproc:
                        fake_x_d = self.prior.postprocess_generated(fake_x_d)
                self.policy.observe_support(latent_d)
                joint_fake = _join_pair(fake_x_d, latent_d)
                self.policy.observe_critic_pair(joint_real, joint_fake)

                adversarial_d = self.loss.d_loss(self.noisy_critic(joint_real), self.noisy_critic(joint_fake))
                penalty = self.penalty(self.noisy_critic, joint_real, joint_fake)
                loss_d = adversarial_d + penalty
                self.opt_d.zero_grad(set_to_none=True)
                self.policy.before_critic_backward()
                loss_d.backward()
                self.opt_d.step()
                self.policy.after_critic_step()

                with critic_g_step_mode(self.D):
                    self.G.train()
                    self.E.train()
                    encoded = self.E(real_x)
                    latent, rows = self._draw_prior(len(real_x))
                    fake_x = self.policy.generate(latent, sigma=noise.output_sigma, rows=rows)
                    if postproc:
                        fake_x = self.prior.postprocess_generated(fake_x)
                    if hasattr(self.opt_g, "bind_origin_sample"):
                        self.opt_g.bind_origin_sample(fake_x)
                    loss_gan = self.loss.joint_g_loss(
                        self.noisy_critic(_join_pair(fake_x, latent)),
                        self.noisy_critic(_join_pair(real_x, encoded)),
                    )
                    prior_reg = self.recipe.prior_regularization(
                        base_prior.z, regularizer=self.spread, prior=self.prior
                    )
                    loss_g = loss_gan + prior_reg
                    reconstruction = None
                    if self.recipe.joint_reconstruction_weight:
                        reconstruction = self.recipe.joint_reconstruction_loss(
                            self.G(encoded), real_x, categorical_dim=None
                        )
                        loss_g = loss_g + reconstruction
                    if self.transport is not None:
                        loss_g = self.transport.add(loss_g, fake_x, real_x)

                    self.opt_g.zero_grad(set_to_none=True)
                    self.policy.before_generator_backward()
                    protected_evaluator = None
                    if self.recipe.constraint_geometry_mode == "strict_progress":
                        width_noise = (latent - base_prior.z[rows]).detach()

                        def protected_evaluator():
                            current_latent = base_prior.z[rows] + width_noise
                            gen_cur = self.G(current_latent)
                            if postproc:
                                gen_cur = self.prior.postprocess_generated(gen_cur)
                            return (
                                self.loss.joint_g_loss(
                                    self.noisy_critic(_join_pair(gen_cur, current_latent)),
                                    self.noisy_critic(_join_pair(real_x, self.E(real_x))),
                                ),
                            )

                    if self.recipe.constraint_geometry_mode != "none":
                        constraint_geometry_backward(
                            loss_g,
                            self.opt_g,
                            (loss_gan,),
                            protected_evaluator=protected_evaluator,
                        )
                    else:
                        loss_g.backward()
                    self.policy.after_generator_backward(
                        loss_gan=loss_gan.detach(),
                        loss_critic=adversarial_d.detach(),
                    )
                    self.opt_g.step()
                    self.policy.after_generator_step()
                self.policy.finish_step()
                result = {
                    "step": self.completed_steps,
                    "loss_d": loss_d.detach(),
                    "loss_g": loss_g.detach(),
                    "penalty": penalty.detach(),
                }
                if reconstruction is not None:
                    result["joint_reconstruction"] = reconstruction.detach()
                return result
        except Exception:
            self.policy.abort_step()
            raise
        finally:
            for m, flag in modes:
                m.training = flag

    @torch.no_grad()
    def observe(self, n: int = 4096, seed: int | None = None) -> dict:
        modes = [(m, m.training) for root in (self.G, self.E, self.D) for m in root.modules()]
        postproc = bool(getattr(self.prior, "postprocesses_generated", False))
        try:
            self.G.eval()
            self.E.eval()
            self.D.eval()
            if seed is None:
                eval_gen = self.eval_rng
                eval_noise_gen = self.eval_noise_rng
                target_gen = self.eval_target_rng
            else:
                eval_gen = torch.Generator(device=self.device).manual_seed(int(seed))
                eval_noise_gen = torch.Generator(device=self.device).manual_seed(int(seed) + 1)
                target_gen = torch.Generator(device="cpu").manual_seed(int(seed) + 2)

            z, _ = self._draw_prior(int(n), generator=eval_gen, noise_generator=eval_noise_gen)
            samples = self.G(z)
            if postproc:
                samples = self.prior.postprocess_generated(samples)

            target = sample_ring16(
                int(n),
                target_gen,
                centers=self.centers_cpu,
                sigma=TARGET_SIGMA,
                device=self.device,
            )
            encoded = self.E(target)
            reconstructed = self.G(encoded)
            if postproc:
                reconstructed = self.prior.postprocess_generated(reconstructed)

            return score_ring16_bigan(
                samples,
                target,
                reconstructed,
                centers=self.centers,
                sigma=TARGET_SIGMA,
            )
        finally:
            for m, flag in modes:
                m.training = flag

    def state_dict(self) -> dict:
        state = {
            "version": VERSION,
            "case_id": self.case_id,
            "seed": self.seed,
            "max_steps": self.max_steps,
            "recipe": self.recipe.to_dict(),
            "batch_sequence_sha256": self._batch_sequence_sha256,
            "data_rng": self.data_rng.get_state().clone(),
            "prior_noise_rng": self.prior_noise_rng.get_state().clone(),
            "input_noise_rng": self.input_noise_generator.get_state().clone(),
            "api_components": self.api_components,
            "api_state": self.policy.state_dict(),
            **self.recipe.prior_regularizer_checkpoint(self.spread),
        }
        if self.transport is not None:
            state["component_transport"] = self.transport.state_dict()
        return state

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict) or state.get("version") != VERSION:
            raise ValueError("incompatible ring16_bigan_continuous checkpoint version")
        if state.get("case_id") != self.case_id:
            raise ValueError("checkpoint case_id mismatch")
        if state.get("recipe") != self.recipe.to_dict():
            raise ValueError("checkpoint recipe mismatch")
        if "batch_sequence_sha256" not in state or "api_state" not in state:
            raise ValueError("checkpoint missing required fields")
        self.recipe.restore_prior_regularizer(self.spread, state.get("prior_regularizer"), validate_only=True)
        if self.transport is None:
            if state.get("component_transport") is not None:
                raise ValueError("inactive ring16_bigan_continuous fixture cannot restore active transport")
        else:
            if state.get("component_transport") is None:
                raise ValueError("active ring16_bigan_continuous fixture is missing transport checkpoint")
            self.transport.load_state_dict(state["component_transport"])
        self.policy.load_state_dict(state["api_state"])
        self.recipe.restore_prior_regularizer(self.spread, state.get("prior_regularizer"))
        self._batch_sequence_sha256 = str(state["batch_sequence_sha256"])
        self.data_rng.set_state(state["data_rng"].detach().to(device="cpu", dtype=torch.uint8).clone())
        self.prior_noise_rng.set_state(
            state["prior_noise_rng"].detach().to(device="cpu", dtype=torch.uint8).clone()
        )
        self.input_noise_generator.set_state(
            state["input_noise_rng"].detach().to(device="cpu", dtype=torch.uint8).clone()
        )


def build_case(
    case_id: str = CASE_ID,
    *,
    device: str | torch.device = "cpu",
    seed: int = DEFAULT_SEED,
    recipe_name: str | None = None,
    max_steps: int | None = None,
    recipe: Recipe | None = None,
    recipe_overrides: dict | None = None,
    components: Any = None,
) -> ContinuousBiGANFixture:
    if case_id != CASE_ID:
        raise ValueError(f"unknown continuous BiGAN case: {case_id!r}")
    return ContinuousBiGANFixture(
        list_cases()[0],
        recipe_name=recipe_name or "axiom",
        recipe=recipe,
        recipe_overrides=recipe_overrides,
        device=device,
        seed=seed,
        max_steps=max_steps,
        components=components,
    )
