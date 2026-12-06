"""Measure a particle VAE encoder against exact two-candidate posterior odds."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch


CASE = "api-model-vae-categorical"
PAIRS = 4096
STEPS = list(range(0, 1201, 50))
ARMS = ("different_rows", "same_row")
MAX_TV = 0.10
MIN_DEPARTURE = 0.20
MIN_AMBIGUOUS = 128


def likelihood_probability(x, means, sigma):
    """P(first | x, candidates) under equal prior odds and the Gaussian likelihood."""
    residuals = (x.double()[:, None] - means.double()).square().sum(dim=-1)
    return ((residuals[:, 1] - residuals[:, 0]) / (2 * sigma ** 2)).sigmoid()


def routed_probability(log_probs, rows):
    odds = log_probs.gather(1, rows).double()
    return (odds[:, 0] - odds[:, 1]).sigmoid()


def summarize(reference, estimate):
    if not torch.isfinite(reference).all() or not torch.isfinite(estimate).all():
        raise ValueError("nonfinite branch probability")
    return {
        "mean_tv": (reference - estimate).abs().mean().item(),
        "oracle_departure": (reference - 0.5).abs().mean().item(),
        "ambiguous_count": int(((0.1 <= reference) & (reference <= 0.9)).sum()),
    }


@torch.no_grad()
def observe(fixture, *, pairs=PAIRS):
    """Use live encoder and decoder weights and local evaluation randomness only."""
    if fixture.recipe.encoder_mode != "categorical" or fixture.recipe.observation_sigma != 0.03:
        raise ValueError("expected the categorical VAE with its declared Gaussian likelihood")
    rng = torch.Generator(device=fixture.device).manual_seed(713)
    result = {}
    curves = []
    for arm in ARMS:
        first = fixture.prior.sample_indices(pairs, generator=rng)
        second = first
        if arm == "different_rows":
            # A uniform nonzero circular offset samples every distinct row pair equally.
            offset = torch.randint(1, fixture.prior.num_particles, (pairs,), generator=rng, device=first.device)
            second = (first + offset) % fixture.prior.num_particles
        rows = torch.stack((first, second), dim=1)
        codes = fixture.prior(rows.flatten(), generator=rng)
        means = fixture.G(codes).reshape(pairs, 2, 2)
        choice = torch.randint(2, (pairs,), generator=rng, device=first.device)
        noise = torch.randn((pairs, 2), generator=rng, device=first.device)
        sigma = fixture.recipe.observation_sigma
        x = means[torch.arange(pairs, device=first.device), choice] + sigma * noise
        encoding = fixture.recipe.encode(fixture.E(x), fixture.prior, draws=2, generator=rng)
        reference = likelihood_probability(x, means, sigma)
        estimate = routed_probability(encoding.log_probs, rows)
        result[arm] = summarize(reference, estimate)
        # Save only a compact calibration display; all errors use individual trials.
        curve = []
        for bucket in torch.tensor_split(torch.argsort(reference), 20):
            curve.append((reference[bucket].mean().item(), estimate[bucket].mean().item()))
        curves.append(curve)
    return result, curves


def verdict(observations):
    if [v["step"] for v in observations] != STEPS:
        return "INCOMPLETE"
    terminal = observations[-5:]
    if any(v["different_rows"]["oracle_departure"] < MIN_DEPARTURE or
           v["different_rows"]["ambiguous_count"] < MIN_AMBIGUOUS for v in terminal):
        return "INCONCLUSIVE"
    return "PASS" if all(v[arm]["mean_tv"] <= MAX_TV for v in terminal for arm in ARMS) else "FAIL"


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(curves, observations, destination):
    from PIL import Image, ImageDraw

    frames = []
    for i in range(0, len(observations), 3):
        image = Image.new("RGB", (580, 310), "white")
        draw = ImageDraw.Draw(image)
        row = observations[i]
        draw.text((12, 8), f"Live VAE posterior | update {row['step']} | mean TV target <= 0.10", fill="black")
        for j, arm in enumerate(ARMS):
            left, top, size = 40 + j * 285, 53, 194
            def xy(p, q):
                return left + p * size, top + (1 - q) * size
            draw.rectangle([left, top, left + size, top + size], outline="gray")
            draw.line([xy(0, 0), xy(1, 1)], fill="gray", width=1)
            pts = [xy(p, q) for p, q in curves[i][j]]
            draw.line(pts, fill="#165589", width=2)
            for x, y in pts:
                draw.ellipse((x-2, y-2, x+2, y+2), fill="#165589")
            draw.text((left, top-19), arm.replace("_", " "), fill="black")
            draw.text((left, top+size+6), f"Mean TV {row[arm]['mean_tv']:.3f}", fill="black")
        draw.text((12, 280), "x: decoder posterior (0-1)   y: encoder posterior (0-1)   diagonal: exact", fill="black")
        frames.append(image)
    frames[0].save(destination, save_all=True, append_images=frames[1:], duration=430, loop=0)


def source_checks(source, fixture_module):
    root = Path(fixture_module.__file__).resolve().parents[2]
    # Direct execution at the archived tree also loads the historical public
    # recipe and posterior implementation. Check every loaded indexed source.
    expected = source["files_sha256"]
    checked = {}
    for mod in tuple(sys.modules.values()):
        filename = getattr(mod, "__file__", None)
        if not filename:
            continue
        path = Path(filename).resolve()
        if not path.is_relative_to(root):
            continue
        rel = str(path.relative_to(root))
        if rel in expected:
            checked[rel] = file_hash(path)
            if checked[rel] != expected[rel]:
                raise ValueError(f"source hash differs for {rel}")
    needed = {"benchmarks/toy_audit/api_model_vae.py", "particlegan/recipes.py",
              "particlegan/particle_prior.py", "particlegan/autoencoder.py"}
    if not needed.issubset(checked):
        raise ValueError("missing verified encoder, decoder, prior or categorical recipe source")
    return checked


def replay(run_dir, out):
    from benchmarks.toy_audit import api_model_vae as vae
    from particlegan import Recipe

    adapter_file = run_dir / "adapter-receipt.json"
    adapter = json.loads(adapter_file.read_text())
    evidence = adapter["evidence"]
    api_file = run_dir / "api/receipt.json"
    if file_hash(api_file) != evidence["api_receipt_sha256"]:
        raise ValueError("original API receipt hash differs")
    original = json.loads(api_file.read_text())
    if (original["case"]["id"] != CASE or original["seed"] != 0 or original["status"] != "COMPLETE"
            or original["completed_updates"] != 1200 or not original["default_protocol_complete"]
            or original["recipe"] != adapter["recipe"] or original["source"] != evidence["source"]
            or original["protocol"]["metric_evaluation_steps"] != STEPS):
        raise ValueError("incompatible training, recipe, source or measurement schedule")
    snapshots = evidence["observation_checkpoints"]
    if [s["step"] for s in snapshots] != STEPS:
        raise ValueError("incomplete observation checkpoints")
    recipe = Recipe.from_dict(original["recipe"])
    fixture = vae.build_case(CASE, recipe=recipe, seed=0, device="cpu")
    rows, curves, checkpoints = [], [], []
    for snapshot in snapshots:
        step = snapshot["step"]
        path = run_dir / "observation-checkpoints" / f"step-{step:06d}.pt"
        if file_hash(path) != snapshot["sha256"]:
            raise ValueError(f"checkpoint digest differs at {step}")
        state = torch.load(path, map_location="cpu", weights_only=False)
        policy = state["policy"]
        if (state["case_id"] != CASE or state["limit"] != 1200 or policy["completed_steps"] != step
                or json.loads(json.dumps(policy["recipe"])) != original["recipe"]):
            raise ValueError(f"checkpoint binding differs at {step}")
        for role, module in (("generator", fixture.G), ("encoder", fixture.E), ("prior", fixture.prior)):
            module.load_state_dict(policy["models"][role], strict=True)
            module.eval()
        if float(fixture.prior.sigma) != float(torch.tensor(0.025)) or fixture.prior.num_particles != 16:
            raise ValueError("incompatible posterior prior law")
        metrics, curve = observe(fixture)
        rows.append({"step": step, **metrics})
        curves.append(curve)
        checkpoints.append(snapshot["sha256"])
        print(f"update={step} between_TV={metrics['different_rows']['mean_tv']:.4f} "
              f"within_TV={metrics['same_row']['mean_tv']:.4f}", flush=True)

    checked = source_checks(original["source"], vae)
    # Deliberate post-training encoder damage. The same seed regenerates the
    # same latent candidates, decoder outputs, likelihood noise and coin.
    for parameter in fixture.E.parameters():
        parameter.detach().zero_()
    damaged, _ = observe(fixture)
    out.mkdir(parents=True, exist_ok=True)
    render(curves, rows, out / "goal.gif")
    gen_bounds = [(key, op, bound) for key, op, bound in original["case"]["thresholds"]
                  if key.startswith(("decoder_mean_", "likelihood_"))]
    if len(gen_bounds) != 6:
        raise ValueError("unexpected original generation gates")
    def passes(m):
        return all(m[k] <= b if op == "<=" else m[k] >= b for k, op, b in gen_bounds)
    receipt = dict(schema_version=1, source_commit=original["source"]["commit"],
                   adapter_sha256=file_hash(adapter_file), api_sha256=file_hash(api_file),
                   checkpoint_hashes=checkpoints, recipe_preset=adapter["recipe_preset"],
                   training_batch_sha256=evidence["batch_sequence_sha256"],
                   recipe_sha256=hashlib.sha256(json.dumps(original["recipe"], sort_keys=True).encode()).hexdigest(),
                   evaluated_source_hashes_sha256=hashlib.sha256(json.dumps(checked, sort_keys=True).encode()).hexdigest(),
                   evaluated_source_count=len(checked), scorer_sha256=file_hash(Path(__file__)),
                   training_case_sampling_law=evidence["sampling_law"],
                   sampling_law="paired_latent_candidates_with_decoder_likelihood_and_encoder_routing",
                   pairs_per_arm=PAIRS, eval_device="cpu",
                   archived_training_device=original["runtime"].get("cuda_device_model", original["runtime"]["device"]), new_training_updates=0,
                   original_api_verdict=original["verdict"], original_generation_suffix_pass=all(
                       passes(r["metrics"]) for r in original["observations"][-5:]),
                   diagnostic_verdict=verdict(rows), final_encoder_damage=damaged,
                   terminal_observations=rows[-5:], gif_sha256=file_hash(out / "goal.gif"))
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return rows, receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    replay(args.run_dir, args.output)
