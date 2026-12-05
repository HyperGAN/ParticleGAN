"""Finite-horizon impulse response and realized trust in the public narrow-G fixture."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.func import functional_call, jvp

from benchmarks.toy_audit.api_aligned_laws_45 import build_case, sample_rare_rail_target
from experiments.forge.state import state_digest

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "reports/forge/law4-observable-controls"
PROTOCOL = REPORT / "functional_trust_protocol.json"


def functional_step(realized, linearized):
    realized_norm = realized.double().norm().item()
    linearized_norm = linearized.double().norm().item()
    return {"realized": realized_norm, "linearized": linearized_norm,
            "ratio": realized_norm / max(linearized_norm, 1e-10)}


def impulse_gains(response):
    """Largest relative functional response on the two injected coordinate directions."""
    response = response.double()
    initial = response[0]
    if torch.linalg.matrix_rank(initial) != initial.shape[1]:
        raise ValueError("rank-deficient initial function response")
    lower = torch.linalg.cholesky(initial.T @ initial)
    whitened = torch.linalg.solve_triangular(lower, response.mT, upper=False).mT
    return torch.linalg.matrix_norm(whitened, ord=2).tolist()


def classify(ratios, gains, gates):
    peaks = [max(curve[1:]) for curve in gains]
    values = [*ratios, *(value for curve in gains for value in curve)]
    if not all(math.isfinite(value) for value in values):
        return "INVALID"
    relative_change = abs(peaks[0] - peaks[1]) / max(peaks[1], 1e-10)
    if relative_change > gates["max_relative_peak_gain_change_between_impulse_sizes"]:
        return "INVALID"
    if max(ratios) > gates["max_realized_to_linearized"] or max(peaks) > gates["max_impulse_gain"]:
        return "FAIL"
    return "PASS"


def controls(gates, terminal_samples):
    """Same terminal responses, different intermediate operator norms and excursions."""
    results = {}
    for label, shear in (("contraction", 0.0), ("transient", 4.0)):
        matrix = torch.tensor([[.5, shear], [0., .5]], dtype=torch.float64)
        response = torch.stack([torch.eye(2), matrix, matrix @ matrix, matrix.matrix_power(3), torch.zeros(2, 2)])
        gains = impulse_gains(response)
        results[label] = {"spectral_radius": .5, "gains": gains,
                          "terminal_sha256": state_digest(response[-1]),
                          "status": classify([1.] * 4, [gains, gains], gates)}
    for label, middle in (("unit_steps", 1.), ("excursion", 9.)):
        offsets = torch.tensor([0., middle, 2., 1., 0.], dtype=terminal_samples.dtype)
        states = terminal_samples + offsets[:, None, None]
        unit = torch.ones_like(terminal_samples)
        ratios = [functional_step(delta, unit)["ratio"] for delta in states.diff(dim=0)]
        gains = results["contraction"]["gains"]
        results[label] = {"ratios": ratios, "terminal_sha256": state_digest(states[-1]),
                          "status": classify(ratios, [gains, gains], gates)}
    return results


def joined(outputs):
    # Each player contributes half the mean-square functional displacement.
    return torch.cat([out.double().flatten() / math.sqrt(2 * out.numel()) for out in outputs])


def fixture(protocol):
    return build_case(protocol["host"], device=protocol["device"], seed=protocol["protocol_seed"],
                      recipe_name=protocol["preset"], max_steps=protocol["horizon"])


def training_streams(state):
    trainer = state["trainer"]
    return state_digest([state["batch_sequence_sha256"], state["data_rng"], trainer["streams"], trainer["cpu_rng"]])


def run(output, state_dir):
    protocol = json.loads(PROTOCOL.read_text())
    gates = protocol["gates"]
    torch.set_num_threads(protocol["threads"])
    torch.manual_seed(protocol["protocol_seed"])
    baseline = fixture(protocol)
    for _ in range(protocol["warmup_updates"]):
        baseline.step()
    checkpoint = baseline.state_dict()
    state_dir.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, state_dir / "functional_trust_warm.pt")
    z = torch.randn(32, 4, generator=torch.Generator().manual_seed(2001))
    x = sample_rare_rail_target(32, torch.Generator().manual_seed(2002))

    def observe(case):
        with torch.no_grad():
            return joined([case.trainer.G(z), case.trainer.D(x)])

    # Each checkpoint includes the cursor, prior, optimizer, and every consumed trainer RNG.
    count = protocol["observed_updates"]
    reference_streams = []
    trust = []
    draws = []
    modules = (baseline.trainer.G, baseline.trainer.D)
    current = observe(baseline)
    for index in range(count + 1):
        reference_streams.append(training_streams(baseline.state_dict()))
        draws.append(baseline.trainer.sample(512, generator=torch.Generator().manual_seed(2003)).detach())
        if index == count:
            break
        before = [{n: p.detach().clone() for n, p in module.named_parameters()} for module in modules]
        baseline.step()
        updated = observe(baseline)
        tangents = []
        for module, probes, parameters in zip(modules, (z, x), before):
            delta = {n: p.detach() - parameters[n] for n, p in module.named_parameters()}
            def evaluate(params):
                return functional_call(module, params, (probes,))
            _, tangent = jvp(evaluate, (parameters,), (delta,))
            tangents.append(tangent)
        trust.append(functional_step(updated - current, joined(tangents)))
        current = updated
        print(f"bcap step {baseline.completed_steps} realized/JVP={trust[-1]['ratio']:.5g}", flush=True)

    resolutions = []
    for epsilon in protocol["impulse_sizes"]:
        columns = []
        for player in ("G", "D"):
            endpoints = []
            for sign in (-1., 1.):
                case = fixture(protocol)
                # Reload fresh tensors for each arm. Optimizer state can be mutable after load.
                case.load_state_dict(torch.load(state_dir / "functional_trust_warm.pt", weights_only=False))
                model = getattr(case.trainer, player)
                last = [module for module in model.modules() if isinstance(module, torch.nn.Linear)][-1]
                with torch.no_grad():
                    last.bias[0] += sign * epsilon
                trajectory = []
                for step in range(count + 1):
                    if training_streams(case.state_dict()) != reference_streams[step]:
                        raise ValueError(f"batch or RNG mismatch for {player}, {sign * epsilon}, step {step}")
                    trajectory.append(observe(case))
                    if step < count:
                        case.step()
                endpoints.append(torch.stack(trajectory))
            columns.append((endpoints[1] - endpoints[0]) / (2 * epsilon))
        gains = impulse_gains(torch.stack(columns, dim=2))
        resolutions.append({"epsilon": epsilon, "gains": gains})
        print(f"finite-radius impulse {epsilon} peak gain {max(gains[1:]):.5g}", flush=True)

    result = classify([point["ratio"] for point in trust], [r["gains"] for r in resolutions], gates)
    output.mkdir(parents=True, exist_ok=True)
    semantic = controls(gates, draws[-1])
    if [row["status"] for row in semantic.values()] != ["PASS", "FAIL", "PASS", "FAIL"]:
        raise ValueError("impulse or functional-step semantic control failed")
    _render(draws, sample_rare_rail_target(512, torch.Generator().manual_seed(2004)),
            trust, resolutions, protocol, output / "functional_trust.gif")
    receipt = {
        "scope": protocol["scope"], "status": result, "source_base": protocol["source_base"],
        "protocol_sha256": digest(PROTOCOL), "runner_sha256": digest(Path(__file__)),
        "task_sha256": digest(ROOT / "configs/forge/tasks" / (protocol["host"] + ".json")),
        "gif_sha256": digest(output / "functional_trust.gif"), "torch_version": str(torch.__version__),
        "cpu_threads": torch.get_num_threads(), "resolved_recipe": checkpoint["recipe_signature"],
        "warm_checkpoint_state_sha256": state_digest(checkpoint), "steps_after_warmup": count,
        "total_updates": protocol["warmup_updates"] + count * (1 + 4 * len(resolutions)),
        "batch_and_rng_state_sha256": reference_streams, "matched_impulse_replays": 4 * len(resolutions),
        "functional_steps": trust, "impulse_responses": resolutions, "semantic_controls": semantic,
        "terminal_served_sample_sha256": state_digest(draws[-1]),
    }
    (output / "functional_trust_result.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _render(draws, target, trust, resolutions, protocol, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    frames = []
    ratios = [point["ratio"] for point in trust]
    peak = max(2., *ratios, *(max(row["gains"]) for row in resolutions))
    for t, samples in enumerate(draws):
        figure = Figure(figsize=(7.6, 3.1), dpi=90, layout="constrained")
        canvas = FigureCanvasAgg(figure)
        scatter, plot = figure.subplots(1, 2)
        scatter.scatter(*target.T, s=3, alpha=.3, label="target")
        scatter.scatter(*samples.T, s=3, alpha=.5, label="clean live")
        scatter.set(xlim=(-3.15, 3.15), ylim=(-3.15, 3.15), aspect="equal",
                    title=f"bcap at update {protocol['warmup_updates'] + t}")
        scatter.legend(fontsize=7)
        for row in resolutions:
            plot.plot(range(t + 1), row["gains"][:t + 1], ".-", label=f"gain ε={row['epsilon']}")
        plot.plot(range(1, t + 1), ratios[:t], ".-", label="realized / JVP")
        plot.axhline(2., color="gray", linestyle="--")
        plot.set(xlim=(0, len(trust)), ylim=(0, peak * 1.1), xlabel="updates after warmup",
                 ylabel="ratio", title="Functional observations")
        plot.legend(fontsize=7)
        canvas.draw()
        frames.append(Image.frombytes("RGBA", canvas.get_width_height(), canvas.buffer_rgba()).convert("RGB"))
        figure.clear()
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=480, loop=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--state-dir", type=Path, default=ROOT / "runs/functional_trust")
    arguments = parser.parse_args()
    run(arguments.output, arguments.state_dir)
