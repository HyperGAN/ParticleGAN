"""Compare the first coupled public update with a matched per-player functional reference."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw
import torch

from benchmarks.toy_audit import api_imbalance_nash as nash
from experiments.forge.imbalance_nash import imbalance_nash_context
from experiments.forge.state import state_digest


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "reports/forge/law4-observable-controls/two_player_protocol.json"


def response(reference, observed, gates):
    """Project each function increment onto its own matched nominal direction."""
    roles = {}
    for role in ("generator", "critic"):
        v = reference[role].detach().double().flatten()
        w = observed[role].detach().double().flatten()
        if v.shape != w.shape or not len(v) or not (v.isfinite().all() and w.isfinite().all()):
            raise ValueError(f"invalid paired {role} increment")
        reference_rms = float(v.square().mean().sqrt())
        observed_rms = float(w.square().mean().sqrt())
        if reference_rms < gates["reference_rms_min"]:
            return {"status": "INDETERMINATE", "reason": f"unresolved nominal {role} response"}
        projection = float(w.dot(v) / v.dot(v))
        cosine = float(w.dot(v) / (v.norm() * w.norm())) if observed_rms else None
        roles[role] = dict(reference_rms=reference_rms, observed_rms=observed_rms,
                           signed_response=projection, cosine=cosine)
    g, d = roles["generator"], roles["critic"]
    failed = []
    for role, values in roles.items():
        if values["signed_response"] < gates["signed_response_min_per_role"]:
            failed.append(role + "_response")
        if values["cosine"] is None or values["cosine"] < gates["cosine_min_per_role"]:
            failed.append(role + "_cosine")
    ratio = d["signed_response"] / g["signed_response"] if g["signed_response"] > 0 else None
    low, high = gates["relative_critic_to_generator_interval"]
    if ratio is None or not low <= ratio <= high:
        failed.append("relative_critic_to_generator")
    return dict(status="FAIL" if failed else "PASS", roles=roles, ratio=ratio, failed=failed)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_arm(task, card, protocol, output_dir):
    kind, name = task["id"], card["id"]
    ctx = imbalance_nash_context({"candidate": card, "protocol": {"seed": protocol["protocol_seed"]}},
                                 task, protocol["device"], root=ROOT)
    spec = task["execution"]["host_definition"]

    def make_role(index):
        return nash.build_models_for_spec(spec, z_dim=ctx.recipe.z_dim)[index]

    gen = ctx.construct(lambda: make_role(0), component="generator")
    critic = ctx.construct(lambda: make_role(1), component="discriminator")
    trainer = ctx.build_trainer(gen, critic, max_steps=task["execution"]["steps"])
    model_hashes = {k: state_digest(m.state_dict()) for k, m in (
        ("generator", gen), ("critic", critic), ("prior", trainer.prior))}
    nominal = name == protocol["candidates"][0]
    if nominal:
        initial_critic = deepcopy(critic.state_dict())
    rng = ctx.streams.generator("eval", component="diagnostic", purpose="panel", device="cpu")
    with torch.no_grad():
        latent, _ = trainer.prior.sample(256, generator=rng)
        real = nash.sample_target_for_kind(kind, 128, rng)
        critic_inputs = torch.cat((real, gen(latent)[:128].detach()))

    @torch.no_grad()
    def read_models():
        return {"generator": gen(latent).clone(), "critic": critic(critic_inputs).clone()}

    before = read_models()
    data_rng = ctx.streams.generator("data", component="target", purpose="training", device="cpu")
    batch = nash.sample_target_for_kind(kind, ctx.recipe.batch_size, data_rng, completed_steps=0)
    matched = {"initial_models": model_hashes, "panel": state_digest((latent, critic_inputs)),
               "batch": state_digest(batch), "streams": state_digest(ctx.streams.state_dict())}
    trainer.step(batch)
    after = read_models()
    inc = {r: after[r] - x for r, x in before.items()}
    checkpoint = output_dir / f"{kind}-{name}.pt"
    torch.save({"context": ctx.state_dict(), "latent": latent, "critic_inputs": critic_inputs,
                "before": before, "after": after}, checkpoint)
    row = dict(candidate=name, match=matched, resolved_recipe_sha256=state_digest(ctx.recipe.to_dict()),
               declared_d_lr_mult=ctx.recipe.d_lr_mult, prior=ctx.prior_config, checkpoint_sha256=digest(checkpoint))
    if nominal:
        # Clone the eval stream so the original and damaged critics receive
        # exactly the same clean live draw for the ordinary sample-only scorer.
        eval_state = rng.get_state()

        def quality():
            stream = torch.Generator().set_state(eval_state)
            samples = trainer.sample(task["evaluation"]["eval_samples"], generator=stream)
            obs = nash.score_imbalance_nash_kind(kind, samples, completed_steps=1)
            return state_digest(samples), obs["metrics"]

        sample_hash, metrics = quality()
        critic.load_state_dict(initial_critic)
        damaged = read_models()
        assert torch.equal(damaged["generator"], after["generator"])
        assert torch.equal(damaged["critic"], before["critic"])
        damaged_hash, damaged_metrics = quality()
        assert sample_hash == damaged_hash and metrics == damaged_metrics
        row["critic_rewind_control"] = response(inc, {r: damaged[r] - x for r, x in before.items()}, protocol["gates"])
        row["critic_rewind_control"].update(sample_sha256=sample_hash, identical_sample_metrics=sorted(metrics))
    return row, inc, (before["generator"], after["generator"], real), ctx.recipe.to_dict()


def render(panels, results, path):
    frames = []
    for step in (0, 1):
        frame = Image.new("RGB", (900, 552), "white")
        draw = ImageDraw.Draw(frame)
        draw.text((15, 8), f"Two-player functional response  |  actual public update {step} of 1", fill="black")
        draw.text((15, 28), "Blue: fixed initial MoG codes through live G     Gray: held-out ring target     Both axes [-8, 8]", fill="black")
        for host, rows in enumerate(results):
            for arm, row in enumerate(rows["arms"]):
                x, y = 14 + 294 * arm, 56 + host * 240
                draw.text((x, y), f"{rows['task'].split('_')[2].title()} overpowered / {row['candidate']}", fill="black")
                panel = panels[host][arm]
                draw.rectangle((x, y + 22, x + 155, y + 177), outline="#999999")
                for pts, color in [(panel[2], "#969696"), (panel[step], "#076fa7")]:
                    for u, v in pts.detach().tolist():
                        if abs(u) <= 8 and abs(v) <= 8:
                            px, py = x + (u + 8) * 155 / 16, y + 22 + (8 - v) * 155 / 16
                            draw.ellipse((px - 1, py - 1, px + 1, py + 1), fill=color)
                diagnostic = row["local_response"]
                if step:
                    text = f"Relative D/G: {diagnostic['ratio']:.3f}" if diagnostic.get("ratio") is not None else "Relative D/G: undefined"
                    draw.text((x, y + 184), text + "   " + diagnostic["status"], fill="black")
                else:
                    draw.text((x, y + 184), "Initial state; no update yet", fill="black")
        draw.text((15, 533), "Gate: relative D/G in [0.5, 2], cosine >= 0.9 and each signed response >= 0.25.", fill="black")
        frames.append(frame)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[1300, 2200], loop=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(PROTOCOL.read_text())
    torch.set_num_threads(protocol["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    groups, panels = [], []
    sources = [PROTOCOL, Path(__file__), ROOT / "benchmarks/toy_audit/api_imbalance_nash.py",
               ROOT / "experiments/forge/imbalance_nash.py", ROOT / "particlegan/training.py"]
    for kind in protocol["tasks"]:
        task_path = ROOT / f"configs/forge/tasks/{kind}.json"
        task = json.loads(task_path.read_text())
        sources.append(task_path)
        rows, views = [], []
        for i, name in enumerate(protocol["candidates"]):
            card_path = ROOT / f"configs/forge/ideas/{name}.json"
            sources.append(card_path)
            row, inc, panel, recipe = run_arm(task, json.loads(card_path.read_text()), protocol, args.output)
            if i == 0:
                reference, initial, base_recipe = inc, row["match"], recipe
            assert row["match"] == initial, "initial state, RNG, panel or seen batch differs between candidates"
            assert recipe == {**base_recipe, "d_lr_mult": protocol["d_lr_multipliers"][i]}
            row["local_response"] = response(reference, inc, protocol["gates"])
            print(kind, name, row["local_response"], flush=True)
            if i == 0:
                assert row["local_response"]["status"] == "PASS"
                assert row["critic_rewind_control"]["status"] == "FAIL"
            rows.append(row)
            views.append(panel)
        panels.append(views)
        groups.append({"task": kind, "arms": rows})
    gif = args.output / "two_player_training.gif"
    render(panels, groups, gif)
    receipt = dict(scope="initial coupled functional response", source_base=protocol["base_commit"],
                   torch_version=str(torch.__version__), gif_sha256=digest(gif),
                   sources={str(p.relative_to(ROOT)): digest(p) for p in sources}, groups=groups)
    (args.output / "two_player_results.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
