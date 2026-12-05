"""Restore each retained midpoint and independently replay its remaining ordinary updates."""

import argparse
import json
from pathlib import Path

import torch

from experiments.forge import two_player_balance as adapter
from experiments.forge.contracts import read_json
from experiments.forge.state import state_digest

from . import api_imbalance_nash as nash
from . import two_player_balance as probe


def replay(directory):
    task = read_json(adapter.ROOT / "configs/forge/tasks" / f"{adapter.TASK}.json")
    request = read_json(directory / "request.json")["request"]
    summary = {}
    for host in probe.HOSTS:
        halfway = torch.load(
            directory / f"{host}-{probe.STEPS // 2}.pt", map_location="cpu", weights_only=False
        )
        final = torch.load(directory / f"{host}-{probe.STEPS}.pt", map_location="cpu", weights_only=False)
        ctx, trainer, data, latent, real = adapter.setup(request, task, host)
        if not torch.equal(halfway["latent"], latent) or not torch.equal(halfway["real"], real):
            raise ValueError("reconstructed evaluation panel differs")
        ctx.load_state_dict(halfway["context"])
        seen = halfway["seen_batches"].copy()
        for step in range(probe.STEPS // 2, probe.STEPS):
            batch = nash.sample_target_for_kind(host, ctx.recipe.batch_size, data, completed_steps=step)
            seen.append(state_digest(batch))
            trainer.step(batch)
        regenerated = state_digest(ctx.state_dict())
        if regenerated != state_digest(final["context"]) or seen != final["seen_batches"]:
            raise ValueError(f"replayed terminal context or batch sequence differs for {host}")
        summary[host] = {
            "midpoint": probe.STEPS // 2,
            "final": probe.STEPS,
            "replayed_context_sha256": regenerated,
            "batch_sequence_sha256": state_digest(seen),
        }
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(replay(args.attempt), indent=2))
