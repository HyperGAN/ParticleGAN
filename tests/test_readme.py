"""Run the README training and checkpoint examples on CPU."""
import json
import re
from pathlib import Path
import runpy
import shlex
import sys

import torch
from particlegan import GANTrainer

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
SMALL = "total_steps=3, batch_size=32, num_particles=64"


def _shrink(code, original):
    assert original in code, original
    return code.replace(original, f"get_recipe({SMALL})")


def test_readme_quickstart_resumes_saved_recipe_after_default_changes(tmp_path, monkeypatch, capsys):
    first, resume = re.findall(r"^python -u (examples/quickstart_gan\.py .+)$", README, re.M)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())

    def run(command):
        args = shlex.split(command)
        monkeypatch.setattr(sys, "argv", args)
        with torch.random.fork_rng(devices=[]):
            runpy.run_path(str(ROOT / args[0]), run_name="__main__")
        lines = capsys.readouterr().out.splitlines()
        return json.loads(lines[0]), lines[-1]

    start, message = run(first)
    assert start["completed_steps"] == 0 and message.startswith("Saved step 1 to ")
    monkeypatch.setattr("particlegan.recipes.DEFAULT_RECIPE", "ka2")
    restored, message = run(resume)
    assert restored["recipe"] == start["recipe"]
    assert restored["completed_steps"] == 1 and message.startswith("Saved step 2 to ")


def test_readme_loop_and_trainer_snippet_run(monkeypatch):
    section = README.split("## Train a GAN\n", 1)[1].split("\n## ", 1)[0]
    trainer, = re.findall(r"```python\n(.*?)```", section, re.S)
    observed = []
    original_step = GANTrainer.step

    def record_step(self, *args, **kwargs):
        result = original_step(self, *args, **kwargs)
        observed.append(result)
        return result

    monkeypatch.setattr(GANTrainer, "step", record_step)
    torch.manual_seed(0)
    namespace = {"__name__": "__readme__"}
    exec(compile(_shrink(trainer, "get_recipe(total_steps=2000)"), "README.md", "exec"), namespace)
    assert namespace["trainer"].completed_steps == 3
    assert namespace["trainer"].opt_d.record.observed_steps == 3
    assert len(observed) == 3
    assert all(torch.isfinite(row[key]) for row in observed for key in ("loss_g", "loss_d"))
    assert namespace["samples"].shape == (1024, 2) and torch.isfinite(namespace["samples"]).all()
