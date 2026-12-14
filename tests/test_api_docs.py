"""Run selected public API examples exactly as a reader copies them."""

from ast import literal_eval
from dataclasses import asdict
import re

import torch

from particlegan import get_recipe
from tests.api_docs import GUIDE, python_blocks, section


def run_example(heading):
    (block,) = python_blocks(heading)
    namespace = {"__name__": "__api_example__"}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        exec(compile(block, str(GUIDE), "exec"), namespace)
    return namespace


def test_inspect_resolved_recipe(capsys):
    heading = "### Inspect a resolved recipe"
    example = run_example(heading)
    recipe = get_recipe()
    assert example["fields"] == asdict(recipe)
    assert example["saved_fields"] == recipe.to_dict()

    default, pinned, loss = capsys.readouterr().out.splitlines()
    assert default == f"ae_gan {recipe.critic_formulation} {recipe.optimizer_family}"
    assert pinned == "ae_gan ka2 formulation"
    assert loss == f"{recipe.rhbi_self_coupling} {type(recipe.make_loss()).__name__}"
    assert f"`{loss}`" in section(heading)


def test_documented_default_settings_match_resolved_recipe():
    fields = asdict(get_recipe())
    checked = set()
    for row in section("### Default settings").splitlines():
        if not row.startswith("| `"):
            continue
        names, values = row.strip("|").split("|")
        keys = re.findall(r"`([^`]+)`", names)
        # Ignore explanatory notes outside the list of code-formatted values.
        defaults = re.findall(r"`([^`]+)`", values.partition(" (")[0])
        for key, value in zip(keys, defaults, strict=True):
            documented = value if isinstance(fields[key], str) else literal_eval(value)
            assert fields[key] == documented, key
            checked.add(key)
    assert {"critic_formulation", "optimizer_family", "rhbi_self_coupling"} <= checked


def test_train_ddgan_and_sample_both_classes():
    example = run_example("## A minimal DDGAN + UCD loop")
    recipe = example["recipe"]
    assert recipe.model == "ddgan" and recipe.conditioning == "ucd"
    assert recipe.num_classes == 2
    assert torch.isfinite(example["d_loss"]) and torch.isfinite(example["g_loss"])
    assert example["labels"].unique().tolist() == [0, 1]
    assert example["samples"].shape == (64, 2)
    assert torch.isfinite(example["samples"]).all()
