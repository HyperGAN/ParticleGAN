"""Public recipe binding and module-aware construction, not training gates."""
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn

from particlegan import DEFAULT_RECIPE, Recipe, get_recipe, get_recipe_fields


ROOT = Path(__file__).resolve().parents[1]


def test_public_default_matches_every_selected_candidate_field_except_label():
    unified_v22_candidate = json.loads((ROOT / "configs/forge/ideas/unified-v22.json").read_text())
    actual = json.loads(json.dumps(asdict(get_recipe())))
    assert DEFAULT_RECIPE == actual["name"] == "unified_v22"
    for field, value in unified_v22_candidate["recipe_overrides"].items():
        if field != "name":
            assert actual[field] == value, field
    assert get_recipe() == get_recipe("unified_v22")
    assert Recipe.from_dict(get_recipe().to_dict()) == get_recipe()
    assert actual["optimizer_family"] == "unified_v22_equil"
    assert actual["critic_formulation"] == "unified_v22"
    assert actual["prior_regularizer"] == "unified_v22"
    assert actual["training_precision"] == "bf16_channels_last"
    # Explicit unified_v21 (0.19.x default) matches every non-label unified-v21 candidate field.
    unified_v21_candidate = json.loads((ROOT / "configs/forge/ideas/unified-v21.json").read_text())
    v21_actual = json.loads(json.dumps(asdict(get_recipe("unified_v21"))))
    for field, value in unified_v21_candidate["recipe_overrides"].items():
        if field != "name":
            assert v21_actual[field] == value, field
    assert v21_actual["optimizer_family"] == "unified_v21_equil"
    assert v21_actual["critic_formulation"] == "unified_v21"
    assert v21_actual["prior_regularizer"] == "unified_v21"
    assert v21_actual["training_precision"] == "bf16_channels_last"
    # Explicit unified_v20 (0.18.x default) matches every non-label unified-v20 candidate field.
    unified_v20_candidate = json.loads((ROOT / "configs/forge/ideas/unified-v20.json").read_text())
    v20_actual = json.loads(json.dumps(asdict(get_recipe("unified_v20"))))
    for field, value in unified_v20_candidate["recipe_overrides"].items():
        if field != "name":
            assert v20_actual[field] == value, field
    assert v20_actual["optimizer_family"] == "unified_v20_equil"
    assert v20_actual["critic_formulation"] == "unified_v20"
    assert v20_actual["prior_regularizer"] == "unified_v20"
    assert v20_actual["training_precision"] == "bf16_channels_last"
    # Explicit unified_v19 (0.17.0 default) matches every non-label unified-v19 candidate field.
    unified_v19_candidate = json.loads((ROOT / "configs/forge/ideas/unified-v19.json").read_text())
    v19_actual = json.loads(json.dumps(asdict(get_recipe("unified_v19"))))
    for field, value in unified_v19_candidate["recipe_overrides"].items():
        if field != "name":
            assert v19_actual[field] == value, field
    assert v19_actual["optimizer_family"] == "unified_v19_equil"
    assert v19_actual["critic_formulation"] == "unified_v19"
    assert v19_actual["prior_regularizer"] == "unified_v19"
    assert v19_actual["training_precision"] == "bf16_channels_last"
    # Explicit unified_v18 preset matches every non-label unified-v18 candidate field.
    unified_v18_candidate = json.loads((ROOT / "configs/forge/ideas/unified-v18.json").read_text())
    v18_actual = json.loads(json.dumps(asdict(get_recipe("unified_v18"))))
    for field, value in unified_v18_candidate["recipe_overrides"].items():
        if field != "name":
            assert v18_actual[field] == value, field
    assert v18_actual["optimizer_family"] == "unified_v18_equil"
    assert v18_actual["critic_formulation"] == "unified_v18"
    assert v18_actual["prior_regularizer"] == "unified_v18"
    # Explicit unified_v17 (0.16.x default) matches every non-label unified-v17 candidate field.
    unified_v17_candidate = json.loads((ROOT / "configs/forge/ideas/unified-v17.json").read_text())
    v17_actual = json.loads(json.dumps(asdict(get_recipe("unified_v17"))))
    for field, value in unified_v17_candidate["recipe_overrides"].items():
        if field != "name":
            assert v17_actual[field] == value, field
    assert v17_actual["optimizer_family"] == "unified_v17_equil"
    assert v17_actual["critic_formulation"] == "unified_v17"
    assert v17_actual["prior_regularizer"] == "unified_v17"
    # Explicit unified_v16 (0.15.0 default) matches every non-label unified-v16 candidate field.
    unified_v16_candidate = json.loads((ROOT / "configs/forge/ideas/unified-v16.json").read_text())
    v16_actual = json.loads(json.dumps(asdict(get_recipe("unified_v16"))))
    for field, value in unified_v16_candidate["recipe_overrides"].items():
        if field != "name":
            assert v16_actual[field] == value, field
    assert v16_actual["optimizer_family"] == "unified_v16_equil"
    assert v16_actual["critic_formulation"] == "unified_v16"
    assert v16_actual["prior_regularizer"] == "unified_v16"
    # Explicit axiom (0.14.0 default) matches every non-label axiom-v6 candidate field.
    axiom_candidate = json.loads((ROOT / "configs/forge/ideas/axiom-v6.json").read_text())
    axiom_actual = json.loads(json.dumps(asdict(get_recipe("axiom"))))
    for field, value in axiom_candidate["recipe_overrides"].items():
        if field != "name":
            assert axiom_actual[field] == value, field
    assert axiom_actual["optimizer_family"] == "axiom"
    assert axiom_actual["critic_formulation"] == "axiom"
    assert axiom_actual["prior_regularizer"] == "axiom"
    # Explicit axiom_v7 candidate matches every non-label recipe field without changing DEFAULT_RECIPE.
    v7_candidate = json.loads((ROOT / "configs/forge/ideas/axiom-v7.json").read_text())
    v7_actual = json.loads(json.dumps(asdict(get_recipe("axiom_v7"))))
    for field, value in v7_candidate["recipe_overrides"].items():
        if field != "name":
            assert v7_actual[field] == value, field
    assert v7_actual["optimizer_family"] == "axiom_v7"
    assert v7_actual["critic_formulation"] == "axiom_v7"
    assert v7_actual["prior_regularizer"] == "axiom_v7"
    # Explicit wfr_core candidate matches every non-label recipe field without changing DEFAULT_RECIPE.
    wfr_candidate = json.loads((ROOT / "configs/forge/ideas/wfr-core.json").read_text())
    wfr_actual = json.loads(json.dumps(asdict(get_recipe("wfr_core"))))
    for field, value in wfr_candidate["recipe_overrides"].items():
        if field != "name":
            assert wfr_actual[field] == value, field
    assert wfr_actual["optimizer_family"] == "wfr_core"
    assert wfr_actual["critic_formulation"] == "wfr_core"
    assert get_recipe("axiom_v6").to_dict() == {**get_recipe("axiom").to_dict(), "name": "axiom_v6"}
    # Explicit unified_v15, unified_v12, unified_v11, empf, rhbi_optimized, bispf_optimized, historical snapshot restoration, and presets keep their meaning.
    v15_candidate = json.loads((ROOT / "configs/forge/ideas/unified-v15.json").read_text())
    v15_actual = json.loads(json.dumps(asdict(get_recipe("unified_v15"))))
    for field, value in v15_candidate["recipe_overrides"].items():
        if field != "name":
            assert v15_actual[field] == value, field
    assert v15_actual["optimizer_family"] == "unified_v15_equil"
    v12_candidate = json.loads((ROOT / "configs/forge/ideas/unified-v12.json").read_text())
    v12_actual = json.loads(json.dumps(asdict(get_recipe("unified_v12"))))
    for field, value in v12_candidate["recipe_overrides"].items():
        if field != "name":
            assert v12_actual[field] == value, field
    assert v12_actual["optimizer_family"] == "unified_v12_equil"
    v11_candidate = json.loads((ROOT / "configs/forge/ideas/unified-v11.json").read_text())
    v11_actual = json.loads(json.dumps(asdict(get_recipe("unified_v11"))))
    for field, value in v11_candidate["recipe_overrides"].items():
        if field != "name":
            assert v11_actual[field] == value, field
    assert v11_actual["optimizer_family"] == "unified_v11_equil"
    empf_candidate = json.loads((ROOT / "configs/forge/ideas/empf-v8.json").read_text())
    empf_actual = json.loads(json.dumps(asdict(get_recipe("empf"))))
    for field, value in empf_candidate["recipe_overrides"].items():
        if field != "name":
            assert empf_actual[field] == value, field
    assert empf_actual["optimizer_dense_profile"] == "newton_schulz_hybrid_v1"
    assert empf_actual["optimizer_svd_backend"] == "batched"
    assert empf_actual["training_precision"] == "bf16_channels_last"
    rhbi_candidate = json.loads((ROOT / "configs/forge/ideas/rhbi-v12.json").read_text())
    rhbi_actual = json.loads(json.dumps(asdict(get_recipe("rhbi_optimized"))))
    for field, value in rhbi_candidate["recipe_overrides"].items():
        if field != "name":
            assert rhbi_actual[field] == value, field
    assert rhbi_actual["optimizer_dense_profile"] == "polar_cpu_v1"
    assert rhbi_actual["optimizer_svd_backend"] == "native"
    assert rhbi_actual["training_precision"] == "float32"
    bispf_candidate = json.loads((ROOT / "configs/forge/ideas/bispf-throughput-v1.json").read_text())
    bispf_actual = json.loads(json.dumps(asdict(get_recipe("bispf_optimized"))))
    for field, value in bispf_candidate["recipe_overrides"].items():
        if field != "name":
            assert bispf_actual[field] == value, field
    assert Recipe.from_dict({}) == get_recipe("ka2")
    assert get_recipe("bispf").optimizer_family == "formulation"
    assert get_recipe("bispf").loss == "relativistic"
    assert get_recipe("bispf").prior_reg == .05


@pytest.mark.parametrize("name", ["gan", "unified_v22", "unified_v21", "unified_v20", "unified_v19", "unified_v18", "unified_v17", "unified_v16", "axiom", "axiom_v6", "axiom_v7", "wfr_core", "unified_v15", "unified_v12", "unified_v11", "minimal", "rhbi_optimized", "rhbi", "empf", "bispf_optimized", "bispf", "mog", "ae_ddgan", "ka2"])
def test_plain_fields_match_validated_recipe(name):
    assert get_recipe_fields(name) == asdict(get_recipe(name))


def test_plain_fields_load_without_torch_or_package_import():
    source = ROOT / "particlegan/recipes.py"
    script = """
import importlib.util, sys
class BlockTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'torch' or fullname.startswith('torch.'):
            raise AssertionError('configuration resolution imported Torch')
sys.meta_path.insert(0, BlockTorch())
spec = importlib.util.spec_from_file_location('standalone_recipes', sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
values = module.get_recipe_fields('ae_gan', z_dim=3)
assert values['name'] == 'ae_gan'
assert values['z_dim'] == 3 and values['optimizer_family'] == 'unified_v22_equil'
assert values['critic_formulation'] == 'unified_v22'
assert values['prior_regularizer'] == 'unified_v22'
assert values['constraint_geometry_mode'] == 'direction_blend'
assert values['training_precision'] == 'bf16_channels_last'
assert 'torch' not in sys.modules and 'particlegan' not in sys.modules
"""
    subprocess.run([sys.executable, "-I", "-c", script, str(source)], check=True)


def test_plain_fields_reject_unknown_fields_without_value_validation():
    with pytest.raises(TypeError, match="Unknown recipe field"):
        get_recipe_fields(missing_option=True)
    assert get_recipe_fields(lr=-1)["lr"] == -1
    with pytest.raises(ValueError):
        get_recipe(lr=-1)


def configuration(**overrides):
    return get_recipe("bispf_optimized", constraint_geometry_mode="none", **overrides)


def test_custom_groups_bind_only_supplied_parameters_and_preserve_fields():
    model = nn.Sequential(nn.Conv2d(2, 3, 1), nn.Conv2d(3, 1, 1))
    model[0].bias.requires_grad_(False)
    optimizer = configuration().make_generator_optimizer([
        {"params": model[0].parameters(), "role": "encoder", "lr": .123, "host_label": "head"},
    ], modules=[model])
    assert len(optimizer.param_groups) == 1
    group = optimizer.param_groups[0]
    assert group["params"] == [model[0].weight]
    assert group["lr"] == .123 and group["role"] == "encoder" and group["host_label"] == "head"
    assert group["dualnorm_convolution"]["layout"] == "conv2d_out_in"
    assert group["dualnorm_convolution"]["update_version"] == "per_offset_quintic_hybrid_v1"
    assert all(parameter is not model[1].weight for parameter in group["params"])


def test_bound_groups_have_identical_updates_and_resume_to_module_factory():
    left = nn.Sequential(nn.Conv2d(2, 3, 1), nn.ConvTranspose2d(3, 2, 1))
    right = deepcopy(left)
    recipe = configuration(optimizer_momentum=.5)
    explicit = recipe.make_generator_optimizer([{"params": left.parameters(), "role": "generator"}], modules=left)
    automatic = recipe.make_generator_optimizer(right)
    for step in range(2):
        for a, b in zip(left.parameters(), right.parameters()):
            gradient = torch.arange(a.numel(), dtype=a.dtype).reshape(a.shape).sin() + step
            a.grad, b.grad = gradient, gradient.clone()
        explicit.step()
        automatic.step()
        for a, b in zip(left.parameters(), right.parameters()):
            assert torch.equal(a, b)
        if step == 0:
            explicit.load_state_dict(deepcopy(automatic.state_dict()))


@pytest.mark.parametrize("trainable", [False, True])
def test_pretrained_parameters_keep_values_and_input_gradients(trainable):
    trunk = nn.Sequential(nn.Linear(3, 4), nn.Tanh()).requires_grad_(trainable)
    head = nn.Linear(4, 2)
    model = nn.Sequential(trunk, head)
    original = deepcopy(model.state_dict())
    # A stale gradient must not make a permanently frozen weight update-owned.
    trunk[0].weight.grad = torch.ones_like(trunk[0].weight)
    optimizer = configuration().make_generator_optimizer([
        {"params": model.parameters(), "role": "generator"}
    ], modules=model)
    owned = {id(parameter) for group in optimizer.param_groups for parameter in group["params"]}
    assert owned == {id(parameter) for parameter in model.parameters() if parameter.requires_grad}
    assert all(torch.equal(value, original[key]) for key, value in model.state_dict().items())
    inputs = torch.ones(2, 3, requires_grad=True)
    model(inputs).square().mean().backward()
    assert inputs.grad is not None and inputs.grad.norm() > 0
    optimizer.step()
    if not trainable:
        for key, value in trunk.state_dict().items():
            assert torch.equal(value, original["0." + key])
    else:
        assert not torch.equal(trunk[0].weight, original["0.0.weight"])
    assert not torch.equal(head.weight, original["1.weight"])


def test_module_binding_rejects_non_module_owners():
    model = nn.Linear(2, 1)
    with pytest.raises(TypeError, match="torch.nn.Module"):
        configuration().make_generator_optimizer(model.parameters(), modules=[object()])


def test_shared_weights_cannot_claim_conflicting_module_layouts():
    convolution = nn.Conv2d(2, 3, 1, bias=False)
    transpose = nn.ConvTranspose2d(3, 2, 1, bias=False)
    transpose.weight = convolution.weight
    with pytest.raises(ValueError, match="incompatible module layouts"):
        configuration().make_generator_optimizer([convolution.weight], modules=[convolution, transpose])
