"""Keep the public README illustration aligned with the selected default and its evidence."""
import hashlib
import json
from pathlib import Path

from particlegan import get_recipe

ROOT = Path(__file__).resolve().parents[1]


def test_gaussian_animation_matches_the_archived_0191_unified_v21_recipe():
    receipt = json.loads((ROOT / 'reports/readme-100gaussians/summary-current.json').read_text())
    archived_default = get_recipe('unified_v21')
    prior = receipt['prior']
    expected = json.loads(json.dumps(archived_default.replace(
        prior_kind=prior['kind'] if prior['kind'] == 'mog' else 'particles',
        sigma_rel=0.0,
        standardize=prior['standardize'],
        num_particles=prior['num_particles'],
    ).to_dict()))
    assert receipt['default_recipe'] == archived_default.name == 'unified_v21'
    assert receipt['recipe'] == expected, 'Archived 0.19.1 README illustration must match get_recipe("unified_v21")'
    assert prior == {
        'kind': 'mog',
        'class_name': 'MoGParticlePrior',
        'num_particles': 20000,
        'z_dim': 2,
        'sigma': 0.025,
        'standardize': False,
        'learnable': True,
    }
    assert receipt['completed_steps'] == receipt.get('execution_budget', expected['total_steps'])
    assert receipt['completed_steps'] >= expected['total_steps']
    assert receipt['seed'] == 0
    assert receipt['task']['initialization'] == {'generator': 0, 'critic': 1, 'prior': 2}
    archived_011 = receipt['artifact_archive']['archived_0110_7k_mog']
    assert archived_011['commit'] == '20215006d8c0b0985e9841f157f0298c532b325a'
    assert archived_011['gif_blob'] == '9cf065c1c2b1f39808b3628c998f7ecf7a4036b2'
    assert archived_011['summary_blob'] == '326c8f03f9483266f6dedb8e649b0c233ef25d2f'
    archived = receipt['artifact_archive']['archived_090_20k_particle_cloud']
    assert archived['commit'] == '1bc01a7bf4b151c01073c35f59a1d894d0917571'
    assert archived['gif_blob'] == '4f97aee33969d391182338dd41a90e3c896eb11a'
    assert archived['summary_blob'] == 'f6f31cc543f7960c6c79d95d3e2a7e7db4eecb5b'


def test_readme_current_default_illustration_uses_actual_candidate_training():
    readme = (ROOT / 'README.md').read_text()
    # Current default stripes GIF is backed by the selected-cohort unified-v21 Forge receipt & HF media index.
    media_index = json.loads((ROOT / 'reports/forge/leaderboard-media-index.json').read_text())
    v21_media = next(
        item for item in media_index['items']
        if item.get('candidate_id') == 'unified-v21' and item.get('task_id') == 'img_stripes2'
    )
    assert v21_media['attempt_id'] == 'd62ed0d832854039870e6f9019ef67e1'
    assert v21_media['cohort_match'] == 'selected_cohort'
    assert v21_media['recorded_grade'] == v21_media['selected_cohort_grade'] == 'PASS'
    assert v21_media['kind'] == 'actual_training_saved_observations_gif'
    assert v21_media['optimizer_updates_added'] == v21_media['sampling_draws_added'] == 0
    v21_receipt = json.loads(
        (ROOT / f"reports/forge/technique-receipts/{v21_media['attempt_id']}.json").read_text()
    )
    v21_task = v21_receipt['task_results'][0]
    assert v21_receipt['candidate_id'] == 'unified-v21'
    assert v21_task['task_id'] == 'img_stripes2'
    assert v21_task['status'] == 'PASS'
    assert v21_task['cost']['completed_steps'] == 600
    assert v21_media['gif_relpath'] in readme
    assert f"reports/forge/technique-receipts/{v21_media['attempt_id']}.json" in readme

    # Archived 0.9.1 BISPF stripes GIF and receipt remain preserved byte for byte.
    base = ROOT / 'reports/forge/bispf-throughput'
    path = 'media/bispf-throughput-v1/img_stripes2.gif'
    receipt = json.loads((base / path).with_suffix('.json').read_text())
    readout = json.loads((base / 'results.json').read_text())
    row = next(item for item in readout['attempts'] if item.get('media', {}).get('path') == path)
    assert row['candidate'] == readout['candidate'] == 'bispf-throughput-v1'
    assert row['status'] == receipt['recorded_grade'] == 'PASS'
    assert row['cost']['completed_steps'] == 600
    assert receipt['kind'] == 'actual_training_saved_observations_gif'
    assert receipt['optimizer_updates_added'] == receipt['sampling_draws_added'] == 0
    assert hashlib.sha256((base / path).read_bytes()).hexdigest() == receipt['gif_sha256']
    assert str((base / path).relative_to(ROOT)) in readme
    assert get_recipe('bispf_optimized').optimizer_svd_backend == 'batched'
    assert get_recipe('bispf_optimized').training_precision == 'bf16_channels_last'


def test_readme_animation_preserves_its_recorded_verdict_and_gif():
    receipt = json.loads((ROOT / 'reports/readme-100gaussians/summary-current.json').read_text())
    animation = ROOT / '100gaussians.gif'
    assert hashlib.sha256(animation.read_bytes()).hexdigest() == receipt['render']['gif_sha256']
    assert receipt['render']['observations_sha256'] == receipt['observations_sha256']
    assert receipt['render']['frame_steps'] == receipt['media_steps']
    assert receipt['media_steps'][0] == 0
    assert receipt['media_steps'][-1] == receipt['completed_steps']
    assert len(receipt['terminal_checks']) == receipt['gate']['terminal_checks']
    passed = all(row['modes'] == 100 and row['hq'] >= .95 for row in receipt['terminal_checks'])
    assert receipt['status'] == ('PASS' if passed else 'FAIL')
    assert receipt['render']['status'] == receipt['status']
