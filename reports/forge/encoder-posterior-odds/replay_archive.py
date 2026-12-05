"""Replay one receipt with its original ParticleGAN sources and trained checkpoints."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[3]
RUNS = {
    "axiom-v7": "forge/axiom-v7-stage4/work/axiom-v7/model_vae_categorical",
    "rhbi-v7": "forge-rhbi-v7/screen_cond_canary/custom_cot_145_model_vae_categorical",
    "wfr-m3": "forge/wfr-core-m3/work/wfr-core/model_vae_categorical",
    "wfr-m22": "forge/wfr-core-m22/work/wfr-core/model_vae_categorical",
}
# That run recorded locally modified training sources. The committed Git
# blobs below reproduce the SHA-256 file identities in its original receipt.
RHBI_BLOBS = {
    "particlegan/_rhbi/critic.py": "55e79890d84af93b8d3446876315b2ef18a40011",
    "particlegan/_rhbi/loss.py": "0efdd7f38a6518ad873d7f944a182691d98330ba",
    "particlegan/_rhbi/primitive.py": "bea8368ec1357818b4f15431f9b2d1b848e9218a",
    "particlegan/optim/dualnorm.py": "91ddcd5c753d96d264f1a9948d1074d76efbc559",
    "particlegan/recipes.py": "a32cc71ae4447c08ba099d41f4a94633625ed18a",
    "particlegan/rhbi.py": "ee575563a3b59130373dfc8983cf03284884105b",
    "particlegan/training.py": "1d8bed381d5b7b9f88d52f409fffb3adcc9c74a3",
}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cohort", choices=RUNS)
    cli.add_argument("runs", type=Path, help="directory containing the original local runs")
    cli.add_argument("output", type=Path, help="new directory for the compact receipt and GIF")
    args = cli.parse_args()
    run = (args.runs / RUNS[args.cohort]).resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = json.loads((run / "api/receipt.json").read_text())["source"]
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "source"
        tree.mkdir()
        tar = Path(tmp) / "original.tar"
        subprocess.run(["git", "archive", "--output", str(tar), source["commit"], "benchmarks",
                        "particlegan", "particlegan_forge", "experiments", "lib", "configs/forge/tasks"],
                       check=True, cwd=ROOT)
        with tarfile.open(tar) as archive:
            archive.extractall(tree, filter="data")
        if args.cohort == "rhbi-v7":
            for filename, blob in RHBI_BLOBS.items():
                (tree / filename).write_bytes(subprocess.check_output(["git", "cat-file", "blob", blob], cwd=ROOT))
        env = dict(os.environ, PYTHONPATH=str(tree), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        subprocess.run([sys.executable, str(ROOT / "benchmarks/toy_audit/encoder_posterior_odds.py"),
                        str(run), str(output)], cwd=tree, env=env, check=True)


if __name__ == "__main__":
    main()
