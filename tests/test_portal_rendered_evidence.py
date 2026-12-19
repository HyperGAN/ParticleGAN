"""Check how the portal stages capability links and Markdown in disclosures."""
from scripts import build_docs_site as portal


def test_markdown_in_disclosures_preserves_examples_and_explicit_opt_out(tmp_path):
    examples = 'Use `<details>`.\n\n~~~html\n<details>\n~~~\n\n<details markdown="0">\n'
    result = portal.transform_markdown(
        examples + '<details>\n<details open>\n',
        src_repo_rel="reports/forge/families/unified.md",
        dst_docs_rel="families/unified.md",
        repo_to_staged={},
        staged_paths=set(),
        root=tmp_path,
    )
    assert result == examples + '<details markdown="1">\n<details open markdown="1">\n'


def test_staged_studies_link_to_their_own_archived_files():
    def stage(source):
        return portal.transform_markdown(
            (portal.ROOT / source).read_text(encoding="utf-8"),
            src_repo_rel=source,
            dst_docs_rel="studies/example.md",
            repo_to_staged={},
            staged_paths=set(),
            root=portal.ROOT,
        )

    blob = "https://github.com/HyperGAN/ParticleGAN/blob/"
    noise = stage("reports/forge/studies/NO_OUTPUT_NOISE_INDEPENDENT_AUDIT.md")
    saved = stage("reports/forge/studies/SCIENTIFIC_CALIBRATION_SAVED_AUDIT.md")
    assert noise.count(f"{blob}41e34ade92993ff6fc987981960b49dda63c4eaa/reports/forge/attempts/") == 1
    assert saved.count(f"{blob}0959af91cad4e63b43441f9b7cbbaad8c5095c05/reports/forge/attempts/") == 6
    retained = f"{blob}develop/reports/forge/attempts/dca8c7aa0eca484c9270d07125f7cb0b/result.json"
    assert retained in noise and retained in saved
    holdout = stage("reports/forge/studies/r3-calibration-holdout.md")
    assert holdout.count(f"{blob}895aa88618a63b20b380a2c36d5016d18801441f/configs/forge/views/") == 2
    axiom = stage("reports/axiom/axiom-v4-failure-analysis.md")
    assert (
        f"{blob}58268ad6a459bbf3fd4fae888b762dd96ded0d4b/configs/forge/tasks/"
        "model_ae_ddgan_gaussian_chain.json#L367"
    ) in axiom
    study = stage("reports/forge/studies/NO_OUTPUT_NOISE_REFERENCE_V1.md")
    assert "the handoff (not included in this repository)" in study
    assert "scientific-calibration-2026-09-30.md" not in study


def test_capability_navigation_and_bidirectional_links(tmp_path, monkeypatch):
    monkeypatch.setattr(portal, "build_portal_leaderboard_payload", lambda *args, **kwargs: {})
    (tmp_path / "mkdocs.yml").write_text("site_name: Test\n")
    reports = tmp_path / "reports/forge"
    reports.mkdir(parents=True)
    (reports / "LAWS_HUB.md").write_text("# Laws\n\n[Capabilities](capabilities/README.md)\n")
    (reports / "technique-inventory.md").write_text(
        "# Matrix\n\n[1/3](capabilities/critic.md#family-unified)\n"
    )
    build = tmp_path / "build"
    docs = build / "docs"
    kwargs = {"build_dir": build, "site_dir": tmp_path / "site"}
    portal.stage_docs_site(tmp_path, **kwargs)
    assert "capabilities/index.md" not in (build / "mkdocs.yml").read_text()

    capabilities = reports / "capabilities"
    capabilities.mkdir()
    (capabilities / "README.md").write_text("# Capabilities\n\n[Critic](critic.md)\n")
    (capabilities / "critic.md").write_text(
        '# Can the critic generalize?\n\n<a name="family-unified"></a>\n\n[Theory](../LAWS_HUB.md)\n'
    )
    portal.stage_docs_site(tmp_path, **kwargs)
    nav = (build / "mkdocs.yml").read_text()
    assert '"capabilities/index.md"' in nav
    assert '"Can the critic generalize?": "capabilities/critic.md"' in nav
    assert "[Capabilities](../capabilities/index.md)" in (docs / "laws/index.md").read_text()
    assert "[1/3](capabilities/critic.md#family-unified)" in (docs / "technique-inventory.md").read_text()
    critic = (docs / "capabilities/critic.md").read_text()
    assert '<a id="family-unified"></a>' in critic
    assert "[Theory](../laws/index.md)" in critic
