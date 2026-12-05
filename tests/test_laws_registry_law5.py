"""Schema, anchor, provisional Law 5, mathematical control, and compatibility tests for Track C."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pytest

from experiments.forge import experiment_docs, family_documentation, hf_publish, laws_registry
from scripts.four_laws_audit.p9_verify_receipts import audit_four_laws_links


ROOT = Path(__file__).resolve().parents[1]
FOUR_LAWS_DOC = ROOT / "docs/four-laws.md"
THEORY_LAWS_DOC = ROOT / "docs/theory-laws.md"
THEORY_LEARNINGS_DOC = ROOT / "docs/theory-learnings.md"
AXIOM_FAMILY_DOC = ROOT / "configs/forge/family-documentation/axiom.json"


def _github_heading_slugs(markdown_text: str) -> set[str]:
    stripped = re.sub(r"```.*?```", "", markdown_text, flags=re.S)
    seen: dict[str, int] = {}
    anchors: set[str] = set()
    for heading in re.findall(r"^#{1,6} (.*)$", stripped, flags=re.M):
        slug = re.sub(r"[^\w\s-]", "", heading.strip().lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(f"{slug}-{count}" if count else slug)
    return anchors


def test_laws_registry_loads_active_four_and_provisional_law5():
    summary = laws_registry.validate_laws_registry(ROOT)
    assert summary == {
        "status": "valid",
        "schema_version": 2,
        "epistemic_status": "provisional_evolving",
        "laws": 5,
        "sub_laws": 17,
    }

    registry = laws_registry.load_laws(ROOT)
    assert registry is not None
    assert laws_registry.top_level_law_ids(ROOT) == ["law1", "law2", "law3", "law4", "law5"]
    assert [law["id"] for law in laws_registry.active_laws(ROOT)] == ["law1", "law2", "law3", "law4", "law5"]
    assert [law["id"] for law in laws_registry.provisional_laws(ROOT)] == []
    assert [law["id"] for law in laws_registry.laws_by_status(ROOT, ("active", "provisional"))] == [
        "law1", "law2", "law3", "law4", "law5"
    ]

    with pytest.raises(ValueError, match="must be one of"):
        laws_registry.laws_by_status(ROOT, "nonexistent_status")

    by_id = {law["id"]: law for law in registry["laws"]}
    law5 = by_id["law5"]
    assert law5["short_label"] == "Law 5"
    assert law5["title"] == "Finite-Action Physical Work Efficiency"
    assert law5["status"] == "active"
    assert law5["doc_anchor"] == "law-5--finite-action-physical-work-efficiency"
    assert [sub["id"] for sub in law5["sub_laws"]] == ["law5_step", "law5_action"]

    # Schema v2 non-overlapping decoupled sub-laws (3+4+4+4+2 = 17) with explicit legacy_aliases
    assert [sub["id"] for sub in by_id["law1"]["sub_laws"]] == ["law1_aniso", "law1_highd_rank", "law1_chart"]
    assert [sub["id"] for sub in by_id["law2"]["sub_laws"]] == [
        "law2_slope",
        "law2_dissip",
        "law2_deriv",
        "law2_gen",
    ]
    assert [sub["id"] for sub in by_id["law3"]["sub_laws"]] == [
        "law3_obs",
        "law3_metric",
        "law3_cond_fiber",
        "law3_bigan_inv",
    ]
    assert [sub["id"] for sub in by_id["law4"]["sub_laws"]] == [
        "law4_narrow_trust",
        "law4_bn_conv",
        "law4_cond",
        "law4_game",
    ]
    assert laws_registry.resolve_law_id(ROOT, "law5a") == ["law3_obs"]
    assert laws_registry.resolve_law_id(ROOT, "law5b") == ["law3_metric"]
    assert laws_registry.resolve_law_id(ROOT, "law5c") == ["law3_cond_fiber", "law3_bigan_inv"]
    assert laws_registry.resolve_law_id(ROOT, "law3b") == ["law3_cond_fiber", "law3_bigan_inv"]
    assert laws_registry.resolve_law_id(ROOT, "law3_fiber") == ["law3_cond_fiber", "law3_bigan_inv"]
    assert laws_registry.resolve_law_id(ROOT, "law1_metric") == ["law1_aniso", "law1_highd_rank"]
    assert laws_registry.resolve_law_id(ROOT, "law4_realize") == ["law4_narrow_trust", "law4_bn_conv"]
    ep = laws_registry.energy_policy(ROOT)
    assert isinstance(ep, dict) and ep["primary_metric"] == "joules_to_sustained_pass" and ep["cohort_isolated"] is True


def test_four_laws_doc_anchors_links_and_required_amendments():
    stub_text = FOUR_LAWS_DOC.read_text(encoding="utf-8")
    theory_text = THEORY_LAWS_DOC.read_text(encoding="utf-8")
    learnings_text = THEORY_LEARNINGS_DOC.read_text(encoding="utf-8")
    stub_headings = _github_heading_slugs(stub_text)
    registry = laws_registry.load_laws(ROOT)
    assert registry is not None

    for law in registry["laws"]:
        assert law["doc_anchor"] in stub_headings, f"missing anchor {law['doc_anchor']}"
        for sub in law["sub_laws"]:
            assert sub["doc_anchor"] in stub_headings, f"missing sub-law anchor {sub['doc_anchor']}"

    # Verify every relative link and internal anchor across all three canonical theory docs resolves cleanly
    link_re = re.compile(r"!?\[(?:[^\]\[]|\[[^\]]*\])*\]\(([^)\s]+)\)")
    anchor_cache: dict[Path, set[str]] = {
        FOUR_LAWS_DOC.resolve(): stub_headings,
        THEORY_LAWS_DOC.resolve(): _github_heading_slugs(theory_text),
        THEORY_LEARNINGS_DOC.resolve(): _github_heading_slugs(learnings_text),
    }
    broken: list[str] = []
    for doc_path, text in (
        (FOUR_LAWS_DOC, stub_text),
        (THEORY_LAWS_DOC, theory_text),
        (THEORY_LEARNINGS_DOC, learnings_text),
    ):
        stripped = re.sub(r"```.*?```", "", text, flags=re.S)
        for target in link_re.findall(stripped):
            if re.match(r"^[a-z]+:", target):
                continue
            file_part, _, anchor = target.partition("#")
            dest = (doc_path.parent / file_part).resolve() if file_part else doc_path.resolve()
            if not dest.exists():
                broken.append(f"{doc_path.name}: {target}")
                continue
            if anchor and dest.suffix == ".md" and not re.fullmatch(r"L\d+(?:-L\d+)?", anchor):
                if dest not in anchor_cache:
                    anchor_cache[dest] = _github_heading_slugs(dest.read_text(encoding="utf-8"))
                if anchor not in anchor_cache[dest]:
                    broken.append(f"{doc_path.name}: {target} (missing anchor #{anchor})")
    assert not broken, f"Broken links/anchors in canonical theory docs: {broken}"

    # Verify P9 receipt-integrity link auditor passes cleanly across canonical theory docs + ledger
    audit = audit_four_laws_links(ROOT)
    assert audit["broken_links"] == []
    assert audit["missing_readouts"] == []

    # Verify refactored theory domains & preserved mathematical identities in docs/theory-laws.md
    for semantic_id in (
        "gauge-invariance",
        "plug-in-bias",
        "empirical-generalization",
        "representational-chart",
        "potential-force",
        "identifiability",
        "pullback-geometry",
        "temporal-filtering",
        "symplectic-game",
        "energy-action",
    ):
        assert semantic_id in theory_text
    assert "### Law 5 — Finite-Action Physical Work Efficiency" in stub_text
    assert "### Law 3 — Observation, Metric & Fiber Identifiability" in stub_text
    assert "U_1" in theory_text and "U_2" in theory_text
    assert r"\rho_{\text{atom}}" in theory_text
    assert r"s_{\text{data}}" in theory_text
    assert "Cross-Operator" in theory_text and "pathology-witnessed" in theory_text.lower()
    assert r"\Delta y_i" in theory_text and "shock-triggered" in theory_text.lower()
    assert "overarching variational" in theory_text.lower()
    assert r"W_2^2(M_1 \odot X, M_2 \odot Y) = 0" in theory_text
    assert r"X^\star = p\,\mathbb{E}[Y]" in theory_text
    assert "Law 4.6" not in theory_text and "Law 4.7" not in theory_text and "Law 4.8" not in theory_text
    assert r"n_{\text{in,eff}}" in theory_text and "algebraically contradictory" in theory_text.lower()
    assert r"\frac{1 - \beta_1}{\sqrt{1 - \beta_2}}" in theory_text
    assert r"\frac{1 + \beta_1}{(1 - \beta_1)^2}" in theory_text
    assert "closed-loop two-player" in theory_text.lower()
    assert "17 non-overlapping sub-laws (`3 + 4 + 4 + 4 + 2`)" in theory_text
    assert "law2_gen" in theory_text and "Theorem C.1" in theory_text
    assert "Theorem 2.4A" in theory_text and "Theorem 2.4B" in theory_text
    assert r"\delta_{\text{bump}}" in theory_text and r"\Delta D_{\max}^{\text{coord}}" in theory_text
    assert r"N_x\mathcal{M}" in theory_text and r"V_\perp" in theory_text
    assert r"D_a(x) = a(\lVert x \rVert_2^2 - R^2)" in theory_text
    assert "parallel direct data-space transport" in theory_text.lower()
    assert "prospective" in theory_text.lower() and "untouched task" in theory_text.lower()

    # Verify empirical postmortems, dimension cutoffs & companion links migrated cleanly to docs/theory-learnings.md
    assert "dim > 1024" in learnings_text and "dim > 16" in learnings_text
    assert "../reports/axiom/axiom-v4-failure-analysis.md" in learnings_text
    assert "../reports/me-adam-bn-2026-11-28.md" in learnings_text

    # Strict full-file implementation independence guard on docs/theory-laws.md
    forbidden_theory_re = re.compile(
        r"(?:\b(?:ME-Adam|UnifiedV12Optimizer|AxiomPriorRegularizer|AxiomOptimizer|"
        r"log2_damp|MoGParticlePrior|HighDRMSNormCritic|_ME_UP_CLAMP|"
        r"unified-v\d+|axiom-v\d+|bcap-pure|rhbi-v\d+|empf-v\d+|rgdt-v\d+|"
        r"law4-energy-v\d+|NashV3|readout-[0-9a-f]+)\b|\.py:\d+)"
    )
    violations: list[str] = []
    for lineno, line in enumerate(theory_text.splitlines(), 1):
        match = forbidden_theory_re.search(line)
        if match:
            violations.append(f"L{lineno}: {match.group(0)}")
    assert not violations, f"Concrete recipe/implementation identifiers leaked into docs/theory-laws.md: {violations}"


def test_all_family_docs_and_downstream_loaders_accept_provisional_law5():
    fam_summary = family_documentation.validate_family_documentation(ROOT)
    assert fam_summary["status"] == "valid"
    assert fam_summary["families"] >= 40

    axiom_doc = family_documentation.read_json(AXIOM_FAMILY_DOC)
    assert "law5" in axiom_doc["law_mechanisms"]
    assert axiom_doc["law_mechanisms"]["law5"]["status"] == "partial"
    assert "reports/axiom/axiom-v4-failure-analysis.md" in axiom_doc["sources"]

    # Downstream callers load active schema-v2 law5 + legacy_aliases cleanly
    exp_reg = experiment_docs.load_laws_registry(ROOT)
    exp_law5 = next(law for law in exp_reg["laws"] if law["id"] == "law5")
    assert exp_law5["status"] == "active"
    by_id, parent_of = experiment_docs._law_lookup(exp_reg)
    assert parent_of["law5_step"] == "law5"
    assert parent_of["law5_action"] == "law5"
    assert parent_of["law3_obs"] == "law3"
    assert parent_of["law3_metric"] == "law3"
    assert parent_of["law3_cond_fiber"] == "law3"
    assert parent_of["law3_bigan_inv"] == "law3"
    assert parent_of["law3_fiber"] == "law3"
    # Legacy v1 aliases resolve cleanly to their canonical v2 parents
    assert parent_of["law5a"] == "law3"
    assert parent_of["law5b"] == "law3"
    assert parent_of["law5c"] == "law3"
    assert parent_of["law3b"] == "law3"
    assert "law1a" in by_id and parent_of["law1a"] == "law1"
    assert "law1b" in by_id and parent_of["law1b"] == "law1"

    laws_meta, laws_list = hf_publish._load_laws_registry_payload(
        ROOT, pages_base_url=hf_publish.DEFAULT_PAGES_BASE_URL
    )
    assert laws_meta["source"] == "configs/forge/laws.json"
    assert laws_meta["schema_version"] == 2
    hf_law5 = next(law for law in laws_list if law["id"] == "law5")
    assert hf_law5["status"] == "active"
    assert hf_law5["doc_anchor"] == "law-5--finite-action-physical-work-efficiency"


def test_semantic_math_controls_for_law1a_sketch_bias_and_law5_independent_mask_shrinkage():
    """Numerical controls verifying the exact mathematical identities cited in Law 1A and Law 5."""
    # Control 1 (Law 1A): Single orthonormal sketch vs two-independent-sketch U-statistic at d_z=32, n_dirs=8
    rng = np.random.default_rng(0)
    d_z, n_dirs, v_target = 32, 8, 1.0
    n_trials = 400
    c_grid = np.linspace(0.05, 1.5, 60)

    # Pre-sample paired independent Haar-orthonormal sketches U1, U2 (d_z x n_dirs)
    u1_list, u2_list = [], []
    for _ in range(n_trials):
        q1, _ = np.linalg.qr(rng.standard_normal((d_z, n_dirs)))
        q2, _ = np.linalg.qr(rng.standard_normal((d_z, n_dirs)))
        u1_list.append(q1)
        u2_list.append(q2)

    single_losses = []
    ustat_losses = []
    target_mat = v_target * np.eye(d_z)
    scale = d_z / n_dirs
    for c in c_grid:
        # For isotropic Sigma = c * I, J_G = sqrt(c) * I so hat_Sigma_U = (d_z/n_dirs) * c * U U^T
        s_acc = 0.0
        u_acc = 0.0
        for q1, q2 in zip(u1_list, u2_list):
            sh1 = scale * c * (q1 @ q1.T)
            sh2 = scale * c * (q2 @ q2.T)
            d1 = sh1 - target_mat
            d2 = sh2 - target_mat
            s_acc += float(np.sum(d1 * d1))
            u_acc += float(np.sum(d1 * d2))
        single_losses.append(s_acc / n_trials)
        ustat_losses.append(u_acc / n_trials)

    c_star_single = c_grid[int(np.argmin(single_losses))]
    c_star_ustat = c_grid[int(np.argmin(ustat_losses))]
    assert c_star_single == pytest.approx(n_dirs / d_z * v_target, abs=0.03)
    assert c_star_ustat == pytest.approx(v_target, abs=0.05)

    # Verify exact deterministic identity on isotropic Sigma = c * I:
    # ||hat_Sigma_U - v I||_F^2 = ||Sigma - v I||_F^2 + ((d_z - n_dirs) / n_dirs) * tr(Sigma^2)
    c_test = 0.73
    sh = scale * c_test * (u1_list[0] @ u1_list[0].T)
    lhs = float(np.sum((sh - target_mat) ** 2))
    rhs = d_z * (c_test - v_target) ** 2 + ((d_z - n_dirs) / n_dirs) * (d_z * c_test ** 2)
    assert lhs == pytest.approx(rhs, rel=1e-12, abs=1e-12)

    # Control 2 (Law 5A): Independent-mask expected L2^2 identity & minimizer X* = p * E[Y]
    p = 0.10
    dim = 64
    y_vec = rng.standard_normal(dim)
    x_scales = np.linspace(0.0, 1.2, 49)
    n_mask = 4000
    m1 = (rng.random((n_mask, dim)) < p).astype(np.float64)
    m2 = (rng.random((n_mask, dim)) < p).astype(np.float64)

    emp_costs = []
    exact_costs = []
    for alpha in x_scales:
        x_vec = alpha * y_vec
        emp = float(np.mean(np.sum((m1 * x_vec - m2 * y_vec) ** 2, axis=1)))
        exact = float(p * np.sum((x_vec - p * y_vec) ** 2) + p * (1.0 - p ** 2) * np.sum(y_vec ** 2))
        emp_costs.append(emp)
        exact_costs.append(exact)
    assert np.allclose(emp_costs, exact_costs, rtol=0.05, atol=0.15)
    assert x_scales[int(np.argmin(exact_costs))] == pytest.approx(p, abs=1e-12)
    assert x_scales[int(np.argmin(emp_costs))] == pytest.approx(p, abs=0.03)


def test_semantic_math_controls_for_law4_schur_cohn_width_scaling_and_cold_wakeup():
    """Numerical controls verifying the exact Law 4.1, 4.4, and 4.5 mathematical identities."""
    # Control A (Law 4.5): Exact Schur-Cohn asymptotic shrinkage factor (1 + beta1) / (1 - beta1)^2
    # verified directly via companion-matrix spectral radius of z^2 - (1 + b1 - eta * lam) z + b1 = 0,
    # plus discrete Lyapunov proof that (1 - b1)/(1 + b1) reduces gradient-EMA variance Var(m_t)
    # rather than leading-order stationary iterate variance Var(x_inf).
    def _eta_max_closed(gamma: float, omega: float, b1: float) -> float:
        return (2.0 * gamma * (1.0 + b1) * (1.0 - b1) ** 2) / (
            (gamma ** 2) * (1.0 - b1) ** 2 + (omega ** 2) * (1.0 + b1) ** 2
        )

    def _companion_rho(eta: float, gamma: float, omega: float, b1: float) -> float:
        lam = complex(gamma, omega)
        mat = np.array([[1.0 + b1 - eta * lam, -b1], [1.0, 0.0]], dtype=np.complex128)
        return float(np.max(np.abs(np.linalg.eigvals(mat))))

    gamma = 1.0
    for b1, expected_shrink in [(-0.5, 2.0 / 9.0), (0.5, 6.0), (0.85, 1.85 / (0.15 ** 2)), (0.9, 190.0)]:
        ratios_by_stiffness = {}
        for omega in (10.0, 100.0, 1000.0):
            emax_b1 = _eta_max_closed(gamma, omega, b1)
            emax_0 = _eta_max_closed(gamma, omega, 0.0)
            # Directly verify stability boundary on the 2x2 companion matrix eigenvalues
            assert _companion_rho(0.999 * emax_b1, gamma, omega, b1) < 1.0
            assert _companion_rho(1.001 * emax_b1, gamma, omega, b1) > 1.0
            ratios_by_stiffness[omega] = emax_0 / emax_b1
        # Shrinkage ratio approaches the CONSTANT (1 + b1)/(1 - b1)^2 (NOT growing quadratically in omega/gamma)
        assert ratios_by_stiffness[1000.0] == pytest.approx(expected_shrink, rel=2e-3)
        assert ratios_by_stiffness[1000.0] / ratios_by_stiffness[100.0] == pytest.approx(1.0, rel=1e-2)

    # Exact 2x2 discrete Lyapunov check for EMA Heavy-Ball under additive gradient noise:
    # m_{k+1} = b1 * m_k + (1 - b1) * (gamma * x_k + xi_k), x_{k+1} = x_k - eta * m_{k+1}
    eta_small = 1e-4
    sigma = 1.0
    for b1 in (0.0, 0.5, 0.9):
        a_mat = np.array(
            [[1.0 - eta_small * (1.0 - b1) * gamma, -eta_small * b1], [(1.0 - b1) * gamma, b1]],
            dtype=np.float64,
        )
        b_vec = np.array([-eta_small * (1.0 - b1), (1.0 - b1)], dtype=np.float64)
        q_mat = (sigma ** 2) * np.outer(b_vec, b_vec)
        p_mat = np.linalg.solve(np.eye(4) - np.kron(a_mat, a_mat), q_mat.reshape(-1)).reshape(2, 2)
        var_x, var_m = float(p_mat[0, 0]), float(p_mat[1, 1])
        assert var_m == pytest.approx((1.0 - b1) / (1.0 + b1) * sigma ** 2, rel=1e-3)
        assert var_x == pytest.approx(eta_small * sigma ** 2 / (2.0 * gamma), rel=1e-3)

    # Control B (Law 4.1): Width-scaling ||Delta h||_RMS invariance vs 1D bias scaling & stride-adjusted fan-in
    rng = np.random.default_rng(0)
    eta0 = 1e-2
    widths = [64, 256, 1024, 4096]
    batch = 64

    # 1) 1D bias functional impact ||Delta h||_RMS = eta_1d is strictly independent of numel C
    bias_impacts = []
    for c_dim in [1, 3, 64, 256, 1024, 4096]:
        u_b = rng.choice([-1.0, 1.0], size=(c_dim,))
        delta_b = eta0 * u_b
        # Broadcast across batch: h -> h + delta_b
        dh_rms = float(np.sqrt(np.mean(np.broadcast_to(delta_b, (batch, c_dim)) ** 2)))
        bias_impacts.append(dh_rms)
    assert all(val == pytest.approx(eta0, rel=1e-12) for val in bias_impacts)
    # Scaling 1D params by 1/sqrt(numel) spuriously overdrives C=1 by sqrt(4096)=64x relative to C=4096
    assert (eta0 / np.sqrt(1.0)) / (eta0 / np.sqrt(4096.0)) == pytest.approx(64.0, rel=1e-12)

    # 2) Matrix width scaling: uncorrelated step needs eta_W = eta0 / sqrt(W), aligned step needs eta_W ~ 1/W
    dh_uncorr_inv = []
    dh_aligned_inv = []
    required_ratio_uncorr = []
    required_ratio_aligned = []
    for w in widths:
        h_in = rng.standard_normal((batch, w))
        # Uncorrelated Rademacher step U_W (||U_W||_RMS = 1)
        u_uncorr = rng.choice([-1.0, 1.0], size=(w, w))
        dh_raw_uncorr = float(np.sqrt(np.mean((h_in @ u_uncorr.T) ** 2)))
        eta_w_uncorr = eta0 / np.sqrt(float(w))
        dh_uncorr_inv.append(eta_w_uncorr * dh_raw_uncorr)
        required_ratio_uncorr.append(eta0 / eta_w_uncorr)

        # Activation-aligned step from rank-1 outer product grad g = d_out^T h_in / B
        d_out = rng.standard_normal((batch, w))
        grad_w = (d_out.T @ h_in) / float(batch)
        u_aligned = np.sign(grad_w)
        # On a fresh sample aligned with the dominant gradient direction, sign(grad) sums coherently across W
        # Use batch-averaged outer-product response || (u_aligned @ h_in.T) ||_RMS
        dh_raw_aligned = float(np.sqrt(np.mean((h_in @ u_aligned.T) ** 2)))
        # Verify aligned response scales linearly with W (much larger than sqrt(W))
        # Using a single aligned backprop mode (batch=1) gives exact E[|h|]*W = sqrt(2/pi)*W
        h_single = rng.standard_normal((1, w))
        d_single = rng.choice([-1.0, 1.0], size=(1, w))
        u_single = np.sign(d_single.T @ h_single)
        dh_single_aligned = float(np.sqrt(np.mean((h_single @ u_single.T) ** 2)))
        eta_w_aligned = eta0 / (np.sqrt(2.0 / np.pi) * float(w))
        dh_aligned_inv.append(eta_w_aligned * dh_single_aligned)
        required_ratio_aligned.append(eta0 / eta_w_aligned)
        assert dh_raw_aligned > 0.0

    # Width-invariant ||Delta h||_RMS stays tightly within a 2x band across W in {64..4096}
    assert max(dh_uncorr_inv) / min(dh_uncorr_inv) < 1.3
    assert max(dh_aligned_inv) / min(dh_aligned_inv) < 1.3
    # Algebraic contradiction with fixed rms(delta_1d) <= 2.5 * rms(delta_conv):
    # At W=4096, holding ||Delta h||_RMS invariant forces eta_1d / eta_mat to grow 8x (uncorr, 64x abs)
    # to 64x (aligned, ~3268x-4096x abs) relative to W=64!
    assert required_ratio_uncorr[-1] == pytest.approx(64.0, rel=1e-12)
    assert required_ratio_uncorr[-1] / required_ratio_uncorr[0] == pytest.approx(8.0, rel=1e-12)
    assert required_ratio_aligned[-1] / required_ratio_aligned[0] == pytest.approx(64.0, rel=1e-12)
    assert required_ratio_uncorr[-1] > 2.5 and required_ratio_aligned[-1] > 2.5

    # 3) Strided ConvTranspose2d effective fan-in accounts for stride: C_in * (k/s)^2, not C_in * k^2
    # For kernel=4, stride=2, each output pixel receives exactly (4/2)*(4/2) = 4 kernel taps per input channel
    k_size, stride = 4, 2
    n_in_spatial = 8
    c_in, c_out = 16, 16
    x_in = rng.standard_normal((c_in, n_in_spatial, n_in_spatial))
    w_tconv = rng.choice([-1.0, 1.0], size=(c_in, c_out, k_size, k_size))
    out_sp = n_in_spatial * stride + (k_size - stride)
    y_out = np.zeros((c_out, out_sp, out_sp), dtype=np.float64)
    for iy in range(n_in_spatial):
        for ix in range(n_in_spatial):
            oy, ox = iy * stride, ix * stride
            # Accumulate outer product over channels: (c_out, k, k)
            y_out[:, oy : oy + k_size, ox : ox + k_size] += np.tensordot(
                x_in[:, iy, ix], w_tconv, axes=([0], [0])
            )
    # Interior output pixels (away from border padding) sum exactly C_in * (k/s)^2 = 16 * 4 = 64 terms
    interior = y_out[:, k_size:-k_size, k_size:-k_size]
    emp_rms = float(np.sqrt(np.mean(interior ** 2)))
    eff_fan_in = c_in * (k_size // stride) * (k_size // stride)
    naive_fan_in = c_in * k_size * k_size
    assert emp_rms == pytest.approx(np.sqrt(float(eff_fan_in)), rel=0.15)
    assert abs(emp_rms - np.sqrt(float(eff_fan_in))) < abs(emp_rms - np.sqrt(float(naive_fan_in)))

    # Control C (Law 4.4): Cold-coordinate transient amplification (1/sqrt(1-beta2) vs unbiased/isotropic init)
    beta2 = 0.999
    dim = 64

    for b1 in (0.0, 0.5):
        # Case 1: Unguarded step-1 init v_1 = g_1^2, m_1 = g_1; coordinate 0 silent at step 1, wakes at step 2
        g1 = np.ones(dim, dtype=np.float64)
        g1[0] = 0.0
        g2 = np.ones(dim, dtype=np.float64)
        m_u = g1.copy()
        v_u = g1 ** 2
        m_u = b1 * m_u + (1.0 - b1) * g2
        v_u = beta2 * v_u + (1.0 - beta2) * (g2 ** 2)
        step_v1_init = abs(m_u[0]) / np.sqrt(v_u[0])
        assert step_v1_init == pytest.approx((1.0 - b1) / np.sqrt(1.0 - beta2), rel=1e-12)
        if b1 == 0.0:
            assert step_v1_init == pytest.approx(31.6227766, rel=1e-5)
        else:
            assert step_v1_init == pytest.approx(15.8113883, rel=1e-5)

        # Case 2: Standard Adam bias correction protects early wakeup (t=2) but STILL spikes at late wakeup (t=5000)
        for t_wake, expected_early_bound in [(2, True), (5000, False)]:
            # Coordinate 0 is 0 for steps 1..t_wake-1 and 1.0 at step t_wake
            m_t = (1.0 - b1) * 1.0
            v_t = (1.0 - beta2) * 1.0
            m_hat = m_t / (1.0 - b1 ** t_wake) if b1 > 0.0 else m_t
            v_hat = v_t / (1.0 - beta2 ** t_wake)
            adam_wakeup = abs(m_hat) / np.sqrt(v_hat)
            if expected_early_bound:
                assert adam_wakeup <= 1.5
            else:
                expected_late = ((1.0 - b1) / (1.0 - b1 ** t_wake) if b1 > 0 else 1.0) * np.sqrt(
                    (1.0 - beta2 ** t_wake) / (1.0 - beta2)
                )
                assert adam_wakeup == pytest.approx(expected_late, rel=1e-12)
                assert adam_wakeup > (15.0 if b1 == 0.5 else 31.0)

        # Case 3: Isotropic init v_0 = 1 (early wakeup) & homogeneous isotropic floor v_eff = max(v_t, 0.25 * mean(v_t))
        # (bounds BOTH early t=2 and late t=5000 wakeups AND preserves exact degree-0 scale homogeneity)
        v_iso = np.ones(dim, dtype=np.float64)
        v_iso = beta2 * v_iso + (1.0 - beta2) * (g1 ** 2)
        v_iso = beta2 * v_iso + (1.0 - beta2) * (g2 ** 2)
        m_iso = b1 * ((1.0 - b1) * g1) + (1.0 - b1) * g2
        assert abs(m_iso[0]) / np.sqrt(v_iso[0]) <= 1.05

        steps_by_scale = {}
        for scale in (1e-12, 1.0, 1e12):
            # After t=5000 steps with active coords at `scale` and coord 0 waking at step 5000 with `scale`:
            v_active = (1.0 - beta2 ** 5000) * (scale ** 2)
            v_cold = (1.0 - beta2) * (scale ** 2)
            v_vec = np.full(dim, v_active, dtype=np.float64)
            v_vec[0] = v_cold
            v_floor = np.maximum(v_vec, 0.25 * float(np.mean(v_vec)))
            m_cold = (1.0 - b1) * scale
            steps_by_scale[scale] = abs(m_cold) / np.sqrt(v_floor[0])
        assert steps_by_scale[1.0] <= 2.05
        assert steps_by_scale[1e-12] == pytest.approx(steps_by_scale[1.0], rel=1e-12)
        assert steps_by_scale[1e12] == pytest.approx(steps_by_scale[1.0], rel=1e-12)

    # Case 4: Pre-beta2 upward log-scale clamp (+0.25 bits before beta2=0.999) stalls 2x ramp for >3,300 steps
    d_eff = 0.25
    v_scale = beta2 * (2.0 ** (-2.0 * d_eff)) + (1.0 - beta2) * 1.0
    delta_bits_per_step = d_eff + 0.5 * np.log2(v_scale)
    assert delta_bits_per_step == pytest.approx(0.0002989, rel=1e-2)
    assert 1.0 / delta_bits_per_step > 3300.0


def test_semantic_math_controls_for_law2_gen_peak_blindness_and_lipschitz_slack():
    """Numerical controls verifying Principle C (Theorem C.1) and Law 2.4 (Theorems 2.4A & 2.4B)."""
    rng = np.random.default_rng(0)

    # Control 1 (Theorem C.1): Affine invariance of r_v vs logit-scale compression bypass
    d_train = np.array([0.883, 0.910, 0.855, 0.884])
    d_test = np.array([-0.717, -0.690, -0.745, -0.716])
    d_fake = np.array([-1.715, -1.700, -1.730, -1.715])

    def _r_v(tr: np.ndarray, te: np.ndarray, fk: np.ndarray) -> float:
        return float((np.mean(tr) - np.mean(te)) / (np.mean(tr) - np.mean(fk)))

    rv_base = _r_v(d_train, d_test, d_fake)
    assert rv_base == pytest.approx((0.883 - (-0.717)) / (0.883 - (-1.715)), rel=1e-4)
    # Compressing logit scale by 1e-3 and shifting by +5.0 shrinks raw gap 1000x yet leaves r_v identical
    eps, shift = 1e-3, 5.0
    gap_base = float(np.mean(d_train) - np.mean(d_test))
    gap_comp = float(np.mean(eps * d_train + shift) - np.mean(eps * d_test + shift))
    assert gap_comp == pytest.approx(eps * gap_base, rel=1e-12)
    assert _r_v(eps * d_train + shift, eps * d_test + shift, eps * d_fake + shift) == pytest.approx(
        rv_base, rel=1e-12
    )
    # At exact population optimum P_G = P_Y with memorizing D (d_test == d_fake), r_v = 1.0;
    # on genuinely discrete atomic support (P_Y = P_hat_N => d_test == d_train), r_v = 0.0.
    assert _r_v(d_train, d_fake, d_fake) == pytest.approx(1.0, rel=1e-12)
    assert _r_v(d_train, d_train, d_fake) == pytest.approx(0.0, abs=1e-12)

    # Control 2 (Theorem 2.4A): Endpoint-only gradient penalty peak blindness vs off-atom flank & bump drop
    d_dim, n_atoms = 16, 24
    # Place well-separated atoms on a large sphere so Delta_NN >> sigma_b
    centers = rng.standard_normal((n_atoms, d_dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    centers *= 10.0  # pairwise spacing ~ 10 * sqrt(2) ~ 14.1
    diffs = centers[:, None, :] - centers[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    np.fill_diagonal(dists, np.inf)
    delta_nn = float(np.min(dists))
    assert delta_nn > 8.0

    amp, bias, sigma_b = 2.5, 1.0, 0.4

    def _d_mem(x: np.ndarray) -> np.ndarray:
        sq = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        return -bias + amp * np.sum(np.exp(-sq / (2.0 * sigma_b ** 2)), axis=-1)

    def _grad_d_mem(x: np.ndarray) -> np.ndarray:
        delta = x[:, None, :] - centers[None, :, :]
        sq = np.sum(delta ** 2, axis=-1, keepdims=True)
        weights = -amp / (sigma_b ** 2) * np.exp(-sq / (2.0 * sigma_b ** 2))
        return np.sum(weights * delta, axis=1)

    # At training endpoints x_k: logit is -b + A, gradient norm vanishes (< 1e-12)!
    val_train = _d_mem(centers)
    grad_train_norms = np.linalg.norm(_grad_d_mem(centers), axis=-1)
    assert np.allclose(val_train, -bias + amp, atol=1e-12)
    assert float(np.max(grad_train_norms)) < 1e-12

    # At distant held-out/fake samples: logit is -b (memorization gap = A), gradient norm also vanishes!
    x_far = rng.standard_normal((64, d_dim)) * 10.0
    # Ensure at least 6*sigma_b away from all atoms
    far_mask = np.min(np.linalg.norm(x_far[:, None, :] - centers[None, :, :], axis=-1), axis=-1) > 4.0
    x_far = x_far[far_mask]
    assert len(x_far) >= 16
    assert np.allclose(_d_mem(x_far), -bias, atol=1e-8)
    assert float(np.max(np.linalg.norm(_grad_d_mem(x_far), axis=-1))) < 1e-8

    # Symmetric perturbation bump drop at x_k equals exact A * (1 - exp(-sigma^2 / (2 * sigma_b^2)))
    u = rng.standard_normal((n_atoms, d_dim))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    sigma_probe = 0.2
    bump_drop = _d_mem(centers) - 0.5 * (_d_mem(centers + sigma_probe * u) + _d_mem(centers - sigma_probe * u))
    expected_drop = amp * (1.0 - np.exp(-(sigma_probe ** 2) / (2.0 * sigma_b ** 2)))
    assert np.allclose(bump_drop, expected_drop, rtol=1e-10, atol=1e-12)

    # Off-atom flank slope peaks at r = sigma_b with exact magnitude A / (sqrt(e) * sigma_b)
    x_flank = centers + sigma_b * u
    flank_norms = np.linalg.norm(_grad_d_mem(x_flank), axis=-1)
    expected_peak_slope = amp / (np.sqrt(np.e) * sigma_b)
    assert np.allclose(flank_norms, expected_peak_slope, rtol=1e-10, atol=1e-12)
    assert expected_peak_slope > 3.5

    # Control 3 (Theorem 2.4B): High-D per-coordinate (raw) vs full-vector whitened Lipschitz slack
    # Embed identical d_int=4 continuous latent distribution isometrically into R^d with sigma_coord=1.0
    d_int, n_tr, n_te = 4, 128, 512
    z_tr = rng.standard_normal((n_tr, d_int))
    z_te = rng.standard_normal((n_te, d_int))
    kappa = 1.0
    coord_margins = {}
    full_margins = {}
    for d_amb in (16, 256, 3072):
        # Construct orthonormal d_int columns scaled so E[||X||^2] = d_amb * sigma_coord^2 = d_amb (sigma_coord=1)
        q_mat, _ = np.linalg.qr(rng.standard_normal((d_amb, d_int)))
        scale_embed = np.sqrt(float(d_amb) / float(d_int))
        x_tr = (z_tr @ q_mat.T) * scale_embed
        x_te = (z_te @ q_mat.T) * scale_embed
        # Verify E[||X||^2 / d_amb] ~ 1.0 (sigma_coord ~ 1.0) and R_data ~ sqrt(d_amb)
        sigma_coord_emp = float(np.sqrt(np.mean(np.sum(x_tr ** 2, axis=-1)) / d_amb))
        r_data_emp = float(np.sqrt(np.mean(np.sum(x_tr ** 2, axis=-1))))
        assert r_data_emp == pytest.approx(np.sqrt(d_amb) * sigma_coord_emp, rel=1e-12)

        # Globally L-Lipschitz nearest-atom critic D_L(x) = -L * min_i ||x - x_i||_2 (D_L(x_tr) == 0)
        nn_dists_te = np.min(np.linalg.norm(x_te[:, None, :] - x_tr[None, :, :], axis=-1), axis=-1)
        l_coord = kappa / sigma_coord_emp
        l_full = kappa / r_data_emp
        coord_margins[d_amb] = float(np.mean(l_coord * nn_dists_te))
        full_margins[d_amb] = float(np.mean(l_full * nn_dists_te))

    # Per-coordinate slope bound grows exactly as sqrt(d_amb) (~13.856x from d=16 to d=3072)
    assert coord_margins[256] / coord_margins[16] == pytest.approx(np.sqrt(256.0 / 16.0), rel=1e-12)
    assert coord_margins[3072] / coord_margins[16] == pytest.approx(np.sqrt(3072.0 / 16.0), rel=1e-12)
    # Full-vector whitened slope bound is strictly invariant to ambient dimension d_amb!
    assert full_margins[256] == pytest.approx(full_margins[16], rel=1e-12)
    assert full_margins[3072] == pytest.approx(full_margins[16], rel=1e-12)
