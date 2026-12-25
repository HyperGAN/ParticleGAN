"""Paper-watch study: Chamfer disentangled fidelity/coverage distances.

Source paper: "The Fault in Our Metrics: Revisiting Generative Model
Evaluation with Chamfer Distance" (Vashist et al., arXiv:2611.40442,
Nov 2026; abstract, Sections 1-6 and Tables 1/3/4/5 read before
building).

The paper argues that the KNN-ball family of disentangled metrics
(Precision/Recall, Naeem Density/Coverage) is unreliable because it
estimates each distribution's support as a union of isotropic balls
with within-set kNN radii and then applies a *binary membership test*:
off-manifold samples inside some oversized ball count as valid, and
the scores saturate. Its replacement is the one-sided Chamfer
distance (Eq. 1): for each point of one set, the mean distance to its
K nearest neighbours in the other set, averaged over the set. Read
generated->real it is Chamfer-Fidelity; read real->generated it is
Chamfer-Coverage. No support estimate, no membership test; both are
distances (lower is better). The paper evaluates in DINOv2/Inception
feature space; this toy library works in raw 2D data space (identity
features), which is the regime our harness actually asserts in.

Claims under test (the paper's, at toy scale):
  (i)   The two-pentagons counterexample (paper Fig. 3 / Table 1):
        two 5-fold-symmetric sets with identical mean and covariance
        but disjoint supports score Precision = Recall = Coverage =
        1.00 under ball metrics, while Chamfer is clearly nonzero.
  (ii)  Distortion response (paper Sec. 3.1 / Sec. 5, Table 2):
        Chamfer-Fidelity increases monotonically as the candidate set
        is progressively corrupted by Gaussian noise. (The paper's
        stronger claim -- that ball metrics *stagnate* under the same
        corruption -- is an image-feature-space phenomenon; in raw
        2D, precision does fall, so stagnation is reported, not
        asserted, here.)
  (iii) Sampling-density response (paper Sec. 5, Table 3): with an
        oracle candidate (independent draws of the real distribution),
        Chamfer-Coverage keeps decreasing as the candidate set grows,
        after binary coverage has saturated at ~1.
  (iv)  Within-mode contraction -- the watch's open thread: shrinking
        each mode's spread by a factor alpha leaves every mode
        populated. The fidelity-side ball metric (precision) is
        blind to it -- contracted samples sit even closer to real
        points -- and binary coverage conflates it with mode loss
        (it collapses although no mode was dropped). Chamfer reads
        it on the correct axis: Chamfer-Coverage rises monotonically
        and steeply as the real tails lose their nearby generated
        points, while Chamfer-Fidelity stays flat-to-better.

Controls are the incumbent ball metrics: Naeem coverage and
Kynkaeaenniemi precision, both with raw kNN radii at k=5 (local
implementations, as in the CADMA study, branch
paper-watch/cadma-metrics). rho_g is not a control here: the CADMA
study already showed it is a same-distribution discrepancy, blind to
exactly the geometry these constructions vary.

Honest scope, stated up front: Chamfer is a distance-to-support
average and is *blind to multiplicity* -- duplicating generated
points changes neither direction (verified in the unit checks).
Capacity/concentration-by-duplication is CADMA's axis, not this
paper's; no claim is made for it here.

The final section applies both metrics to real toy-GAN runs (CADMA
study pattern: 8 Gaussians on a ring, plain MLP GAN, short budget):
a covered run trained on all 8 modes and a collapsed run trained on
2 of 8. The disentanglement claim under test: the collapsed run's
deficit reads on the Chamfer-Coverage axis while its
Chamfer-Fidelity stays near the covered run's (its samples are
on-manifold, just missing six modes) -- the separation a single
symmetric score cannot express.

Run directly (`python tests/test_chamfer_metrics.py`) to print the
full study tables without the assertions. Toy-GAN training runs on
CPU here; development runs used the pop-os GPU box and agreed.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lib.toy_metrics import chamfer_scores  # noqa: E402
from lib.toy_models import SimpleMLPDiscriminator, SimpleMLPGenerator  # noqa: E402

# =========================
# Controls (local equivalents of the incumbent ball metrics)
# =========================


def _knn_radii(a, k):
    d = torch.cdist(a, a)
    return d.kthvalue(k + 1, dim=1).values  # +1 skips self-distance


def naeem_coverage(real, fake, k=5):
    """Naeem et al. (2020) coverage with raw kNN radii."""
    a = torch.as_tensor(real, dtype=torch.float64)
    b = torch.as_tensor(fake, dtype=torch.float64)
    radius = _knn_radii(a, k)
    nearest_fake = torch.cdist(a, b).min(dim=1).values
    return float((nearest_fake <= radius).to(torch.float64).mean())


def ball_precision(real, fake, k=5):
    """Kynkaeaenniemi et al. precision: fraction of fake samples inside
    the real set's kNN-ball support estimate. A fake point counts iff
    it lies within the ball of its *nearest* real point (that point's
    own kNN radius)."""
    a = torch.as_tensor(real, dtype=torch.float64)
    b = torch.as_tensor(fake, dtype=torch.float64)
    radius = _knn_radii(a, k)
    nearest_dist, nearest_idx = torch.cdist(b, a).min(dim=1)
    return float((nearest_dist <= radius[nearest_idx]).to(torch.float64).mean())


# =========================
# Constructions: 7-mode Gaussian mixture (CADMA-study geometry)
# =========================

N_MODES = 7
MODE_RADIUS = 3.0
MODE_STD = 0.35
N_SAMPLES = 1400
K_MAIN = 5
SEEDS = (0, 1, 2)

_CENTERS = np.stack(
    [
        MODE_RADIUS * np.cos(np.arange(N_MODES) * 2 * np.pi / N_MODES),
        MODE_RADIUS * np.sin(np.arange(N_MODES) * 2 * np.pi / N_MODES),
    ],
    axis=1,
)


def _sample_counts(rng, counts):
    parts = [
        _CENTERS[i] + MODE_STD * rng.standard_normal((c, 2))
        for i, c in enumerate(counts)
        if c > 0
    ]
    x = np.concatenate(parts)
    rng.shuffle(x)
    return x


def _real_set(rng):
    return _sample_counts(rng, [N_SAMPLES // N_MODES] * N_MODES)


def _distortion(rng, sigma):
    return _real_set(rng) + sigma * rng.standard_normal((N_SAMPLES, 2))


def _contraction(rng, alpha):
    counts = [N_SAMPLES // N_MODES] * N_MODES
    parts = [
        _CENTERS[i] + alpha * MODE_STD * rng.standard_normal((c, 2))
        for i, c in enumerate(counts)
    ]
    x = np.concatenate(parts)
    rng.shuffle(x)
    return x


def _eval_pair(real, fake):
    cs = chamfer_scores(real, fake, K=1)
    return {
        **cs,
        "cov_raw": naeem_coverage(real, fake, k=K_MAIN),
        "prec_raw": ball_precision(real, fake, k=K_MAIN),
    }


def run_constructions(seeds=SEEDS):
    """Seed-mean metric values per stage for every construction."""
    out = {}

    rows = []
    for sigma in (0.0, 0.1, 0.2, 0.4, 0.8):
        acc = []
        for seed in seeds:
            real = _real_set(np.random.default_rng(1000 + seed))
            fake = _distortion(np.random.default_rng(5000 + seed), sigma)
            acc.append(_eval_pair(real, fake))
        rows.append(
            {"stage": sigma, **{k: float(np.mean([a[k] for a in acc])) for k in acc[0]}}
        )
    out["distortion"] = rows

    rows = []
    for alpha in (1.0, 0.6, 0.35, 0.15):
        acc = []
        for seed in seeds:
            real = _real_set(np.random.default_rng(1000 + seed))
            fake = _contraction(np.random.default_rng(5000 + seed), alpha)
            acc.append(_eval_pair(real, fake))
        rows.append(
            {"stage": alpha, **{k: float(np.mean([a[k] for a in acc])) for k in acc[0]}}
        )
    out["contraction"] = rows

    rows = []
    for m in (175, 350, 700, 1400, 5600):
        acc = []
        for seed in seeds:
            real = _real_set(np.random.default_rng(1000 + seed))
            rng = np.random.default_rng(5000 + seed)
            counts = [m // N_MODES] * N_MODES
            counts[-1] += m - sum(counts)
            fake = _sample_counts(rng, counts)
            acc.append(_eval_pair(real, fake))
        rows.append(
            {"stage": m, **{k: float(np.mean([a[k] for a in acc])) for k in acc[0]}}
        )
    out["density"] = rows

    return out


# =========================
# Metric unit checks
# =========================


def test_chamfer_identity_and_disjoint():
    rng = np.random.default_rng(0)
    real = rng.standard_normal((300, 2))
    same = chamfer_scores(real, real.copy(), K=1)
    # Exact copy: every point self-matches at distance 0.
    assert same["chamfer_fidelity"] == 0.0
    assert same["chamfer_coverage"] == 0.0

    fake = rng.standard_normal((300, 2)) + np.array([30.0, 0.0])
    cs = chamfer_scores(real, fake, K=1)
    assert cs["chamfer_fidelity"] > 25.0
    assert cs["chamfer_coverage"] > 25.0


def test_chamfer_multiplicity_blindness():
    # Stated scope limit: duplicating the generated set changes
    # neither direction -- Chamfer prices distance-to-support, not
    # capacity. (CADMA's matching is the metric that sees this axis.)
    rng = np.random.default_rng(1)
    real = _real_set(np.random.default_rng(1000))
    fake = _real_set(np.random.default_rng(5000))
    base = chamfer_scores(real, fake, K=1)
    dup = chamfer_scores(real, np.concatenate([fake, fake, fake]), K=1)
    assert abs(dup["chamfer_fidelity"] - base["chamfer_fidelity"]) < 1e-12
    assert abs(dup["chamfer_coverage"] - base["chamfer_coverage"]) < 1e-12


# =========================
# The two-pentagons counterexample (paper Fig. 3 / Table 1)
# =========================

PENTA_RADIUS = 2.0
PENTA_JITTER = 0.05


def _pentagon(rng, rotation):
    """The paper's Fig. 3 construction: the sample sets ARE the five
    vertices (one point per vertex, small jitter). The within-set kNN
    radius at k=1 is then the chord length 2*R*sin(pi/5) = 2.35,
    while a rotated vertex sits only 2*R*sin(pi/10) = 1.24 from the
    nearest vertex of the other set -- inside every ball, yet far
    from every point. (Densely sampling blobs around the vertices
    shrinks the kNN radii to blob scale and destroys the example;
    the paper's sets are the vertices themselves.)"""
    ang = rotation + np.arange(5) * 2 * np.pi / 5
    centers = np.stack(
        [PENTA_RADIUS * np.cos(ang), PENTA_RADIUS * np.sin(ang)], axis=1
    )
    return centers + PENTA_JITTER * rng.standard_normal((5, 2))


def _pentagon_pair(real, fake):
    cs = chamfer_scores(real, fake, K=1)
    return {
        **cs,
        "cov_raw": naeem_coverage(real, fake, k=1),
        "prec_raw": ball_precision(real, fake, k=1),
    }


@pytest.fixture(scope="module")
def pentagon():
    acc = []
    for seed in SEEDS:
        real = _pentagon(np.random.default_rng(1000 + seed), 0.0)
        fake = _pentagon(np.random.default_rng(5000 + seed), np.pi / 5)
        base = _pentagon(np.random.default_rng(7000 + seed), 0.0)
        acc.append(
            {
                "rot": _pentagon_pair(real, fake),
                "base_cov": chamfer_scores(real, base, K=1)["chamfer_coverage"],
                "base_fid": chamfer_scores(real, base, K=1)["chamfer_fidelity"],
            }
        )
    return {
        "rot": {
            k: float(np.mean([a["rot"][k] for a in acc])) for k in acc[0]["rot"]
        },
        "base_cov": float(np.mean([a["base_cov"] for a in acc])),
        "base_fid": float(np.mean([a["base_fid"] for a in acc])),
    }


def test_pentagon_counterexample(pentagon):
    rot = pentagon["rot"]
    # The ball metrics call the two distinct distributions identical:
    # coverage and precision are perfect (paper Table 1 reports
    # exactly 1.00 at k=1 for both, and for recall/density too).
    assert rot["cov_raw"] > 0.99
    assert rot["prec_raw"] > 0.99
    # Chamfer does not: both directions sit at the inter-vertex
    # distance 2*R*sin(pi/10) = 1.24, far above the same-distribution
    # baseline set by the jitter scale.
    assert rot["chamfer_coverage"] > 5 * pentagon["base_cov"]
    assert rot["chamfer_fidelity"] > 5 * pentagon["base_fid"]
    assert rot["chamfer_coverage"] > 0.8


# =========================
# The construction study
# =========================


@pytest.fixture(scope="module")
def study():
    return run_constructions()


def test_distortion_response(study):
    rows = study["distortion"]
    fid = [r["chamfer_fidelity"] for r in rows]
    # Paper Sec. 5 / Table 2: Chamfer-Fidelity rises monotonically
    # with the corruption level (seed means).
    assert all(b > a for a, b in zip(fid, fid[1:]))
    assert fid[-1] > 3 * fid[0]


def test_sampling_density_response(study):
    rows = study["density"]
    cov = [r["chamfer_coverage"] for r in rows]
    # Paper Sec. 5 / Table 3: Chamfer-Coverage falls monotonically as
    # the oracle candidate set grows denser...
    assert all(b < a for a, b in zip(cov, cov[1:]))
    # ...and halves again between the two largest sizes, where the
    # binary coverage control has already saturated at 1.0 and can
    # no longer rank the two candidate sets at all.
    assert rows[-1]["cov_raw"] > 0.999
    assert cov[-1] < 0.6 * cov[-2]


def test_contraction_response(study):
    rows = study["contraction"]
    cc = [r["chamfer_coverage"] for r in rows]
    # Within-mode contraction: Chamfer-Coverage rises monotonically
    # as alpha shrinks, by a large factor at alpha = 0.15...
    assert all(b > a for a, b in zip(cc, cc[1:]))
    assert cc[-1] > 4 * cc[0]
    # ...on the correct axis: Chamfer-Fidelity does not degrade (the
    # contracted samples are, if anything, closer to real points)...
    assert rows[-1]["chamfer_fidelity"] < rows[0]["chamfer_fidelity"]
    # ...while the fidelity-side ball metric is simply blind to the
    # contraction: precision never degrades at any stage (it sits at
    # its 0.973 baseline at alpha = 1 and slightly *rises* as the
    # samples contract toward the real points)...
    assert all(r["prec_raw"] >= rows[0]["prec_raw"] - 0.005 for r in rows)
    # ...and binary coverage conflates contraction with mode loss:
    # it collapses below 0.3 although all seven modes remain
    # populated throughout.
    assert rows[-1]["cov_raw"] < 0.3


# =========================
# Real toy-GAN runs: 8 Gaussians on a ring (CADMA-study pattern)
# =========================

RING_MODES = 8
RING_STD = 0.25
Z_DIM = 4
GAN_STEPS = 1200
GAN_BATCH = 256
GAN_SEEDS = (0, 1, 2)


def _ring_centers():
    ang = torch.arange(RING_MODES, dtype=torch.float64) * (2 * math.pi / RING_MODES)
    return torch.stack([2.0 * torch.cos(ang), 2.0 * torch.sin(ang)], dim=1)


def _sample_ring(n, modes, gen):
    centers = _ring_centers()
    pick = torch.randint(0, len(modes), (n,), generator=gen)
    base = centers[list(modes)][pick]
    return (base + RING_STD * torch.randn(n, 2, generator=gen)).float()


def _train_ring_gan(seed, modes):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    g = SimpleMLPGenerator(z_dim=Z_DIM)
    d = SimpleMLPDiscriminator(fourier=2)
    opt_g = torch.optim.Adam(g.parameters(), lr=1e-3, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(d.parameters(), lr=1e-3, betas=(0.5, 0.999))
    for _ in range(GAN_STEPS):
        real = _sample_ring(GAN_BATCH, modes, gen)
        z = torch.randn(GAN_BATCH, Z_DIM, generator=gen)
        fake = g(z)
        d_loss = F.softplus(-d(real)).mean() + F.softplus(d(fake.detach())).mean()
        opt_d.zero_grad()
        d_loss.backward()
        opt_d.step()
        z = torch.randn(GAN_BATCH, Z_DIM, generator=gen)
        g_loss = F.softplus(-d(g(z))).mean()
        opt_g.zero_grad()
        g_loss.backward()
        opt_g.step()
    with torch.no_grad():
        z_eval = torch.randn(
            N_SAMPLES, Z_DIM, generator=torch.Generator().manual_seed(998)
        )
        return g(z_eval).numpy()


@pytest.fixture(scope="module")
def gan_runs():
    real = _sample_ring(
        N_SAMPLES, tuple(range(RING_MODES)), torch.Generator().manual_seed(999)
    ).numpy()
    out = {}
    for tag, modes in (
        ("covered", tuple(range(RING_MODES))),
        ("collapsed", (0, 1)),
    ):
        out[tag] = [
            _eval_pair(real, _train_ring_gan(seed, modes)) for seed in GAN_SEEDS
        ]
    return out


def _mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


def test_gan_disentanglement(gan_runs):
    cov, col = gan_runs["covered"], gan_runs["collapsed"]
    # The collapsed run's deficit reads on the coverage axis...
    assert _mean(col, "chamfer_coverage") > _mean(cov, "chamfer_coverage") + 0.5
    assert _mean(col, "chamfer_coverage") > 2 * _mean(cov, "chamfer_coverage")
    # ...while its fidelity stays in the covered run's range: its
    # samples are on-manifold, just confined to two modes. A single
    # symmetric score cannot express this split.
    assert _mean(col, "chamfer_fidelity") < 1.5 * _mean(cov, "chamfer_fidelity")


if __name__ == "__main__":
    result = run_constructions()
    for name, rows in result.items():
        print(f"== {name} (K=1, N={N_SAMPLES}, seeds={SEEDS}) ==")
        for r in rows:
            print(
                f" stage={r['stage']:>6} ChamF={r['chamfer_fidelity']:.4f} "
                f"ChamC={r['chamfer_coverage']:.4f} CovRaw={r['cov_raw']:.3f} "
                f"PrecRaw={r['prec_raw']:.3f}"
            )
    acc = []
    for seed in SEEDS:
        real = _pentagon(np.random.default_rng(1000 + seed), 0.0)
        fake = _pentagon(np.random.default_rng(5000 + seed), np.pi / 5)
        acc.append(_pentagon_pair(real, fake))
    print("== pentagon (rotated vs real, k=1 balls, seed means) ==")
    for k in acc[0]:
        print(f" {k}={float(np.mean([a[k] for a in acc])):.4f}")
    real = _sample_ring(
        N_SAMPLES, tuple(range(RING_MODES)), torch.Generator().manual_seed(999)
    ).numpy()
    for tag, modes in (
        ("covered", tuple(range(RING_MODES))),
        ("collapsed", (0, 1)),
    ):
        for seed in GAN_SEEDS:
            row = _eval_pair(real, _train_ring_gan(seed, modes))
            print(tag, seed, {k: round(v, 4) for k, v in row.items()})
