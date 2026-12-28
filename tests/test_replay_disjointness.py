"""Regression tests for fail-closed elite vs. hard-negative replay disjointness guards."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.autograd.forward_ad as fwAD
from torch import nn

from particlegan import GANLoss, get_recipe
from particlegan.replay_guards import (
    EliteHardNegativePartition,
    ReplayDisjointnessError,
    assert_disjoint_elite_and_hard_negatives,
    exclude_elites_from_hard_negatives,
    gather_disjoint_elite_and_hard_negatives,
    partition_elites_and_hard_negatives,
)


def _naive_early_round_selection(
    scores: torch.Tensor,
    stalemate_rates: torch.Tensor,
    worst_map_skews: torch.Tensor,
    mean_phase_skews: torch.Tensor,
    *,
    promote_top_frac: float = 0.35,
    hard_neg_bottom_frac: float = 0.35,
) -> tuple[list[int], set[int]]:
    """Reproduce ParticleGanChessBalancer._push_elites_and_hard_negs before difference_update."""
    m = int(scores.shape[0])
    order = torch.argsort(scores, descending=True)
    k_pos = max(1, round(m * promote_top_frac))
    k_neg = max(1, round(m * hard_neg_bottom_frac)) if m >= 2 else 0

    clean_idxs = [
        i
        for i in order.tolist()
        if float(stalemate_rates[i].item()) < 0.25
        and float(worst_map_skews[i].item()) <= 0.10
        and float(mean_phase_skews[i].item()) <= 0.22
    ]
    decisive_idxs = [i for i in order.tolist() if float(stalemate_rates[i].item()) < 0.50]
    if clean_idxs:
        promote_idxs = clean_idxs[:k_pos]
    elif decisive_idxs:
        promote_idxs = decisive_idxs[:k_pos]
    else:
        promote_idxs = order[:k_pos].tolist()

    neg_set = set(order[-k_neg:].tolist()) if k_neg > 0 else set()
    for i in range(m):
        if float(stalemate_rates[i].item()) >= 0.25:
            neg_set.add(i)
        if float(worst_map_skews[i].item()) > 0.12:
            neg_set.add(i)
        if float(mean_phase_skews[i].item()) > 0.28:
            neg_set.add(i)
    return promote_idxs, neg_set


class _ZeroNormHndlCritic(nn.Module):
    """Pure zero-norm dense GELU critic (0 norm layers, 0 SwiGLU)."""

    def __init__(self, in_dim: int, hidden_dim: int = 16) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.nn.functional.gelu(self.fc1(x))).squeeze(-1)


def test_early_round_all_below_threshold_guard_rejects_overlap_and_lists_offenders():
    """Exact reproduction: all candidates fail hard-negative thresholds in Round 0."""
    # All 6 candidates have stalemate >= 0.25 and/or worst_map_skew > 0.12,
    # so clean_idxs is empty and every candidate is flagged by naive hard-negative mining,
    # while the top-2 scores (indices 4 and 1) are promoted as elites.
    scores = torch.tensor([0.12, 0.41, 0.08, 0.25, 0.47, 0.19], dtype=torch.float32)
    stalemate_rates = torch.tensor([0.30, 0.28, 0.45, 0.35, 0.26, 0.40], dtype=torch.float32)
    worst_map_skews = torch.tensor([0.22, 0.18, 0.31, 0.20, 0.15, 0.27], dtype=torch.float32)
    mean_phase_skews = torch.tensor([0.30, 0.29, 0.34, 0.32, 0.29, 0.31], dtype=torch.float32)

    promote_idxs, raw_neg_set = _naive_early_round_selection(
        scores, stalemate_rates, worst_map_skews, mean_phase_skews
    )
    assert promote_idxs == [4, 1]
    assert raw_neg_set == {0, 1, 2, 3, 4, 5}

    # Guard must fail closed with ValueError (ReplayDisjointnessError), listing exact overlap,
    # and must never mutate or silently drop overlapping entries from caller containers.
    promote_snapshot = list(promote_idxs)
    neg_snapshot = set(raw_neg_set)
    with pytest.raises(ValueError) as exc_info:
        assert_disjoint_elite_and_hard_negatives(
            promote_idxs,
            raw_neg_set,
            num_candidates=len(scores),
            context="round-0",
        )

    err = exc_info.value
    assert isinstance(err, ReplayDisjointnessError)
    assert err.overlapping_indices == (1, 4)
    assert "[round-0]" in str(err)
    assert "[1, 4]" in str(err)
    assert promote_idxs == promote_snapshot
    assert raw_neg_set == neg_snapshot


def test_early_round_all_below_threshold_partition_and_exclusion_guarantee_disjointness():
    """Elite-precedence partition resolves all-below-threshold overlap deterministically."""
    scores = torch.tensor([0.12, 0.41, 0.08, 0.25, 0.47, 0.19], dtype=torch.float32)
    stalemate_rates = torch.tensor([0.60, 0.55, 0.70, 0.65, 0.52, 0.80], dtype=torch.float32)
    worst_map_skews = torch.tensor([0.22, 0.18, 0.31, 0.20, 0.15, 0.27], dtype=torch.float32)
    mean_phase_skews = torch.tensor([0.30, 0.29, 0.34, 0.32, 0.29, 0.31], dtype=torch.float32)

    promote_idxs, raw_neg_set = _naive_early_round_selection(
        scores, stalemate_rates, worst_map_skews, mean_phase_skews
    )
    assert promote_idxs == [4, 1]
    assert raw_neg_set == {0, 1, 2, 3, 4, 5}

    # Reference semantics from rtsgame-autobalance: neg_set.difference_update(promote_idxs)
    expected_negs = tuple(sorted(raw_neg_set.difference(promote_idxs)))
    assert expected_negs == (0, 2, 3, 5)

    filtered_negs = exclude_elites_from_hard_negatives(
        promote_idxs, raw_neg_set, num_candidates=len(scores)
    )
    assert filtered_negs == expected_negs
    # Pure functional: input set was NOT mutated.
    assert raw_neg_set == {0, 1, 2, 3, 4, 5}

    partition = partition_elites_and_hard_negatives(
        promote_idxs, raw_neg_set, num_candidates=len(scores)
    )
    assert partition.elites == (4, 1)  # preserves score-descending promotion order
    assert partition.hard_negatives == (0, 2, 3, 5)  # deterministic ascending order for set input
    assert partition.excluded_overlap == (1, 4)
    assert partition.has_overlap is True

    # Partition output must satisfy the fail-closed guard.
    assert_disjoint_elite_and_hard_negatives(
        partition.elites, partition.hard_negatives, num_candidates=len(scores)
    )


def test_all_candidates_promoted_and_flagged_leaves_empty_hard_negatives():
    """When every candidate is promoted AND fails threshold, elites win and hard negatives empty cleanly."""
    promote_idxs = [2, 0, 1]
    raw_neg_set = {0, 1, 2}

    with pytest.raises(ReplayDisjointnessError) as exc_info:
        assert_disjoint_elite_and_hard_negatives(promote_idxs, raw_neg_set, num_candidates=3)
    assert exc_info.value.overlapping_indices == (0, 1, 2)

    partition = partition_elites_and_hard_negatives(promote_idxs, raw_neg_set, num_candidates=3)
    assert partition.elites == (2, 0, 1)
    assert partition.hard_negatives == ()
    assert partition.excluded_overlap == (0, 1, 2)
    assert partition.has_overlap is True
    assert_disjoint_elite_and_hard_negatives(partition.elites, partition.hard_negatives, num_candidates=3)


def test_deterministic_ordering_and_duplicates():
    """Sequence/array/tensor order is preserved (or sorted on request); sets are always sorted."""
    # Preserves first-occurrence order when deduplicate=True, sort=False.
    part = partition_elites_and_hard_negatives([5, 2, 5, 1], [4, 2, 3, 4, 1, 0])
    assert part.elites == (5, 2, 1)
    assert part.hard_negatives == (4, 3, 0)
    assert part.excluded_overlap == (1, 2)

    # Preserves multiplicity when deduplicate=False, still excluding all elites.
    part_multi = partition_elites_and_hard_negatives(
        [5, 2, 5], [4, 2, 3, 4, 5, 3], deduplicate=False
    )
    assert part_multi.elites == (5, 2, 5)
    assert part_multi.hard_negatives == (4, 3, 4, 3)
    assert part_multi.excluded_overlap == (2, 5)

    # Explicit sort=True sorts both outputs deterministically.
    part_sorted = partition_elites_and_hard_negatives([5, 2, 1], [4, 0, 3, 2], sort=True)
    assert part_sorted.elites == (1, 2, 5)
    assert part_sorted.hard_negatives == (0, 3, 4)

    # Unordered sets (including large ints that stress hash buckets) always output ascending order.
    big_set = {1_000_003, 7, 999_983, 42}
    big_elites = {999_983, 7}
    assert exclude_elites_from_hard_negatives(big_elites, big_set) == (42, 1_000_003)

    # Duplicates within disjoint pools pass the guard cleanly; overlap reports deduplicated sorted indices.
    assert_disjoint_elite_and_hard_negatives([2, 2, 0], [3, 1, 3])
    with pytest.raises(ReplayDisjointnessError) as exc_info:
        assert_disjoint_elite_and_hard_negatives([3, 1, 3], [1, 1, 4, 3])
    assert exc_info.value.overlapping_indices == (1, 3)


def test_empty_sets_and_collections():
    """Empty elite, empty hard-negative, or both empty are valid across all container types."""
    empty_variants = [
        [],
        (),
        set(),
        frozenset(),
        range(0),
        np.array([], dtype=np.int64),
        torch.empty(0, dtype=torch.long),
    ]
    for empty in empty_variants:
        assert_disjoint_elite_and_hard_negatives(empty, [0, 2])
        assert_disjoint_elite_and_hard_negatives([0, 2], empty)
        assert_disjoint_elite_and_hard_negatives(empty, empty)

        p1 = partition_elites_and_hard_negatives(empty, [3, 1])
        assert p1.elites == ()
        assert p1.hard_negatives == (3, 1)
        assert p1.excluded_overlap == ()
        assert p1.has_overlap is False

        p2 = partition_elites_and_hard_negatives([3, 1], empty)
        assert p2.elites == (3, 1)
        assert p2.hard_negatives == ()
        assert p2.excluded_overlap == ()

        p3 = partition_elites_and_hard_negatives(empty, empty, num_candidates=0)
        assert p3.elites == () and p3.hard_negatives == ()


@pytest.mark.parametrize(
    "torch_dtype",
    [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64],
)
def test_torch_cpu_integer_tensors_supported(torch_dtype: torch.dtype):
    """1D CPU PyTorch integer tensors work cleanly across integer widths."""
    elites = torch.tensor([3, 1], dtype=torch_dtype)
    raw_negs = torch.tensor([4, 1, 0, 3, 2], dtype=torch_dtype)

    with pytest.raises(ReplayDisjointnessError) as exc_info:
        assert_disjoint_elite_and_hard_negatives(elites, raw_negs, num_candidates=5)
    assert exc_info.value.overlapping_indices == (1, 3)

    partition = partition_elites_and_hard_negatives(elites, raw_negs, num_candidates=5)
    assert partition.elites == (3, 1)
    assert partition.hard_negatives == (4, 0, 2)
    assert partition.excluded_overlap == (1, 3)

    e_t, n_t = partition.as_tensors(dtype=torch_dtype)
    assert e_t.dtype == torch_dtype and n_t.dtype == torch_dtype
    assert e_t.tolist() == [3, 1]
    assert n_t.tolist() == [4, 0, 2]
    assert_disjoint_elite_and_hard_negatives(e_t, n_t, num_candidates=5)


@pytest.mark.parametrize("np_dtype", [np.uint8, np.int16, np.int32, np.int64])
def test_numpy_integer_arrays_and_mixed_inputs_supported(np_dtype: type):
    """1D NumPy integer arrays, NumPy integer scalars, and mixed container combinations work."""
    elites = np.array([2, 0], dtype=np_dtype)
    raw_negs = np.array([3, 2, 1, 0], dtype=np_dtype)

    with pytest.raises(ReplayDisjointnessError) as exc_info:
        assert_disjoint_elite_and_hard_negatives(elites, raw_negs, num_candidates=4)
    assert exc_info.value.overlapping_indices == (0, 2)

    partition = partition_elites_and_hard_negatives(elites, raw_negs, num_candidates=4)
    assert partition.elites == (2, 0)
    assert partition.hard_negatives == (3, 1)
    e_arr, n_arr = partition.as_arrays(dtype=np_dtype)
    assert e_arr.dtype == np.dtype(np_dtype) and n_arr.dtype == np.dtype(np_dtype)
    assert e_arr.tolist() == [2, 0]
    assert n_arr.tolist() == [3, 1]

    # Mixed containers: torch tensor + numpy array + Python list with np.int64 scalars + range + set
    assert exclude_elites_from_hard_negatives(
        torch.tensor([2, 0], dtype=torch.long),
        np.array([4, 2, 1, 0], dtype=np.int32),
    ) == (4, 1)
    assert exclude_elites_from_hard_negatives([np.int64(1), np.int32(3)], range(5)) == (0, 2, 4)


@pytest.mark.parametrize(
    "bad_input",
    [
        # Booleans (must NEVER coerce True->1 / False->0)
        True,
        False,
        [True],
        [0, False],
        {True},
        [np.bool_(True)],
        np.array([True, False], dtype=bool),
        np.array([], dtype=bool),
        torch.tensor([True, False], dtype=torch.bool),
        torch.empty(0, dtype=torch.bool),
        # Floats and complex (must NEVER silently truncate 1.0->1)
        [0.0, 1.0],
        [1.5],
        [float("nan")],
        [float("inf")],
        [np.float32(0.0)],
        [np.float64(1.0)],
        np.array([0.0, 1.0], dtype=np.float32),
        np.empty(0, dtype=np.float64),
        torch.tensor([0.0, 1.0], dtype=torch.float32),
        torch.empty(0, dtype=torch.float64),
        torch.tensor([1 + 0j], dtype=torch.complex64),
        # Disallowed containers / scalar / object / masked / sparse
        None,
        0,
        "012",
        b"\x00\x01",
        bytearray(b"\x00\x01"),
        memoryview(b"\x00\x01"),
        {0: "elite", 1: "neg"},
        ["0", "1"],
        [None],
        [torch.tensor(0)],
        np.array([0, 1], dtype=object),
        np.ma.masked_array([0, 1], mask=[False, True]),
        torch.sparse_coo_tensor(
            torch.tensor([[0]]), torch.tensor([1]), size=(2,), check_invariants=False
        ),
    ],
)
def test_invalid_types_fail_closed(bad_input: object):
    """Booleans, floats, strings, bytes, dicts, object/masked/sparse inputs raise TypeError."""
    with pytest.raises(TypeError):
        assert_disjoint_elite_and_hard_negatives(bad_input, [2, 3])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        assert_disjoint_elite_and_hard_negatives([2, 3], bad_input)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        exclude_elites_from_hard_negatives(bad_input, [2, 3])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        partition_elites_and_hard_negatives([2, 3], bad_input)  # type: ignore[arg-type]


def test_generator_input_fails_closed():
    """One-shot iterators/generators are rejected rather than silently consumed."""
    with pytest.raises(TypeError):
        assert_disjoint_elite_and_hard_negatives((i for i in range(2)), [2, 3])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_shape",
    [
        torch.tensor(0, dtype=torch.long),
        torch.tensor([[0, 1]], dtype=torch.long),
        torch.tensor([[0], [1]], dtype=torch.long),
        torch.empty((0, 2), dtype=torch.long),
        np.array(0, dtype=np.int64),
        np.array([[0, 1]], dtype=np.int64),
        np.empty((2, 0), dtype=np.int64),
    ],
)
def test_non_1d_tensors_and_arrays_fail_closed(bad_shape: object):
    """0D scalars and 2D+ arrays/tensors raise ValueError rather than silently flattening."""
    with pytest.raises(ValueError, match="1D"):
        assert_disjoint_elite_and_hard_negatives(bad_shape, [2, 3])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="1D"):
        partition_elites_and_hard_negatives([2, 3], bad_shape)  # type: ignore[arg-type]


def test_negative_indices_and_num_candidates_bounds_fail_closed():
    """Negative indices fail closed by default; num_candidates enforces [0, N) without aliasing."""
    for neg_input in ([-1, 0], {-2}, np.array([-1], dtype=np.int64), torch.tensor([-3], dtype=torch.long)):
        with pytest.raises(ValueError, match="negative"):
            assert_disjoint_elite_and_hard_negatives(neg_input, [1, 2])
        with pytest.raises(ValueError, match="negative"):
            exclude_elites_from_hard_negatives([1, 2], neg_input)

    # Opt-in allow_negative=True supports signed IDs when num_candidates is None.
    assert_disjoint_elite_and_hard_negatives([-3, -1], [-2, 0], allow_negative=True)
    with pytest.raises(ReplayDisjointnessError) as exc_info:
        assert_disjoint_elite_and_hard_negatives([-3, -1], [-1, 0], allow_negative=True)
    assert exc_info.value.overlapping_indices == (-1,)
    assert exclude_elites_from_hard_negatives([-3, -1], [-1, 0, -2], allow_negative=True) == (0, -2)

    # num_candidates forbids out-of-range indices and forbids allow_negative=True (no -1 aliasing).
    with pytest.raises(ValueError, match="out-of-range"):
        assert_disjoint_elite_and_hard_negatives([0, 4], [1, 2], num_candidates=4)
    with pytest.raises(ValueError, match="out-of-range"):
        assert_disjoint_elite_and_hard_negatives([0], [-1], num_candidates=4)
    with pytest.raises(ValueError, match="cannot be combined"):
        assert_disjoint_elite_and_hard_negatives([0], [1], num_candidates=4, allow_negative=True)
    with pytest.raises(ValueError, match=">= 0"):
        assert_disjoint_elite_and_hard_negatives([], [], num_candidates=-1)
    with pytest.raises(TypeError):
        assert_disjoint_elite_and_hard_negatives([], [], num_candidates=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        assert_disjoint_elite_and_hard_negatives([], [], num_candidates=4.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        partition_elites_and_hard_negatives([0], [1], sort=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        assert_disjoint_elite_and_hard_negatives([0], [1], context=123)  # type: ignore[arg-type]


def test_partition_dataclass_invariants_and_conversion_guards():
    """EliteHardNegativePartition cannot be constructed with overlap, bools, or overflowing dtypes."""
    with pytest.raises(ReplayDisjointnessError):
        EliteHardNegativePartition(elites=(0, 1), hard_negatives=(1, 2))
    with pytest.raises(TypeError):
        EliteHardNegativePartition(elites=[0], hard_negatives=(1,))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        EliteHardNegativePartition(elites=(True,), hard_negatives=(2,))  # type: ignore[arg-type]

    part = partition_elites_and_hard_negatives([300], [1])
    with pytest.raises(TypeError):
        part.as_tensors(dtype=torch.float32)
    with pytest.raises(TypeError):
        part.as_tensors(dtype=torch.bool)
    with pytest.raises(ValueError, match="outside"):
        part.as_tensors(dtype=torch.int8)
    with pytest.raises(TypeError):
        part.as_arrays(dtype=np.float64)
    with pytest.raises(TypeError):
        part.as_arrays(dtype=np.bool_)
    with pytest.raises(TypeError):
        part.as_arrays(dtype=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="outside"):
        part.as_arrays(dtype=np.uint8)


def test_discriminator_batch_semantic_control_blocks_contradictory_real_and_fake_labels():
    """Semantic control: contradictory real+fake labels for the same candidate are blocked."""
    torch.manual_seed(0)
    candidates = torch.randn(6, 5, dtype=torch.float32)
    critic = _ZeroNormHndlCritic(in_dim=5, hidden_dim=16)
    gan_loss = GANLoss("relativistic")

    # Early-round failure: candidate 4 and 1 promoted AND mined into raw_neg_set.
    promote_idxs = [4, 1]
    raw_neg_set = {0, 1, 2, 3, 4, 5}

    # Semantic motivation: unguarded identical real/fake candidate produces exact zero
    # relativistic margin (contradictory gradient cancellation on the same candidate vector).
    dup_real = candidates.index_select(0, torch.tensor([4, 1], dtype=torch.long))
    dup_fake = candidates.index_select(0, torch.tensor([4, 1], dtype=torch.long))
    dup_real_req = dup_real.detach().clone().requires_grad_(True)
    dup_fake_req = dup_fake.detach().clone().requires_grad_(True)
    contradictory_loss = gan_loss.d_loss(critic(dup_real_req), critic(dup_fake_req))
    g_real, g_fake = torch.autograd.grad(contradictory_loss, (dup_real_req, dup_fake_req))
    # Pushing the same candidate simultaneously as real and fake cancels out to exact zero net force.
    assert torch.allclose(g_real + g_fake, torch.zeros_like(g_real), atol=1e-6)

    # Guarded gather MUST block contradictory real+fake batch before D ever sees it.
    with pytest.raises(ReplayDisjointnessError) as exc_info:
        gather_disjoint_elite_and_hard_negatives(candidates, promote_idxs, raw_neg_set)
    assert exc_info.value.overlapping_indices == (1, 4)

    # After explicit elite-precedence partitioning, gather succeeds and D receives clean disjoint contrast.
    part = partition_elites_and_hard_negatives(
        promote_idxs, raw_neg_set, num_candidates=len(candidates)
    )
    real_batch, hard_neg_batch = gather_disjoint_elite_and_hard_negatives(
        candidates, part.elites, part.hard_negatives
    )
    assert real_batch.shape == (2, 5)
    assert hard_neg_batch.shape == (4, 5)
    assert torch.equal(real_batch, candidates[[4, 1]])
    assert torch.equal(hard_neg_batch, candidates[[0, 2, 3, 5]])

    # Minibatch sampling WITH replacement inside disjoint pools works (default deduplicate=False),
    # while injecting a single overlapping index into hard_negatives fails closed immediately.
    sampled_elites = [4, 1, 4, 1]
    sampled_negs = [0, 2, 3, 5]
    real_mb, neg_mb = gather_disjoint_elite_and_hard_negatives(
        candidates, sampled_elites, sampled_negs
    )
    assert real_mb.shape == (4, 5) and neg_mb.shape == (4, 5)
    d_loss = gan_loss.d_loss(critic(real_mb), critic(neg_mb))
    assert torch.isfinite(d_loss)
    critic.zero_grad(set_to_none=True)
    d_loss.backward()
    grad_norm = sum(float(p.grad.abs().sum().item()) for p in critic.parameters() if p.grad is not None)
    assert grad_norm > 0.0

    with pytest.raises(ReplayDisjointnessError) as bad_mb_exc:
        gather_disjoint_elite_and_hard_negatives(candidates, sampled_elites, [0, 4, 3, 5])
    assert bad_mb_exc.value.overlapping_indices == (4,)

    # All-promoted fallback returns empty [0, D] hard_neg tensor cleanly so caller uses pure fake_d.
    real_only, empty_hn = gather_disjoint_elite_and_hard_negatives(candidates, [0, 1], [])
    assert real_only.shape == (2, 5)
    assert empty_hn.shape == (0, 5) and empty_hn.dtype == candidates.dtype

    # Gather input validation fails closed on non-tensor / 0D candidates.
    with pytest.raises(TypeError):
        gather_disjoint_elite_and_hard_negatives([[1.0, 2.0]], [0], [])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ndim >= 1"):
        gather_disjoint_elite_and_hard_negatives(torch.tensor(1.0), [], [])


def test_fp64_fwad_parity_and_unified_v22_recipe_unaffected():
    """Gather + zero-norm HNDL critic preserves < 1e-10 FP64 fwAD parity; unified_v22 stays intact."""
    torch.manual_seed(0)
    candidates = torch.randn(6, 4, dtype=torch.float64)
    tangent = torch.randn_like(candidates)
    critic = _ZeroNormHndlCritic(in_dim=4, hidden_dim=12).double()
    gan_loss = GANLoss("relativistic")

    part = partition_elites_and_hard_negatives([4, 1], {0, 1, 2, 3, 4, 5}, num_candidates=6)
    # Use equal-length disjoint minibatches for paired relativistic loss.
    elite_draw = [part.elites[0], part.elites[1], part.elites[0], part.elites[1]]
    neg_draw = list(part.hard_negatives)

    def objective(cands: torch.Tensor) -> torch.Tensor:
        real_b, neg_b = gather_disjoint_elite_and_hard_negatives(cands, elite_draw, neg_draw)
        assert real_b.dtype == torch.float64 and neg_b.dtype == torch.float64
        return gan_loss.d_loss(critic(real_b), critic(neg_b))

    with fwAD.dual_level():
        dual_cands = fwAD.make_dual(candidates, tangent)
        dual_out = objective(dual_cands)
        primal, jvp_fwad = fwAD.unpack_dual(dual_out)

    # Reverse-mode AD directional derivative reference.
    cands_rev = candidates.detach().clone().requires_grad_(True)
    out_rev = objective(cands_rev)
    (grad_rev,) = torch.autograd.grad(out_rev, (cands_rev,))
    jvp_rev = (grad_rev * tangent).sum()

    # Central finite difference check.
    eps = 1e-6
    with torch.no_grad():
        jvp_fd = (objective(candidates + eps * tangent) - objective(candidates - eps * tangent)) / (2.0 * eps)

    assert torch.isfinite(primal)
    assert abs(float(jvp_fwad.item()) - float(jvp_rev.item())) < 1e-12
    assert abs(float(jvp_fwad.item()) - float(jvp_fd.item())) < 1e-10

    # Verify unified_v22 recipe resolution remains completely unaffected.
    recipe = get_recipe("unified_v22")
    assert recipe.critic_formulation == "unified_v22"
