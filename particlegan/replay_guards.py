"""Fail-closed elite vs. hard-negative disjointness guards for replay sampling.

In contrastive / evolutionary GAN loops (such as outer-loop autobalancers that
promote top-scoring candidates to a real elite buffer while mining failing
candidates into a hard-negative replay buffer), early rounds can produce batches
where every candidate fails one or more hard-negative metric thresholds.
Without an explicit elite-precedence exclusion and disjointness check, the same
candidate index can be simultaneously promoted as an elite (real) and mined as a
hard negative (fake), feeding contradictory labels to the discriminator.

This module provides two intentionally distinct primitives:

1. Fail-closed validation guards (``assert_disjoint_elite_and_hard_negatives``
   and ``gather_disjoint_elite_and_hard_negatives``) that NEVER silently drop
   overlap and always raise :class:`ReplayDisjointnessError` (a ``ValueError``
   subclass) listing the offending overlapping indices.
2. Explicit elite-precedence exclusion and partitioning helpers
   (``exclude_elites_from_hard_negatives`` and
   ``partition_elites_and_hard_negatives``) that apply deterministic
   ``hard_negatives \\ elites`` exclusion and assert strict disjointness before
   returning.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import torch

IndexCollection: TypeAlias = Sequence[int] | AbstractSet[int] | np.ndarray | torch.Tensor

_TORCH_INTEGER_DTYPES: frozenset[torch.dtype] = frozenset(
    dt
    for name in (
        "uint8",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint16",
        "uint32",
        "uint64",
    )
    if (dt := getattr(torch, name, None)) is not None
)

_DISALLOWED_CONTAINERS = (str, bytes, bytearray, memoryview, Mapping)


class ReplayDisjointnessError(ValueError):
    """Raised when elite (real) and hard-negative (fake) candidate indices overlap."""

    def __init__(
        self,
        overlapping_indices: Sequence[int],
        *,
        elite_indices: Sequence[int] = (),
        hard_negative_indices: Sequence[int] = (),
        context: str | None = None,
    ) -> None:
        self.overlapping_indices: tuple[int, ...] = tuple(sorted(set(overlapping_indices)))
        self.elite_indices: tuple[int, ...] = tuple(elite_indices)
        self.hard_negative_indices: tuple[int, ...] = tuple(hard_negative_indices)
        self.context: str | None = context

        prefix = f"[{context}] " if context else ""
        n_overlap = len(self.overlapping_indices)
        noun = "index" if n_overlap == 1 else "indices"
        message = (
            f"{prefix}Elite (real) and hard-negative (fake) candidate sets must be "
            f"strictly disjoint; found {n_overlap} overlapping {noun}: "
            f"{list(self.overlapping_indices)}"
        )
        super().__init__(message)


def _validate_bool_flag(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _validate_num_candidates(num_candidates: int | None, *, allow_negative: bool) -> int | None:
    if num_candidates is None:
        return None
    if isinstance(num_candidates, (bool, np.bool_)) or not isinstance(
        num_candidates, (int, np.integer)
    ):
        raise TypeError(
            f"num_candidates must be a non-negative integer or None, got {type(num_candidates).__name__}"
        )
    bound = int(num_candidates)
    if bound < 0:
        raise ValueError(f"num_candidates must be >= 0, got {bound}")
    if allow_negative:
        raise ValueError(
            "allow_negative=True cannot be combined with num_candidates "
            "(negative indices would alias [0, num_candidates))"
        )
    return bound


def _validate_context(context: str | None) -> str | None:
    if context is not None and not isinstance(context, str):
        raise TypeError(f"context must be a str or None, got {type(context).__name__}")
    return context


def _coerce_strict_int(value: object, *, name: str, position: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(
            f"{name}[{position}] must be an integer index, not boolean {value!r}"
        )
    if isinstance(value, (int, np.integer)):
        return int(value)
    raise TypeError(
        f"{name}[{position}] must be an integer index, got {type(value).__name__} ({value!r})"
    )


def _normalize_indices(
    values: IndexCollection,
    *,
    name: str,
    num_candidates: int | None,
    allow_negative: bool,
    deduplicate: bool,
    sort: bool,
) -> tuple[int, ...]:
    """Strictly validate and normalize an index collection to a deterministic tuple of ints."""
    is_unordered_set = False

    if isinstance(values, torch.Tensor):
        if values.is_sparse or values.is_nested:
            raise TypeError(
                f"{name} tensor must be a dense 1D integer tensor, got layout {values.layout}"
            )
        if values.dtype == torch.bool or values.dtype not in _TORCH_INTEGER_DTYPES:
            raise TypeError(
                f"{name} tensor must have an integer dtype (not bool/float/complex), "
                f"got {values.dtype}"
            )
        if values.ndim != 1:
            raise ValueError(
                f"{name} tensor must be 1D, got ndim={values.ndim} with shape {tuple(values.shape)}"
            )
        raw_list = [int(v) for v in values.detach().cpu().tolist()]
    elif isinstance(values, np.ma.MaskedArray):
        raise TypeError(
            f"{name} must not be a numpy.ma.MaskedArray (masked indices are ambiguous)"
        )
    elif isinstance(values, np.ndarray):
        if values.dtype == np.bool_ or not np.issubdtype(values.dtype, np.integer):
            raise TypeError(
                f"{name} array must have an integer dtype (not bool/float/object), "
                f"got {values.dtype}"
            )
        if values.ndim != 1:
            raise ValueError(
                f"{name} array must be 1D, got ndim={values.ndim} with shape {tuple(values.shape)}"
            )
        raw_list = [int(v) for v in values.tolist()]
    elif isinstance(values, _DISALLOWED_CONTAINERS):
        raise TypeError(
            f"{name} must be a sequence/set of integer indices, 1D integer numpy.ndarray, "
            f"or 1D integer torch.Tensor; got {type(values).__name__}"
        )
    elif isinstance(values, AbstractSet):
        is_unordered_set = True
        raw_list = [
            _coerce_strict_int(v, name=name, position=pos)
            for pos, v in enumerate(values)
        ]
    elif isinstance(values, Sequence):
        raw_list = [
            _coerce_strict_int(v, name=name, position=pos)
            for pos, v in enumerate(values)
        ]
    else:
        raise TypeError(
            f"{name} must be a sequence/set of integer indices, 1D integer numpy.ndarray, "
            f"or 1D integer torch.Tensor; got {type(values).__name__}"
        )

    if num_candidates is not None:
        out_of_range = sorted({idx for idx in raw_list if idx < 0 or idx >= num_candidates})
        if out_of_range:
            raise ValueError(
                f"{name} contains out-of-range indices for num_candidates={num_candidates}: "
                f"{out_of_range}"
            )
    elif not allow_negative:
        negatives = sorted({idx for idx in raw_list if idx < 0})
        if negatives:
            raise ValueError(
                f"{name} contains negative indices (set allow_negative=True if signed IDs "
                f"are intentional): {negatives}"
            )

    if is_unordered_set:
        # Sets have hash-dependent iteration order; always sort for determinism.
        return tuple(sorted(set(raw_list)))

    if deduplicate:
        raw_list = list(dict.fromkeys(raw_list))

    if sort:
        raw_list = sorted(raw_list)

    return tuple(raw_list)


@dataclass(frozen=True)
class EliteHardNegativePartition:
    """Verified strictly disjoint partition of elite (real) and hard-negative (fake) indices."""

    elites: tuple[int, ...]
    hard_negatives: tuple[int, ...]
    excluded_overlap: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        for field_name in ("elites", "hard_negatives", "excluded_overlap"):
            val = getattr(self, field_name)
            if not isinstance(val, tuple):
                raise TypeError(
                    f"EliteHardNegativePartition.{field_name} must be a tuple of ints, "
                    f"got {type(val).__name__}"
                )
            for pos, item in enumerate(val):
                _coerce_strict_int(item, name=f"EliteHardNegativePartition.{field_name}", position=pos)
        assert_disjoint_elite_and_hard_negatives(
            self.elites,
            self.hard_negatives,
            allow_negative=True,
            context="EliteHardNegativePartition",
        )

    @property
    def has_overlap(self) -> bool:
        """Whether any raw hard-negative candidate overlapped with elites and was excluded."""
        return bool(self.excluded_overlap)

    def as_tensors(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.long,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert ``(elites, hard_negatives)`` to 1D PyTorch integer index tensors."""
        if not isinstance(dtype, torch.dtype) or dtype == torch.bool or dtype not in _TORCH_INTEGER_DTYPES:
            raise TypeError(f"dtype must be a PyTorch integer dtype, got {dtype!r}")
        info = torch.iinfo(dtype)
        for field_name, vals in (("elites", self.elites), ("hard_negatives", self.hard_negatives)):
            bad = [v for v in vals if v < info.min or v > info.max]
            if bad:
                raise ValueError(
                    f"{field_name} contains values outside {dtype} range [{info.min}, {info.max}]: {bad}"
                )
        return (
            torch.tensor(self.elites, dtype=dtype, device=device),
            torch.tensor(self.hard_negatives, dtype=dtype, device=device),
        )

    def as_arrays(
        self,
        *,
        dtype: np.dtype | type = np.int64,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert ``(elites, hard_negatives)`` to 1D NumPy integer index arrays."""
        if dtype is None:
            raise TypeError("dtype must be a NumPy integer dtype, got None")
        try:
            np_dtype = np.dtype(dtype)
        except TypeError as exc:
            raise TypeError(f"dtype must be a NumPy integer dtype, got {dtype!r}") from exc
        if np_dtype == np.bool_ or not np.issubdtype(np_dtype, np.integer):
            raise TypeError(f"dtype must be a NumPy integer dtype, got {dtype!r}")
        info = np.iinfo(np_dtype)
        for field_name, vals in (("elites", self.elites), ("hard_negatives", self.hard_negatives)):
            bad = [v for v in vals if v < int(info.min) or v > int(info.max)]
            if bad:
                raise ValueError(
                    f"{field_name} contains values outside {np_dtype} range [{info.min}, {info.max}]: {bad}"
                )
        return (
            np.asarray(self.elites, dtype=np_dtype),
            np.asarray(self.hard_negatives, dtype=np_dtype),
        )


def assert_disjoint_elite_and_hard_negatives(
    elite_indices: IndexCollection,
    hard_negative_indices: IndexCollection,
    *,
    num_candidates: int | None = None,
    allow_negative: bool = False,
    context: str | None = None,
) -> None:
    """Fail closed if elite (real) and hard-negative (fake) candidate indices overlap.

    Never drops or mutates overlapping entries. Raises :class:`ReplayDisjointnessError`
    (a ``ValueError`` subclass) listing the sorted offending indices whenever any
    candidate index appears in both collections.
    """
    allow_neg = _validate_bool_flag("allow_negative", allow_negative)
    bound = _validate_num_candidates(num_candidates, allow_negative=allow_neg)
    ctx = _validate_context(context)

    elites = _normalize_indices(
        elite_indices,
        name="elite_indices",
        num_candidates=bound,
        allow_negative=allow_neg,
        deduplicate=True,
        sort=False,
    )
    hard_negs = _normalize_indices(
        hard_negative_indices,
        name="hard_negative_indices",
        num_candidates=bound,
        allow_negative=allow_neg,
        deduplicate=True,
        sort=False,
    )

    overlap = sorted(set(elites).intersection(hard_negs))
    if overlap:
        raise ReplayDisjointnessError(
            overlap,
            elite_indices=elites,
            hard_negative_indices=hard_negs,
            context=ctx,
        )


def partition_elites_and_hard_negatives(
    elite_indices: IndexCollection,
    hard_negative_indices: IndexCollection,
    *,
    num_candidates: int | None = None,
    allow_negative: bool = False,
    deduplicate: bool = True,
    sort: bool = False,
) -> EliteHardNegativePartition:
    """Partition elite and hard-negative indices with strict elite precedence.

    Applies ``hard_negatives \\ elites`` exclusion (matching
    ``neg_set.difference_update(promote_idxs)``), preserves deterministic ordering
    (sorted for unordered ``set``/``frozenset`` inputs or when ``sort=True``;
    first-occurrence order for sequences/arrays/tensors otherwise), and verifies
    disjointness via :func:`assert_disjoint_elite_and_hard_negatives` before returning.
    """
    allow_neg = _validate_bool_flag("allow_negative", allow_negative)
    dedup = _validate_bool_flag("deduplicate", deduplicate)
    do_sort = _validate_bool_flag("sort", sort)
    bound = _validate_num_candidates(num_candidates, allow_negative=allow_neg)

    elites = _normalize_indices(
        elite_indices,
        name="elite_indices",
        num_candidates=bound,
        allow_negative=allow_neg,
        deduplicate=dedup,
        sort=do_sort,
    )
    hard_negs = _normalize_indices(
        hard_negative_indices,
        name="hard_negative_indices",
        num_candidates=bound,
        allow_negative=allow_neg,
        deduplicate=dedup,
        sort=do_sort,
    )

    elite_set = set(elites)
    excluded_overlap = tuple(sorted(elite_set.intersection(hard_negs)))
    filtered_hard_negs = tuple(idx for idx in hard_negs if idx not in elite_set)

    assert_disjoint_elite_and_hard_negatives(
        elites,
        filtered_hard_negs,
        num_candidates=bound,
        allow_negative=allow_neg,
        context="partition_elites_and_hard_negatives",
    )
    return EliteHardNegativePartition(
        elites=elites,
        hard_negatives=filtered_hard_negs,
        excluded_overlap=excluded_overlap,
    )


def exclude_elites_from_hard_negatives(
    elite_indices: IndexCollection,
    hard_negative_indices: IndexCollection,
    *,
    num_candidates: int | None = None,
    allow_negative: bool = False,
    deduplicate: bool = True,
    sort: bool = False,
) -> tuple[int, ...]:
    """Return hard-negative indices with all elite indices deterministically excluded.

    Implements elite-precedence exclusion (``neg_set.difference_update(promote_idxs)``)
    and verifies strict disjointness before returning.
    """
    partition = partition_elites_and_hard_negatives(
        elite_indices,
        hard_negative_indices,
        num_candidates=num_candidates,
        allow_negative=allow_negative,
        deduplicate=deduplicate,
        sort=sort,
    )
    return partition.hard_negatives


def gather_disjoint_elite_and_hard_negatives(
    candidates: torch.Tensor,
    elite_indices: IndexCollection,
    hard_negative_indices: IndexCollection,
    *,
    deduplicate: bool = False,
    sort: bool = False,
    context: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather ``(real_elites, hard_negatives)`` from ``candidates`` after fail-closed checking.

    Blocks any contradictory real+fake discriminator batch where a candidate row index
    appears in both ``elite_indices`` and ``hard_negative_indices``. Uses pure
    ``torch.Tensor.index_select`` so candidate dtype (including FP64), device, and
    forward/reverse AD dual-tensor semantics remain completely untouched.
    """
    if not isinstance(candidates, torch.Tensor):
        raise TypeError(f"candidates must be a torch.Tensor, got {type(candidates).__name__}")
    if candidates.ndim < 1:
        raise ValueError(
            f"candidates must have ndim >= 1, got shape {tuple(candidates.shape)}"
        )
    dedup = _validate_bool_flag("deduplicate", deduplicate)
    do_sort = _validate_bool_flag("sort", sort)
    ctx = _validate_context(context)
    num_candidates = int(candidates.shape[0])

    elites = _normalize_indices(
        elite_indices,
        name="elite_indices",
        num_candidates=num_candidates,
        allow_negative=False,
        deduplicate=dedup,
        sort=do_sort,
    )
    hard_negs = _normalize_indices(
        hard_negative_indices,
        name="hard_negative_indices",
        num_candidates=num_candidates,
        allow_negative=False,
        deduplicate=dedup,
        sort=do_sort,
    )

    assert_disjoint_elite_and_hard_negatives(
        elites,
        hard_negs,
        num_candidates=num_candidates,
        allow_negative=False,
        context=ctx or "discriminator batch",
    )

    elite_idx_t = torch.tensor(elites, dtype=torch.long, device=candidates.device)
    hard_neg_idx_t = torch.tensor(hard_negs, dtype=torch.long, device=candidates.device)
    return (
        candidates.index_select(0, elite_idx_t),
        candidates.index_select(0, hard_neg_idx_t),
    )


__all__ = [
    "EliteHardNegativePartition",
    "IndexCollection",
    "ReplayDisjointnessError",
    "assert_disjoint_elite_and_hard_negatives",
    "exclude_elites_from_hard_negatives",
    "gather_disjoint_elite_and_hard_negatives",
    "partition_elites_and_hard_negatives",
]
