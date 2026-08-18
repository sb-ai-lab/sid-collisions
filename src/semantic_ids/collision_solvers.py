"""Collision solvers for semantic IDs, with an sklearn-style fit/transform interface.

A semantic ID is a tuple of ``L`` codebook indices produced by a quantizer, and two
items *collide* when they receive the same tuple. Each solver resolves collisions by
assigning a disambiguation code within every group of colliding items so the resulting
IDs become unique. Solvers differ in how they order items inside a group and where the
disambiguation code is placed:

* ``random``         -- a random distinct code within the group.
* ``sequential``     -- codes 0, 1, 2, ... in-group ordinal numbering (TIGER-like).
* ``ingroup_pop``    -- rank by in-group item popularity (the most popular item gets code 0).
* ``residual``       -- rank by distance to the reconstructed prefix centroid.
* ``global_pop``     -- a preferred code from a global popularity bucket, greedily repaired
                        to the nearest free code inside the group.
* ``global_pop_opt`` -- the same preference, resolved by the cost-optimal assignment.
* ``zcr``            -- Zero-Collision Reassignment: overwrite the last code by a balanced
                        assignment to the last-level codebook centroids (no extra token).

Interface
---------
* ``__init__(codebook_size, extend_codebook="global")`` -- hyperparameters.
  ``codebook_size`` is the size of the disambiguation code range; ``extend_codebook``
  (``"global"`` or ``"per_prefix"``) controls how a group larger than ``codebook_size``
  is accommodated.
* ``fit(item_codes, *, item_popularity=None, residual_norms=None, embeddings=None,
  quantizer=None)`` -- group items by shared prefix, record the largest group size as
  ``max_collision_fact_``, validate the side-information the chosen solver needs, and
  precompute any global state. Returns ``self``.
* ``transform(item_codes)`` -- return a NEW ``item_id -> codes`` mapping with collisions
  resolved (the input is not mutated). Standard solvers append one code to every item;
  ``zcr`` overwrites the last code instead.
* ``fit_transform(item_codes, **side_info)`` -- ``fit`` then ``transform`` on the same
  mapping. ``max_collision_fact_`` (the largest collision group size) is available
  after ``fit``.

``item_codes`` maps ``item_id -> list of L codes``; side-information arrays are indexed
by ``item_id``. Build a solver from its name with ``get_collision_solver(name, ...)``.
"""

import logging
from abc import ABC, abstractmethod
from collections import defaultdict

import numpy as np

from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


class _NearestFreeCodebook:
    """Track free integer codes and remove nearest-to-preferred codes efficiently."""

    def __init__(self, size: int):
        self.size = int(size)
        # ``next_parent`` supports finding the smallest free code >= x.
        # Code ``size`` is a sentinel meaning "no free code on the right".
        self.next_parent = np.arange(self.size + 1, dtype=np.int64)
        # ``prev_parent`` uses shifted indices: code c is stored at c + 1;
        # index 0 is a sentinel meaning "no free code on the left".
        self.prev_parent = np.arange(self.size + 1, dtype=np.int64)

    def take_nearest(self, preferred_code: int) -> int:
        right = self._find_next(preferred_code)
        left = self._find_prev(preferred_code)

        if right == self.size and left < 0:
            raise RuntimeError("No free collision code available despite sufficient local_size")

        if left < 0:
            code = right
        elif right == self.size:
            code = left
        elif right - preferred_code <= preferred_code - left:
            code = right
        else:
            code = left

        self._remove(code)
        return int(code)

    def _remove(self, code: int):
        self.next_parent[code] = self._find_next(code + 1)
        self.prev_parent[code + 1] = self._find_prev_index(code)

    def _find_next(self, code: int) -> int:
        parent = self.next_parent
        while parent[code] != code:
            parent[code] = parent[parent[code]]
            code = parent[code]
        return int(code)

    def _find_prev(self, code: int) -> int:
        return self._find_prev_index(code + 1) - 1

    def _find_prev_index(self, index: int) -> int:
        parent = self.prev_parent
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return int(index)


class BaseCollisionSolver(ABC):
    """Base class for collision solvers.

    ``fit`` groups items by shared prefix and precomputes any global state; ``transform``
    resolves each group and returns the updated mapping. A new strategy is added by
    subclassing and implementing ``_assign_group`` (and, when needed, ``_fit_solver_state``
    for extra state or ``_group_key`` for a different grouping). Behaviour is configured
    through:

    * ``name`` -- solver name used by ``get_collision_solver``.
    * ``_extends_codebook`` -- whether a group larger than ``codebook_size`` enlarges the
      working codebook. True for the standard solvers; False for ``zcr`` (bounded by the
      last-level vocabulary).
    * ``_apply_mode`` -- ``"append"`` (add a code) or ``"overwrite_last"`` (``zcr``).
    * ``required_side_info`` -- names of the ``fit`` keyword arguments the solver needs
      (e.g. ``("item_popularity",)``); the caller uses this to provide only what is required.
    * ``_group_key(codes)`` -- grouping key (full tuple by default, the (L-1)-prefix for ``zcr``).
    * ``_fit_solver_state(item_codes, side_info)`` -- validate side-information and precompute.
    * ``_assign_group(colliding_items)`` -- assign codes to one group.
    """

    name: str = "base"
    _extends_codebook: bool = True
    _apply_mode: str = "append"
    required_side_info: tuple = ()

    def __init__(self, codebook_size: int, extend_codebook: str = "global"):
        self.codebook_size = int(codebook_size)
        self.extend_codebook = extend_codebook

    @property
    def appends_code(self) -> bool:
        """True when the solver adds a new collision code, False when it overwrites the last one."""
        return self._apply_mode == "append"

    # -- hooks ------------------------------------------------------------

    def _group_key(self, codes):
        """Grouping key for one item's codes. Overridden by ZCR."""
        return tuple(codes)

    def _fit_solver_state(self, item_codes, side_info):
        """Validate side-information and precompute state. No-op by default."""

    @abstractmethod
    def _assign_group(self, colliding_items):
        """Assign collision codes to one prefix group.

        Returns ``(ordered_items, collision_codes)``, or ``None`` to leave the group
        untouched (used for ZCR singletons).
        """

    # -- sklearn-style API ------------------------------------------------

    def fit(self, item_codes, *, item_popularity=None, residual_norms=None,
            embeddings=None, quantizer=None):
        prefix2items = defaultdict(list)
        for item_id, codes in item_codes.items():
            prefix2items[self._group_key(codes)].append(item_id)

        self.max_collision_fact_ = max(
            len(colliding_items) for colliding_items in prefix2items.values()
        )
        logging.info(f"Max collisions for a semantic code: {self.max_collision_fact_}")

        # Working codebook size used by the assignment; enlarged below when a group is
        # larger than ``codebook_size`` and ``extend_codebook`` allows it.
        self.effective_codebook_size_ = self.codebook_size
        self._extend_collision_codebook()

        self.prefix2items_ = prefix2items
        self._fit_solver_state(
            item_codes,
            {
                "item_popularity": item_popularity,
                "residual_norms": residual_norms,
                "embeddings": embeddings,
                "quantizer": quantizer,
            },
        )
        return self

    def _extend_collision_codebook(self):
        if not self._extends_codebook:
            return
        if self.max_collision_fact_ <= self.effective_codebook_size_:
            return
        if self.extend_codebook == "global":
            logging.warning(
                f"Collision codebook size increased from {self.effective_codebook_size_} "
                f"to {self.max_collision_fact_} to handle all collisions"
            )
            self.effective_codebook_size_ = self.max_collision_fact_
        elif self.extend_codebook == "per_prefix":
            logging.warning(
                f"Some prefixes exceed codebook_size={self.effective_codebook_size_} "
                f"(max collisions = {self.max_collision_fact_}); "
                f"only those prefixes will use an extended local range"
            )
        else:
            raise ValueError(f"Unknown extend_codebook: {self.extend_codebook!r}")

    def transform(self, item_codes):
        if not hasattr(self, "prefix2items_"):
            raise RuntimeError("call fit() (or fit_transform()) before transform()")
        # Work on a copy so the caller's dict and its lists are never mutated.
        out = {item_id: list(codes) for item_id, codes in item_codes.items()}
        logging.info(
            f"Solving collisions with solver={self.name}, "
            f"extend_codebook={self.extend_codebook}..."
        )
        for colliding_items in self.prefix2items_.values():
            assignment = self._assign_group(colliding_items)
            if assignment is None:
                continue
            ordered_items, collision_codes = assignment
            for item_id, code in zip(ordered_items, collision_codes):
                if self._apply_mode == "overwrite_last":
                    out[item_id][-1] = int(code)
                else:
                    out[item_id].append(code)
        return out

    def fit_transform(self, item_codes, **side_info):
        return self.fit(item_codes, **side_info).transform(item_codes)


class RandomSolver(BaseCollisionSolver):
    """Random permutation of codebook codes within a prefix."""

    name = "random"

    def _assign_group(self, colliding_items):
        local_size = max(self.effective_codebook_size_, len(colliding_items))
        collision_codes = np.random.permutation(local_size)[: len(colliding_items)].tolist()
        return colliding_items, collision_codes


class SequentialSolver(BaseCollisionSolver):
    """Assign codes 0, 1, 2, ... in iteration order."""

    name = "sequential"

    def _assign_group(self, colliding_items):
        return colliding_items, list(range(len(colliding_items)))


class InGroupPopSolver(BaseCollisionSolver):
    """Sort items inside a prefix by popularity (desc, tie-break item_id asc); rank = code."""

    name = "ingroup_pop"
    required_side_info = ("item_popularity",)

    def _fit_solver_state(self, item_codes, side_info):
        item_popularity = side_info["item_popularity"]
        if item_popularity is None:
            raise ValueError("solver='ingroup_pop' requires item_popularity to be provided")
        self.item_popularity_ = item_popularity

    def _assign_group(self, colliding_items):
        item_popularity = self.item_popularity_
        ordered_items = sorted(
            colliding_items,
            key=lambda item_id: (-int(item_popularity[item_id]), item_id),
        )
        return ordered_items, list(range(len(ordered_items)))


class ResidualSolver(BaseCollisionSolver):
    """Sort items inside a prefix by residual norm (asc, tie-break item_id asc); rank = code."""

    name = "residual"
    required_side_info = ("residual_norms",)

    def _fit_solver_state(self, item_codes, side_info):
        residual_norms = side_info["residual_norms"]
        if residual_norms is None:
            raise ValueError("solver='residual' requires residual_norms to be provided")
        self.residual_norms_ = residual_norms

    def _assign_group(self, colliding_items):
        residual_norms = self.residual_norms_
        ordered_items = sorted(
            colliding_items,
            key=lambda item_id: (float(residual_norms[item_id]), item_id),
        )
        return ordered_items, list(range(len(ordered_items)))


class _GlobalPopularityBase(BaseCollisionSolver):
    """Shared bucket precompute for the global-popularity solvers."""

    required_side_info = ("item_popularity",)

    def _fit_solver_state(self, item_codes, side_info):
        item_popularity = side_info["item_popularity"]
        if item_popularity is None:
            raise ValueError(f"solver={self.name!r} requires item_popularity to be provided")
        self.item_popularity_ = item_popularity
        # Buckets are formed over the (possibly extended) codebook size.
        self.preferred_codes_ = self._compute_global_popularity_buckets(
            item_popularity=item_popularity,
            codebook_size=self.effective_codebook_size_,
        )

    @staticmethod
    def _compute_global_popularity_buckets(item_popularity, codebook_size):
        """Map each item to an equal-count global popularity bucket.

        Bucket ``0`` contains the most popular items and bucket ``codebook_size - 1``
        contains the least popular items. Ties are resolved by ``item_id`` so the
        result is deterministic.
        """
        codebook_size = int(codebook_size)

        if codebook_size <= 0:
            raise ValueError(f"codebook_size must be positive, got {codebook_size}")

        popularity = np.asarray(item_popularity, dtype=np.int64)
        num_items = popularity.shape[0]
        preferred_codes = np.empty(num_items, dtype=np.int64)

        if num_items == 0:
            return preferred_codes

        item_ids = np.arange(num_items, dtype=np.int64)
        # np.lexsort uses the last key as primary: sort by popularity descending,
        # then by item_id ascending for deterministic ties.
        order = np.lexsort((item_ids, -popularity))
        buckets_by_rank = (np.arange(num_items, dtype=np.int64) * codebook_size) // num_items
        preferred_codes[order] = buckets_by_rank
        return preferred_codes


class GlobalPopSolver(_GlobalPopularityBase):
    """Global popularity bucket preference, repaired greedily to the nearest free code."""

    name = "global_pop"

    def _assign_group(self, colliding_items):
        local_size = max(self.effective_codebook_size_, len(colliding_items))
        return self._assign_nearest_free_global_popularity_codes(
            colliding_items=colliding_items,
            preferred_codes=self.preferred_codes_,
            item_popularity=self.item_popularity_,
            local_size=local_size,
        )

    @staticmethod
    def _assign_nearest_free_global_popularity_codes(colliding_items, preferred_codes,
                                                     item_popularity, local_size):
        """Assign unique codes closest to global-popularity preferred codes.

        Items are processed from more-popular buckets to less-popular buckets; within
        the same bucket, higher item popularity wins, then lower item_id. If the
        preferred code is already occupied inside the prefix, the nearest free code is
        used. Equal-distance ties prefer the larger code, matching the conservative
        "increment if possible" policy and avoiding promotion to a more-popular code.
        """
        if local_size < len(colliding_items):
            raise ValueError(
                f"local_size={local_size} cannot fit {len(colliding_items)} colliding items"
            )

        colliding_items = sorted(
            colliding_items,
            key=lambda item_id: (
                int(preferred_codes[item_id]),
                -int(item_popularity[item_id]),
                item_id,
            ),
        )

        free_codes = _NearestFreeCodebook(local_size)
        collision_codes = []
        for item_id in colliding_items:
            preferred_code = min(int(preferred_codes[item_id]), local_size - 1)
            collision_codes.append(free_codes.take_nearest(preferred_code))

        return colliding_items, collision_codes


class GlobalPopOptSolver(_GlobalPopularityBase):
    """Global popularity bucket preference, resolved by the cost-optimal assignment."""

    name = "global_pop_opt"

    def _assign_group(self, colliding_items):
        local_size = max(self.effective_codebook_size_, len(colliding_items))
        return self._assign_opt_global_popularity_codes(
            colliding_items=colliding_items,
            preferred_codes=self.preferred_codes_,
            item_popularity=self.item_popularity_,
            local_size=local_size,
        )

    @staticmethod
    def _assign_opt_global_popularity_codes(colliding_items, preferred_codes,
                                            item_popularity, local_size):
        """Assign unique codes minimising the total squared deviation from preferred codes.

        Unlike the greedy ``_assign_nearest_free_global_popularity_codes``, this returns the
        globally optimal solution of

            min_{z}  sum_i (z_i - b_i)^2   s.t.  z_i pairwise distinct in {0, ..., local_size-1},

        where ``b_i`` is the item's global-popularity preferred code. This is a linear
        assignment between the group's items and the code pool with cost
        ``cost[i, c] = (c - b_i)^2``; it is solved exactly with
        ``scipy.optimize.linear_sum_assignment`` (the same Hungarian routine used by ZCR).
        The cost is convex in ``c``, so the optimal matching is monotone. Items are sorted
        by ``(preferred_code asc, -popularity, item_id)`` only to make the (rare) exact-tie
        resolution deterministic. Singleton groups keep their preferred code.
        """
        if local_size < len(colliding_items):
            raise ValueError(
                f"local_size={local_size} cannot fit {len(colliding_items)} colliding items"
            )

        colliding_items = sorted(
            colliding_items,
            key=lambda item_id: (
                int(preferred_codes[item_id]),
                -int(item_popularity[item_id]),
                item_id,
            ),
        )
        preferred = np.array(
            [min(int(preferred_codes[i]), local_size - 1) for i in colliding_items],
            dtype=np.int64,
        )
        if len(colliding_items) == 1:
            return colliding_items, [int(preferred[0])]

        codes = np.arange(local_size, dtype=np.int64)
        cost = (codes[None, :] - preferred[:, None]) ** 2  # (num_items, local_size)
        _, col_ind = linear_sum_assignment(cost)
        return colliding_items, col_ind.tolist()


class ZCRSolver(BaseCollisionSolver):
    """Zero-Collision Reassignment: overwrite the last code via balanced assignment.

    Groups items by their (L-1)-prefix and solves a balanced assignment between the
    colliding items and the last-level codebook centroids, overwriting the existing
    last code rather than appending a new token. Bounded by the last-level vocabulary
    size, so ``codebook_size`` / ``extend_codebook`` do not apply.
    """

    name = "zcr"
    _extends_codebook = False
    _apply_mode = "overwrite_last"
    required_side_info = ("quantizer", "embeddings")

    def _group_key(self, codes):
        return tuple(codes[:-1])

    def _fit_solver_state(self, item_codes, side_info):
        quantizer = side_info["quantizer"]
        embeddings = side_info["embeddings"]
        if quantizer is None or embeddings is None:
            raise ValueError(
                "solver='zcr' requires both quantizer and embeddings to be provided"
            )
        self.last_codebook_ = quantizer.codebooks_per_level()[-1]
        vocab_size = self.last_codebook_.shape[0]
        if self.max_collision_fact_ > vocab_size:
            raise ValueError(
                f"ZCR requires last-level codebook size >= {self.max_collision_fact_}; "
                f"got V={vocab_size}. Re-quantize with a larger last codebook."
            )
        self.residuals_ = quantizer.last_level_input_residuals(embeddings)

    def _assign_group(self, colliding_items):
        if len(colliding_items) == 1:
            return None
        collision_codes = self._zcr_assign_group(
            colliding_items, self.last_codebook_, self.residuals_,
        )
        return colliding_items, collision_codes

    @staticmethod
    def _zcr_assign_group(items, last_codebook, residuals):
        """Hungarian assignment of colliding items to last-level codewords.

        Builds the (n, V) squared-Euclidean cost matrix between per-item residuals
        ``r_i^(L-1)`` and last-level centroids, then solves a balanced assignment via
        ``scipy.optimize.linear_sum_assignment``. With n <= V the algorithm returns one
        unique code per item.
        """
        item_residuals = residuals[items]
        cost = cdist(item_residuals, last_codebook, metric="sqeuclidean")
        row_ind, col_ind = linear_sum_assignment(cost)
        # row_ind is the identity permutation (sorted ascending) for balanced n <= V,
        # so col_ind is already aligned with the input order of ``items``.
        return col_ind.tolist()


_SOLVER_REGISTRY = {
    "random": RandomSolver,
    "sequential": SequentialSolver,
    "ingroup_pop": InGroupPopSolver,
    "global_pop": GlobalPopSolver,
    "global_pop_opt": GlobalPopOptSolver,
    "residual": ResidualSolver,
    "zcr": ZCRSolver,
}


def get_collision_solver(name: str, codebook_size: int, extend_codebook: str = "global"):
    """Construct the collision solver registered under ``name``.

    ``name`` matches the Hydra ``quantization.collision_solver`` strings
    (``random``, ``sequential``, ``ingroup_pop``, ``global_pop``, ``global_pop_opt``,
    ``residual``, ``zcr``).
    """
    try:
        solver_cls = _SOLVER_REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown solver: {name!r}") from None
    return solver_cls(codebook_size=codebook_size, extend_codebook=extend_codebook)
