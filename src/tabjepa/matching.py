"""Experimental unconditional synthesis by matching masked JEPA predictions.

One training-sized batch at a time, assign each donor's next field once. Only
the already generated prefix is visible on *both* sides of the match. This
requires access to the training table and does not provide differential privacy.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch

from tabjepa.constraints import ConstraintEngine
from tabjepa.data.preprocessing import EncodedTable, TabularPreprocessor
from tabjepa.masking import corrupt_for_context
from tabjepa.models.jepa import TabJEPA
from tabjepa.schema import FeatureKind, FeatureRole, ValueState

def matching_blocks(schema):
    companions = {}
    for feature in schema.features:
        if feature.role == FeatureRole.DERIVED and feature.derived_from:
            companions.setdefault(feature.derived_from, []).append(feature.name)
    derived = {c for block in companions.values() for c in block}
    ordered = sorted(schema.features, key=lambda f: f.role == FeatureRole.TARGET)
    return tuple((f.name, *companions.get(f.name, [])) for f in ordered if f.name not in derived)


def _pair(
    query: np.ndarray, donor: np.ndarray, minimum: int, rng: np.random.Generator
) -> np.ndarray:
    """Approximate a coupling by splitting both clouds at the same ranks.

    Three power iterations estimate the leading direction of pooled variation.
    Prefer a gap shared by both projections, with a central cut for flat scores.
    Randomize ties before sorting, including when all predictions coincide.
    """
    result = np.empty(len(query), dtype=np.intp)

    def partition(left: np.ndarray, right: np.ndarray) -> None:
        n = len(left)
        if n < 2 * minimum:
            result[left] = rng.permutation(right)
            return
        pooled = np.concatenate((query[left], donor[right])).astype(np.float64)
        pooled -= pooled.mean(axis=0)
        direction = pooled[np.argmax(np.sum(pooled**2, axis=1))]
        for _ in range(3):
            direction = pooled.T @ (pooled @ direction)
            norm = np.linalg.norm(direction)
            if norm < 1e-14:
                result[left] = rng.permutation(right)
                return
            direction /= norm
        x, y = np.split(pooled @ direction, 2)
        a, b = np.argsort(x, kind="stable"), np.argsort(y, kind="stable")
        margin = max(minimum, n // 4)
        gaps = np.minimum(np.diff(x[a]), np.diff(y[b]))[margin - 1 : n - margin]
        cut = margin + int(gaps.argmax()) if gaps.max() > 1e-8 else n // 2
        partition(left[a[:cut]], right[b[:cut]])
        partition(left[a[cut:]], right[b[cut:]])

    partition(rng.permutation(len(query)), rng.permutation(len(donor)))
    return result


def _constrain_assignment(
    assignment: np.ndarray,
    query: np.ndarray,
    donor: np.ndarray,
    values: np.ndarray,
    upper: np.ndarray,
) -> None:
    """Swap assignments in place, keeping the marginal and missing mask fixed.

    Process tightest bounds first. Among swaps satisfying both rows, minimize
    the increase in squared matching cost. If none exists, the displaced value
    can still move again when we process the looser bound. For nested upper
    bounds, an empty eligible set proves infeasibility with fixed missingness.
    """
    assigned = values[assignment]
    limits = np.where(np.isnan(upper), np.inf, upper)
    available = np.isfinite(assigned)
    for i in np.argsort(limits, kind="stable"):
        available[i] = False
        if not assigned[i] > limits[i]:
            continue
        eligible = np.flatnonzero(available & (assigned <= limits[i]))
        if not len(eligible):
            raise ValueError("No feasible permutation for count bounds with fixed missingness")
        mutual = eligible[limits[eligible] >= assigned[i]]
        if len(mutual):
            eligible = mutual
        # The factor two in the cost difference is common to all candidates.
        delta = np.einsum(
            "ij,ij->i",
            query[i] - query[eligible],
            donor[assignment[i]] - donor[assignment[eligible]],
        )
        j = eligible[delta.argmin()]
        assignment[i], assignment[j] = assignment[j], assignment[i]
        assigned[i], assigned[j] = assigned[j], assigned[i]


@torch.inference_mode()
def _predictions(jepa: TabJEPA, table: EncodedTable, visible: list[int], target: int) -> np.ndarray:
    device = next(jepa.parameters()).device
    predictions = []
    for start in range(0, len(table.values), 256):
        values = torch.as_tensor(table.values[start : start + 256], device=device)
        states = torch.as_tensor(table.states[start : start + 256], device=device)
        hidden = torch.ones_like(states, dtype=torch.bool)
        hidden[:, visible] = False
        context = corrupt_for_context(values, states, hidden)
        memory, padding = jepa.encode_online(*context, hidden_features=hidden)
        predicted, _ = jepa.predict_targets(memory, padding)
        predictions.append(predicted[:, target].cpu().numpy())
    return np.concatenate(predictions)


def _raw_prefix(
    preprocessor: TabularPreprocessor, table: EncodedTable, visible: list[int]
) -> np.ndarray:
    """Control with identical matching and one-hot/quantile prefix features."""
    blocks = []
    for i in visible:
        column = table.values[:, i]
        if preprocessor.schema.features[i].is_discrete:
            size = preprocessor.cardinality(table.columns[i])
            blocks.append(np.eye(size, dtype=np.float32)[column.astype(int)])
        else:
            blocks.append(column[:, None])
        blocks.append(table.states[:, i, None])
    return np.column_stack(blocks)


def _smooth_continuous(
    values: np.ndarray, states: np.ndarray, zero: float, rng: np.random.Generator
) -> None:
    """Perturb ranks within each sign, reflecting at endpoints and keeping zeros."""
    observed = states == ValueState.OBSERVED
    for side in (values < zero, values > zero):
        indices = np.flatnonzero(observed & side)
        n = len(indices)
        if n < 2:
            continue
        indices = indices[np.argsort(values[indices])]
        ranks = np.arange(n)
        shifted = ranks + rng.uniform(-np.sqrt(n), np.sqrt(n), n)
        shifted = (n - 1) - np.abs(shifted % (2 * (n - 1)) - (n - 1))
        values[indices] = np.interp(shifted, ranks, values[indices])


class PredictiveMatcher:
    """A frozen JEPA predictor plus a training-only empirical decoder.

    Blocks contain a source followed by any deterministic companions (e.g.
    category and code). They must partition the schema. Pass jepa=None for the
    raw-prefix ablation. Keep the fitted object private, like its input data.
    """

    def __init__(
        self,
        jepa: TabJEPA | None,
        preprocessor: TabularPreprocessor,
        train: pd.DataFrame,
        blocks: Sequence[Sequence[str]],
        *,
        minimum: int = 12,
        count_bounds: Mapping[str, Callable[[pd.DataFrame], pd.Series]] | None = None,
    ):
        schema = preprocessor.schema
        if minimum < 2 or len(train) < minimum:
            raise ValueError("minimum must be between 2 and the number of training rows")
        if jepa is not None and jepa.training:
            raise ValueError("Put the JEPA predictor in eval mode before fitting")
        names = [name for block in blocks for name in block]
        if any(not block for block in blocks) or sorted(names) != sorted(schema.column_names):
            raise ValueError("Nonempty blocks must partition the schema exactly once")
        if len(blocks) < 2:
            raise ValueError("At least two blocks are required")
        for source, *companions in blocks:
            for name in companions:
                counts = train.groupby(source, dropna=False)[name].nunique(dropna=False)
                if (counts > 1).any():
                    raise ValueError(f"{name} is not determined by {source} on training data")
        self.jepa = jepa
        self.preprocessor = preprocessor
        self.minimum = minimum
        self.train = preprocessor.transform(train)
        self._source = train.loc[:, schema.column_names].copy()
        self.bounds = dict(count_bounds or {})
        for name in self.bounds:
            if (
                name not in [b[0] for b in blocks[1:]]
                or schema.feature(name).kind != FeatureKind.COUNT
            ):
                raise ValueError("Only count fields leading a noninitial block can have bounds")
        decoded = preprocessor.inverse_transform(self.train)
        self.counts = {k: decoded[k].to_numpy(dtype=float, na_value=np.nan) for k in self.bounds}
        self.blocks = [[schema.column_names.index(name) for name in block] for block in blocks]
        self.keys = {}
        visible = []
        for block in self.blocks:
            if visible:
                self.keys[block[0]] = self._keys(self.train, visible, block[0])
            visible.extend(block)

    def _keys(self, table: EncodedTable, visible: list[int], target: int) -> np.ndarray:
        if self.jepa is None:
            return _raw_prefix(self.preprocessor, table, visible)
        return _predictions(self.jepa, table, visible, target)

    def _batch(self, rng: np.random.Generator) -> pd.DataFrame:
        train = self.train
        sample = EncodedTable(
            np.zeros_like(train.values),
            np.full_like(train.states, ValueState.ARTIFICIAL_MASK),
            train.columns,
        )
        visible = []
        for block in self.blocks:
            if visible:
                query = self._keys(sample, visible, block[0])
                donors = _pair(query, self.keys[block[0]], self.minimum, rng)
                name = train.columns[block[0]]
                if name in self.bounds:
                    prefix = self.preprocessor.inverse_transform(sample).iloc[:, visible]
                    upper = self.bounds[name](prefix).to_numpy(dtype=float, na_value=np.nan)
                    _constrain_assignment(
                        donors, query, self.keys[block[0]], self.counts[name], upper
                    )
            else:
                donors = rng.permutation(len(train.values))
            for i in block:
                sample.values[:, i] = train.values[donors, i]
                sample.states[:, i] = train.states[donors, i]
                feature = self.preprocessor.schema.features[i]
                if feature.kind == FeatureKind.CONTINUOUS:
                    zero = self.preprocessor.encoded_numeric_value(feature.name, 0.0)
                    _smooth_continuous(sample.values[:, i], sample.states[:, i], zero, rng)
            visible.extend(block)
        return self.preprocessor.inverse_transform(sample)

    def sample(self, rows: int, seed: int) -> pd.DataFrame:
        """Generate full random permutations and truncate the last one."""
        if rows < 1:
            raise ValueError("rows must be positive")
        rng = np.random.default_rng(seed)
        batches = [self._batch(rng) for _ in range(0, rows, len(self.train.values))]
        frame = pd.concat(batches, ignore_index=True).iloc[:rows].copy()
        engine = ConstraintEngine(self.preprocessor.schema, self.preprocessor)
        frame, _ = engine.validate_and_repair(frame, reject_unresolved=True)
        return frame

    def sample_screened(self, rows: int, seed: int, max_extra_batches: int = 10):
        """Filter unresolved hard violations and exact training copies after repairs."""
        from tabjepa.evaluation import _match_keys, _normalize_frame

        if rows < 1 or max_extra_batches < 0:
            raise ValueError("Expected positive rows and a nonnegative retry budget")
        rng = np.random.default_rng(seed)
        schema = self.preprocessor.schema
        engine = ConstraintEngine(schema, self.preprocessor)
        known = _match_keys(_normalize_frame(self._source, schema, "train"))
        selected = []
        remaining = rows
        size = len(self._source)
        batches = (rows + size - 1) // size
        for index in range(batches + max_extra_batches):
            batch, _ = engine.validate_and_repair(self._batch(rng), reject_unresolved=False)
            invalid = engine.hard_violation_rows(engine.violation_masks(batch), size)
            keys = _match_keys(_normalize_frame(batch, schema, "proposal"))
            keep = np.flatnonzero(~invalid & ~keys.isin(known))[:remaining]
            selected.append(batch.iloc[keep])
            remaining -= len(keep)
            if not remaining:
                rejected = int(index * size + keep[-1] + 1 - rows)
                return pd.concat(selected, ignore_index=True), rejected
        raise RuntimeError("Too few valid non-copy proposals within the matching retry budget")
