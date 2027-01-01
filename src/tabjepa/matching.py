"""Prediction-space assignment and post-repair screening over private training donors."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import euclidean_distances

from tabjepa.canonical import canonical_key
from tabjepa.constraints import (
    ConstraintEngine,
    conditional_missing_violation,
    derived_mapping_mismatch,
    mapped_values,
)
from tabjepa.data.dates import numeric_values
from tabjepa.data.preprocessing import EncodedTable, TabularPreprocessor
from tabjepa.evaluation import _match_keys, _normalize_frame
from tabjepa.masking import corrupt_for_context
from tabjepa.models.jepa import PredictiveEncoder
from tabjepa.schema import FeatureKind, FeatureRole, ValueState


def matching_blocks(schema):
    """Default to schema order with deterministic companions and targets last."""
    companions = {}
    for feature in schema.features:
        if feature.role == FeatureRole.DERIVED and feature.derived_from:
            companions.setdefault(feature.derived_from, []).append(feature.name)
    derived = {c for block in companions.values() for c in block}
    ordered = sorted(schema.features, key=lambda f: f.role == FeatureRole.TARGET)
    return tuple((f.name, *companions.get(f.name, [])) for f in ordered if f.name not in derived)


def resolve_plan(schema, train: pd.DataFrame, options: dict) -> dict:
    limits = {
        "minimum_group_size": (12, 2),
        "neighbors": (12, 1),
        "key_cache_mb": (256, 0),
        "max_extra_batches": (10, 0),
    }
    if not isinstance(options, dict) or options.keys() - limits.keys() - {"blocks"}:
        raise ValueError("Invalid matching options")
    plan = {}
    for key, (default, minimum) in limits.items():
        value = options.get(key, default)
        if type(value) is not int or value < minimum:
            raise ValueError(f"matching.{key} must be an integer >= {minimum}")
        plan[key] = value
    blocks = options.get("blocks", matching_blocks(schema))
    if (
        not isinstance(blocks, (tuple, list))
        or not all(
            isinstance(b, (tuple, list)) and b and all(isinstance(n, str) for n in b)
            for b in blocks
        )
        or sorted(n for b in blocks for n in b) != sorted(schema.column_names)
    ):
        raise ValueError("Nonempty blocks must partition the schema exactly once")
    if len(train) < 2:
        raise ValueError("Matching needs at least two training donors")
    for source, *companions in blocks:
        for name in companions:
            counts = train.groupby(source, dropna=False)[name].nunique(dropna=False)
            if (counts > 1).any():
                raise ValueError(f"{name} is not determined by {source} on training data")
    for f in schema.features:
        if f.derived_from and not any(b[0] == f.derived_from and f.name in b for b in blocks):
            raise ValueError(f"Group {f.name} with its source {f.derived_from}")
    plan["blocks"] = [list(b) for b in blocks]
    return plan


@dataclass
class GenerationReport:
    mode: str
    seed: int
    rows: int
    donors: int
    plan: dict
    batches: int = 0
    proposals: int = 0
    rejected_hard: int = 0
    rejected_copies: int = 0
    training_matches: int = 0
    source_exclusions: int = 0
    repairs: dict = field(default_factory=dict)
    hard_violations: dict = field(default_factory=dict)
    donor_usage: dict = field(default_factory=dict)
    eligibility: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    method: str = "matching"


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
        del pooled, direction
        partition(left[a[:cut]], right[b[:cut]])
        partition(left[a[cut:]], right[b[cut:]])

    partition(rng.permutation(len(query)), rng.permutation(len(donor)))
    return result


class InfeasiblePermutation(ValueError):
    """The fixed pattern of missing entries prevents any valid permutation."""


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
            raise InfeasiblePermutation(
                "No feasible permutation for count bounds with fixed missingness"
            )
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
def _predictions(
    jepa: PredictiveEncoder, table: EncodedTable, visible: list[int], target: int
) -> np.ndarray:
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
        predictions.append(predicted[:, target].contiguous().cpu().numpy().copy())
    return np.concatenate(predictions)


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


def _years(frame, schema, name):
    days = numeric_values(frame[name], schema.feature(name))
    return pd.to_datetime(days, unit="D", errors="coerce").dt.year


class PredictiveMatcher:
    """Frozen predictor plus private donors. Cache only within this fitted instance."""

    def __init__(
        self,
        jepa: PredictiveEncoder,
        preprocessor: TabularPreprocessor,
        train: pd.DataFrame,
        blocks=None,
        *,
        source_ids=None,
        provenance=None,
        **options,
    ):
        if jepa.training:
            raise ValueError("Put the JEPA predictor in eval mode before fitting")
        self.schema = preprocessor.schema
        if blocks is not None:
            options["blocks"] = blocks
        self.plan = resolve_plan(self.schema, train, options)
        self.jepa = jepa
        self.preprocessor = preprocessor
        self.train = preprocessor.transform(train)
        self.size = len(train)
        self.source_ids = pd.Index(train.index if source_ids is None else source_ids)
        if not self.source_ids.is_unique or len(self.source_ids) != self.size:
            raise ValueError("Expected one unique source ID per donor")
        self.provenance = provenance or {}
        self.engine = ConstraintEngine(self.schema, preprocessor)
        self.known = _match_keys(_normalize_frame(train, self.schema, "train"))
        self.donors = preprocessor.inverse_transform(self.train)
        # Preserve physical observations even when quantile knots approximate the inverse.
        for feature in self.schema.features:
            if feature.is_numeric:
                self.donors[feature.name] = train[feature.name].reset_index(drop=True)
        self.blocks = [[self.train.columns.index(n) for n in b] for b in self.plan["blocks"]]
        self.cache = OrderedDict()
        self.cache_bytes = 0

    def _keys(self, visible, target):
        key = (tuple(sorted(visible)), target)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        array = _predictions(self.jepa, self.train, list(key[0]), target)
        budget = self.plan["key_cache_mb"] * 1024**2
        if array.nbytes <= budget:
            while self.cache_bytes + array.nbytes > budget:
                self.cache_bytes -= self.cache.popitem(last=False)[1].nbytes
            self.cache[key] = array
            self.cache_bytes += array.nbytes
        return array

    def _logistic_ineligibility(self, unconditional):
        """Use the same eligibility checks for automatic and explicit matching."""
        if not unconditional:
            return "Logistic matching requires unconditional generation"
        targets = [i for i, f in enumerate(self.schema.features) if f.role == FeatureRole.TARGET]
        if len(targets) != 1 or self.blocks[-1] != targets or len(self.blocks) < 2:
            return "Logistic matching requires one standalone target as the final block"
        target = targets[0]
        if (
            not self.schema.features[target].is_discrete
            or not np.all(self.train.states[:, target] == ValueState.OBSERVED)
            or len(np.unique(self.train.values[:, target])) != 2
        ):
            return "Logistic matching requires a fully observed binary training target"
        return None

    def _fit_target_projection(self):
        """Fit once per generation call, using only masked keys and training labels."""
        target = self.blocks[-1][0]
        labels = self.train.values[:, target]
        visible = [i for i in range(len(self.train.columns)) if i != target]
        keys = self._keys(visible, target)
        model = LogisticRegression(class_weight="balanced", max_iter=1000).fit(keys, labels)
        return model, model.decision_function(keys)[:, None]

    def _batch(self, rng, projection=None):
        """One permutation per block, prior to screening or truncation."""
        train = self.train
        sample = EncodedTable(
            np.zeros_like(train.values),
            np.full_like(train.states, ValueState.ARTIFICIAL_MASK),
            train.columns,
        )
        visible = []
        assignments = {}
        fixed = pd.DataFrame(index=range(self.size))
        for block in self.blocks:
            target = block[0]
            name = train.columns[target]
            if visible:
                query = _predictions(self.jepa, sample, visible, target)
                if projection is not None and block == self.blocks[-1]:
                    model, keys = projection
                    query = model.decision_function(query)[:, None]
                else:
                    keys = self._keys(visible, target)
                donors = self._permutation(name, query, keys, fixed, rng)
                upper = self._count_limit(name, fixed)
                if upper is not None:
                    values = self.donors[name].to_numpy(dtype=float, na_value=np.nan)
                    try:
                        _constrain_assignment(donors, query, keys, values, upper)
                    except InfeasiblePermutation:
                        # Missing assignments can make a permutation infeasible.
                        # The final hard screen rejects any remaining violations.
                        pass
            else:
                donors = rng.permutation(self.size)
            assignments[name] = donors
            for i in block:
                feature = self.schema.features[i]
                sample.values[:, i] = train.values[donors, i]
                sample.states[:, i] = train.states[donors, i]
                if feature.kind == FeatureKind.CONTINUOUS and len(block) == 1:
                    zero = self.preprocessor.encoded_numeric_value(feature.name, 0.0)
                    _smooth_continuous(sample.values[:, i], sample.states[:, i], zero, rng)
                else:
                    fixed[feature.name] = (
                        self.donors[feature.name].iloc[donors].reset_index(drop=True)
                    )
            visible.extend(block)
        frame = self.preprocessor.inverse_transform(sample)
        for name in fixed:
            frame[name] = fixed[name]
        return frame, assignments

    def _permutation(self, name, query, keys, frame, rng):
        """Align structural nulls with their triggers when the two counts agree."""
        minimum = self.plan["minimum_group_size"]
        for rule in self.schema.constraints:
            p = rule.parameters
            if (
                rule.kind != "conditional_missing"
                or rule.severity != "hard"
                or not p.get("exclusive")
                or p["target"] != name
                or p["if"]["column"] not in frame
            ):
                continue
            source = frame[p["if"]["column"]]
            required = source.eq(p["if"]["equals"]).fillna(False).to_numpy(dtype=bool)
            absent = self.donors[name].isna().to_numpy()
            if required.sum() != absent.sum() or source.isna().any():
                continue
            result = np.empty(self.size, dtype=np.intp)
            for side in (True, False):
                rows = np.flatnonzero(required == side)
                pool = np.flatnonzero(absent == side)
                result[rows] = pool[_pair(query[rows], keys[pool], minimum, rng)]
            return result
        return _pair(query, keys, minimum, rng)

    def _count_limit(self, name, frame):
        upper = None
        for rule in self.schema.constraints:
            if rule.kind != "year_sum_limit" or rule.severity != "hard":
                continue
            p = rule.parameters
            others = set(p["columns"]) - {name}
            if name not in p["columns"] or not (others | {p["date"]}) <= set(frame):
                continue
            limit = _years(frame, self.schema, p["date"])
            for other in others:
                limit = limit - pd.to_numeric(frame[other])
            bound = limit.to_numpy(dtype=float, na_value=np.nan)
            upper = bound if upper is None else np.fmin(upper, bound)
        return upper

    def _eligibility(self, sample, frame, names, imputation):
        """Yield one boolean donor vector per request, with all fixed fields visible."""
        # Compile only rules that become decidable at this step.
        filters = []
        for name in names:
            if name in frame:
                column = sample.columns.index(name)
                if self.schema.feature(name).is_discrete:
                    # Compare fitted IDs, so a code read as an integer matches its string label.
                    donor = pd.Series(self.train.values[:, column])
                    filters.append((sample.values[:, column], donor.eq))
                else:
                    donor = self.donors[name]
                    filters.append(
                        (frame[name], lambda x, d=donor: d.isna() if pd.isna(x) else d.eq(x))
                    )
        for rule in self.schema.constraints:
            if rule.severity != "hard":
                continue
            p = rule.parameters
            if rule.kind in {"conditional_missing", "derived_mapping"}:
                missing = rule.kind == "conditional_missing"
                source = p["if"]["column"] if missing else p["source"]
                target = p["target"]
                if source in names and target in names:
                    # This pair comes from a single verified block.
                    continue
                check = conditional_missing_violation if missing else derived_mapping_mismatch
                if not missing and not p.get("exclusive"):
                    mapping = p["mapping"]
                    if source in frame and target in names and target not in frame:
                        expected = mapped_values(frame[source], mapping)
                        filters.append(
                            (expected, lambda x, d=self.donors[target]: d.eq(x) | pd.isna(x))
                        )
                    if target in frame and source in names and source not in frame:
                        expected = mapped_values(self.donors[source], mapping)
                        filters.append((frame[target], lambda x, d=expected: d.isna() | d.eq(x)))
                    continue
                if source in frame and target in names and target not in frame:
                    filters.append(
                        (
                            frame[source],
                            lambda x, p=p, t=target, fn=check: (
                                ~fn(p, pd.Series(x, index=self.donors.index), self.donors[t])
                            ),
                        )
                    )
                if target in frame and source in names and source not in frame:
                    filters.append(
                        (
                            frame[target],
                            lambda x, p=p, s=source, fn=check: (
                                ~fn(p, self.donors[s], pd.Series(x, index=self.donors.index))
                            ),
                        )
                    )
            elif rule.kind == "ordering":
                for name in set(names).intersection(p["columns"]) - set(frame):
                    donor = numeric_values(self.donors[name], self.schema.feature(name))
                    for other in set(frame).intersection(p["columns"]):
                        lower = p["columns"].index(other) < p["columns"].index(name)
                        values = numeric_values(frame[other], self.schema.feature(other))
                        filters.append(
                            (
                                values,
                                lambda x, d=donor, lo=lower: (
                                    d.isna() | pd.isna(x) | (d.ge(x) if lo else d.le(x))
                                ),
                            )
                        )
            elif (
                rule.kind == "year_sum_limit"
                and p["date"] in names
                and set(p["columns"]) <= set(frame)
            ):
                years = _years(self.donors, self.schema, p["date"])
                sums = frame[p["columns"]].apply(pd.to_numeric).sum(axis=1, skipna=False)
                filters.append((sums, lambda x, d=years: d.isna() | pd.isna(x) | d.ge(x)))
        for name in set(names) - set(frame):
            limit = self._count_limit(name, frame)
            if limit is not None:
                filters.append(
                    (limit, lambda x, d=self.donors[name]: d.isna() | pd.isna(x) | d.le(x))
                )
        # Prefer observed imputations. A structural absence can be the only valid answer.
        observed = (
            self.donors[list(set(names) - set(frame))].notna().all(axis=1).to_numpy()
            if imputation
            else None
        )
        for row in range(len(frame)):
            eligible = np.ones(self.size, dtype=bool)
            for values, check in filters:
                eligible &= check(values[row]).fillna(False).to_numpy(dtype=bool)
            yield eligible, observed

    def _nearest(self, sample, frame, visible, block, excluded, rng, imputation, positions, report):
        target = next(i for i in block if i not in visible)
        names = [sample.columns[i] for i in block]
        support = report.eligibility.setdefault(
            names[0], {"minimum_eligible": self.size, "below_neighbors": 0, "requests": 0}
        )
        eligible_rows = self._eligibility(sample, frame, names, imputation)
        assignments = np.empty(len(frame), dtype=np.intp)
        if visible:
            query = _predictions(self.jepa, sample, visible, target)
            keys = self._keys(visible, target)
        # Bound working memory even when the request contains many identical masks.
        chunk = max(1, min(256, 4_000_000 // self.size))
        for start in range(0, len(frame), chunk):
            end = min(start + chunk, len(frame))
            if visible:
                distances = euclidean_distances(query[start:end], keys, squared=True)
            for row in range(start, end):
                eligible, observed = next(eligible_rows)
                if excluded[row] >= 0:
                    eligible[excluded[row]] = False
                if observed is not None and (eligible & observed).any():
                    eligible &= observed
                ids = np.flatnonzero(eligible)
                if not len(ids):
                    raise ValueError(
                        f"No eligible training donor for {names} at request position {positions[row]}. Check fixed values, source exclusions and support."
                    )
                support["requests"] += 1
                support["minimum_eligible"] = min(support["minimum_eligible"], len(ids))
                support["below_neighbors"] += int(len(ids) < self.plan["neighbors"])
                k = min(self.plan["neighbors"], len(ids))
                if visible and k < len(ids):
                    # Include ties at the boundary to avoid preferring early source rows.
                    d = distances[row - start, ids]
                    cutoff = np.partition(d, k - 1)[k - 1]
                    ids = ids[d <= cutoff]
                assignments[row] = rng.choice(ids)
        return assignments

    def _conditional(self, batch, positions, mask, excluded, rng, imputation, report):
        visible = np.flatnonzero(mask).tolist()
        sample = EncodedTable(
            batch.encoded.values[positions].copy(),
            batch.encoded.states[positions].copy(),
            self.train.columns,
        )
        frame = batch.frame.iloc[positions].reset_index(drop=True)[
            [sample.columns[i] for i in visible]
        ]
        assignments = {}
        for block in self.blocks:
            if all(i in visible for i in block):
                # A fixed deterministic pair must agree even without a YAML rule.
                if len(block) > 1:
                    names = [sample.columns[i] for i in block]
                    known = self.donors[names].apply(lambda s: s.map(canonical_key))
                    fixed = frame[names].apply(lambda s: s.map(canonical_key))
                    source = names[0]
                    invalid = fixed[source].isin(known[source]) & ~pd.MultiIndex.from_frame(
                        fixed
                    ).isin(pd.MultiIndex.from_frame(known))
                    if invalid.any():
                        raise ValueError(f"Inconsistent fixed companion values for {names}")
                continue
            donors = self._nearest(
                sample, frame, visible, block, excluded, rng, imputation, positions, report
            )
            assignments[sample.columns[block[0]]] = donors
            for i in block:
                if i in visible:
                    continue
                sample.values[:, i] = self.train.values[donors, i]
                sample.states[:, i] = self.train.states[donors, i]
                name = sample.columns[i]
                frame[name] = self.donors[name].iloc[donors].reset_index(drop=True)
                visible.append(i)
        return frame[self.schema.column_names], assignments

    def generate(self, batch, seed, *, imputation=False, source_ids=None, target_matching="auto"):
        """The sole export path. Screen after all repairs and retry only pending rows."""
        rows = len(batch.mask)
        unconditional = not imputation and not batch.mask.any()
        mode = "imputation" if imputation else "unconditional" if unconditional else "conditional"
        rng = np.random.default_rng(seed)
        if target_matching in ("auto", "logistic"):
            reason = self._logistic_ineligibility(unconditional)
            if reason and target_matching == "logistic":
                raise ValueError(reason)
            target_matching = "vector" if reason else "logistic"
        elif target_matching != "vector":
            raise ValueError(f"Unknown target matching mode: {target_matching!r}")
        plan = {**self.plan, "target_matching": target_matching}
        report = GenerationReport(mode, seed, rows, self.size, plan, provenance=self.provenance)
        projection = self._fit_target_projection() if target_matching == "logistic" else None
        # Observed open-vocabulary cells may be novel. Generated values still
        # come from the fitted training vocabulary.
        engine = ConstraintEngine(self.schema) if imputation else self.engine
        excluded = np.full(rows, -1)
        if source_ids is not None:
            if len(source_ids) != rows:
                raise ValueError("Expected one source ID per request")
            excluded = self.source_ids.get_indexer(source_ids)
            report.source_exclusions = int((excluded >= 0).sum())
        usage = {}
        results = []
        masks, groups = np.unique(batch.mask, axis=0, return_inverse=True)
        for group, mask in enumerate(masks):
            pending = np.flatnonzero(groups == group)
            attempts = (len(pending) + self.size - 1) // self.size if unconditional else 1
            for _ in range(attempts + self.plan["max_extra_batches"]):
                frame, chosen = (
                    self._batch(rng, projection)
                    if unconditional
                    else self._conditional(
                        batch, pending, mask, excluded[pending], rng, imputation, report
                    )
                )
                locked = [n for n, keep in zip(self.train.columns, mask) if keep]
                frame, validation = engine.validate_and_repair(frame, immutable_columns=locked)
                checks = engine.violation_masks(frame)
                invalid = engine.hard_violation_rows(checks, len(frame))
                copies = _match_keys(_normalize_frame(frame, self.schema, "proposal")).isin(
                    self.known
                )
                keep = np.flatnonzero(~invalid & (~copies | imputation))[: len(pending)]
                report.batches += 1
                report.proposals += len(frame)
                report.rejected_hard += int(invalid.sum())
                report.training_matches += int(copies[keep].sum())
                if not imputation:
                    report.rejected_copies += int((~invalid & copies).sum())
                for counts, updates in [
                    (report.repairs, validation.repairs),
                    (report.hard_violations, validation.unresolved_hard_violations),
                ]:
                    for key, value in updates.items():
                        if value:
                            counts[key] = counts.get(key, 0) + value
                for key, ids in chosen.items():
                    if key not in usage:
                        usage[key] = np.zeros(self.size, dtype=np.int64)
                    np.add.at(usage[key], ids[keep], 1)
                accepted = frame.iloc[keep].copy()
                accepted.index = pending[: len(keep)] if unconditional else pending[keep]
                if len(accepted):
                    results.append(accepted)
                pending = np.delete(pending, keep) if not unconditional else pending[len(keep) :]
                if not len(pending):
                    break
            if len(pending):
                raise RuntimeError(
                    f"Matching retry budget exhausted for {len(pending)} rows. "
                    f"Hard violations: {report.hard_violations}, exact copies: {report.rejected_copies}. "
                    "Check constraints and training support."
                )
        report.donor_usage = {
            key: {
                "assignments": int(v.sum()),
                "distinct": int(np.count_nonzero(v)),
                "maximum_uses": int(v.max()),
            }
            for key, v in usage.items()
        }
        # Concatenate one column at a time so an all-null group participates
        # in dtype inference even when another group has observed values.
        if len(results) == 1:
            completed = results[0]
        else:
            completed = pd.DataFrame(
                {name: pd.concat([part[name] for part in results]) for name in self.train.columns}
            )
        return completed.sort_index(), report
