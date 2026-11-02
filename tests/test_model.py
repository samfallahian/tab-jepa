from __future__ import annotations

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from tabjepa.constraints import ConstraintEngine, ConstraintViolationError
from tabjepa.data.metadata import DatasetMetadata
from tabjepa.data.preprocessing import TabularPreprocessor
from tabjepa.masking import MaskingConfig, MaskSampler
from tabjepa.models.decoders import MixtureLogisticHead
from tabjepa.models.model import TabJEPAFlowModel
from tabjepa.schema import ConstraintSpec, DatasetSchema, FeatureKind, FeatureSpec, ValueState
from tabjepa.synthesis import (
    _resample_failing_rows,
    _sampling_device,
    complete_rows,
    encode_conditions,
    encode_imputation,
    impute,
    synthesize,
)


def _model_config() -> dict:
    return {
        "embedding_dim": 32,
        "context_layers": 1,
        "predictor_layers": 1,
        "flow_layers": 1,
        "attention_heads": 4,
        "feedforward_multiplier": 2,
        "dropout": 0.0,
        "numerical_rbf_bins": 8,
        "continuous_mixture_components": 2,
        "relationship_bias_strength": 0.1,
    }


class _DeviceStub:
    def __init__(self, device: str) -> None:
        self.device = torch.device(device)

    def parameters(self):
        yield SimpleNamespace(device=self.device)


def test_sampling_device_accepts_default_and_concrete_backend_spellings() -> None:
    model = _DeviceStub("mps:0")

    assert _sampling_device(model, torch.device("mps")) == torch.device("mps:0")


def test_sampling_device_rejects_a_different_concrete_device() -> None:
    model = _DeviceStub("cuda:0")

    with pytest.raises(ValueError, match="cuda:1.*cuda:0"):
        _sampling_device(model, torch.device("cuda:1"))


def test_model_losses_backward_and_sample(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    encoded = preprocessor.transform(adult_frame)
    values = torch.from_numpy(encoded.values[:4])
    states = torch.from_numpy(encoded.states[:4])
    relationships = torch.eye(len(schema.features))
    model = TabJEPAFlowModel(schema, preprocessor, relationships, _model_config())
    mask = MaskSampler(schema, MaskingConfig()).sample(values)

    representation = model.representation_losses(values, states, mask)
    assert set(representation) == {
        "jepa",
        "decode_numeric",
        "decode_categorical",
        "missing",
        "constraint",
    }
    assert torch.isfinite(representation["constraint"])
    assert representation["constraint"] >= 0
    # Both families are now negative log *probabilities*, so neither can go below
    # zero and cancel the other out.
    assert representation["decode_numeric"] >= 0
    assert representation["decode_categorical"] >= 0
    representation_total = sum(representation.values())
    assert torch.isfinite(representation_total)
    representation_total.backward()

    model.zero_grad(set_to_none=True)
    flow = model.flow_loss(values, states, mask, backbone_grad=False)
    assert torch.isfinite(flow)
    flow.backward()

    model.eval()
    sampled_values, sampled_states = model.sample_unconditional(3, torch.device("cpu"), 2)
    assert sampled_values.shape == (3, len(schema.features))
    assert sampled_states.shape == sampled_values.shape
    assert np.isfinite(sampled_values.numpy()).all()


def test_collapse_diagnostics_are_reported_on_request(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    encoded = preprocessor.transform(adult_frame)
    values = torch.from_numpy(encoded.values)
    states = torch.from_numpy(encoded.states)
    model = TabJEPAFlowModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    ).eval()
    mask = torch.ones_like(states, dtype=torch.bool)

    with torch.no_grad():
        metrics = model.representation_losses(values, states, mask, diagnostics=True)

    assert {"target_std", "target_rank"} <= set(metrics)
    assert metrics["target_std"] > 0
    # Effective rank lives in [1, embedding_dim] for anything that has not collapsed.
    assert 1.0 <= float(metrics["target_rank"]) <= _model_config()["embedding_dim"]


def test_numeric_bins_tile_the_encoded_axis_and_bound_the_loss(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """The decode bin of one knot must end exactly where the next one starts.

    Overlapping bins would let a broad mixture component cover a tied value and its
    neighbours at once, which removes the incentive to reproduce the tie's mass --
    the whole point of the discretized likelihood. Non-overlap also keeps every bin
    probability at or below one, which is what bounds the loss below by zero.
    """

    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    knots = torch.from_numpy(preprocessor.encoded_quantile_knots("hours-per-week"))
    head = MixtureLogisticHead(8, 3, zero_inflated=False, quantile_knots=knots)

    lower, upper = head.bin_edges(knots.float())

    assert torch.allclose(upper[:-1], lower[1:], atol=1e-6)
    assert float(lower[0]) == pytest.approx(-1.0)
    assert float(upper[-1]) == pytest.approx(1.0)

    generator = torch.Generator().manual_seed(11)
    hidden = torch.randn((knots.numel(), 8), generator=generator) * 3.0
    losses = head.negative_log_likelihood(hidden, knots.float(), zero_value=0.0)

    assert torch.isfinite(losses).all()
    assert float(losses.min()) >= 0.0


def _rejection_schema() -> DatasetSchema:
    return DatasetSchema(
        name="toy",
        features=(
            FeatureSpec(name="tag", kind=FeatureKind.COUNT, lower=0, upper=10**9),
            FeatureSpec(name="c", kind=FeatureKind.CATEGORICAL, categories=("A", "B")),
        ),
        constraints=(),
    )


def _repair_with(engine: ConstraintEngine):
    def repair(drawn: pd.DataFrame, pending: np.ndarray) -> pd.DataFrame:
        repaired, _ = engine.validate_and_repair(drawn, reject_unresolved=False)
        return repaired

    return repair


def test_rejection_sampling_keeps_valid_rows_and_redraws_only_the_failures() -> None:
    engine = ConstraintEngine(_rejection_schema())
    generator = np.random.default_rng(3)
    drawn_sizes: list[int] = []

    def draw(pending: np.ndarray) -> pd.DataFrame:
        drawn_sizes.append(len(pending))
        # "bad" is outside the declared support, so no repair rule can fix it.
        category = generator.choice(["A", "bad"], size=len(pending), p=[0.75, 0.25])
        return pd.DataFrame({"tag": pd.array(pending, dtype="Int64"), "c": category})

    frame, report = _resample_failing_rows(engine, 400, 10, draw, _repair_with(engine))

    assert len(frame) == 400
    # Every row is back in its original position, and no invalid row survived.
    assert frame["tag"].tolist() == list(range(400))
    assert set(frame["c"]) == {"A"}
    assert not report.unresolved_hard_violations
    assert report.rejection_attempts == len(drawn_sizes) - 1
    assert drawn_sizes[0] == 400
    # The failing subset shrinks; the old behaviour redrew all 400 every time.
    assert all(
        later < earlier for earlier, later in pairwise(drawn_sizes)
    )


def test_rejection_sampling_reports_the_rows_it_could_not_resolve() -> None:
    engine = ConstraintEngine(_rejection_schema())

    def draw(pending: np.ndarray) -> pd.DataFrame:
        # Odd rows are permanently invalid, so no attempt budget can rescue them.
        category = np.where(np.asarray(pending) % 2 == 0, "A", "bad")
        return pd.DataFrame({"tag": pd.array(pending, dtype="Int64"), "c": category})

    with pytest.raises(ConstraintViolationError) as captured:
        _resample_failing_rows(engine, 10, 2, draw, _repair_with(engine))

    report = captured.value.report
    assert report.rows == 10
    assert report.unresolved_hard_violations == {"c_support": 5}
    assert report.rejection_attempts == 2


def test_rejection_sampling_removes_exclusive_mapping_breaks_without_moving_the_flag() -> None:
    """ """

    schema = DatasetSchema(
        name="toy_paid",
        features=(
            FeatureSpec(name="flag", kind=FeatureKind.BOOLEAN, categories=("NO", "YES")),
            FeatureSpec(name="paid", kind=FeatureKind.CONTINUOUS, lower=0, decimal_places=2),
        ),
        constraints=(
            ConstraintSpec(
                name="unpaid_has_zero",
                kind="derived_mapping",
                parameters={
                    "source": "flag", "target": "paid", "exclusive": True,
                    "mapping": {"NO": 0},
                },
            ),
        ),
    )
    engine = ConstraintEngine(schema)
    generator = np.random.default_rng(5)

    def draw(pending: np.ndarray) -> pd.DataFrame:
        flag = generator.choice(["NO", "YES"], size=len(pending), p=[0.1, 0.9])
        # An independent 30% zero atom, like the zero-inflated head.
        paid = np.where(
            generator.random(len(pending)) < 0.3, 0.0, generator.uniform(100, 900, len(pending))
        ).round(2)
        return pd.DataFrame({"flag": flag, "paid": paid})

    frame, report = _resample_failing_rows(engine, 2_000, 20, draw, _repair_with(engine))

    zero = frame["paid"] == 0
    assert (zero == (frame["flag"] == "NO")).all()
    assert not report.unresolved_hard_violations
    assert report.rejection_attempts >= 1


def test_partial_mapping_accepts_an_observed_unmapped_source_for_imputation() -> None:
    """ """

    from tabjepa.synthesis import _validate_observed_constraints

    schema = DatasetSchema(
        name="toy_paid",
        features=(
            FeatureSpec(name="flag", kind=FeatureKind.BOOLEAN, categories=("NO", "YES")),
            FeatureSpec(name="paid", kind=FeatureKind.CONTINUOUS, lower=0, decimal_places=2),
        ),
        constraints=(
            ConstraintSpec(
                name="unpaid_has_zero",
                kind="derived_mapping",
                parameters={
                    "source": "flag", "target": "paid", "exclusive": True,
                    "mapping": {"NO": 0},
                },
            ),
        ),
    )
    training = pd.DataFrame({"flag": ["NO", "YES", "YES"], "paid": [0.0, 512.3, 90.0]})
    preprocessor = TabularPreprocessor(schema).fit(training)

    _validate_observed_constraints(
        preprocessor, pd.DataFrame({"flag": ["YES", "NO", pd.NA], "paid": [512.3, 0.0, 0.0]})
    )
    with pytest.raises(ValueError, match="unpaid_has_zero"):
        _validate_observed_constraints(
            preprocessor, pd.DataFrame({"flag": ["YES"], "paid": [0.0]})
        )


def test_adult_partial_column_conditional_synthesis_preserves_conditions(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    relationships = torch.eye(len(schema.features))
    model = TabJEPAFlowModel(schema, preprocessor, relationships, _model_config()).eval()
    conditions = {"income": ">50K", "sex": "Female", "age": 39}

    frame, _ = synthesize(
        model,
        preprocessor,
        flow_steps=2,
        conditions=conditions,
        rows=4,
        device=torch.device("cpu"),
    )

    assert len(frame) == 4
    assert frame["income"].tolist() == [">50K"] * 4
    assert frame["sex"].tolist() == ["Female"] * 4
    assert frame["age"].tolist() == [39] * 4
    assert list(frame.columns) == schema.column_names


def test_adult_hard_context_rules_restrict_generation_before_repair(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    relationships = torch.eye(len(schema.features))
    model = TabJEPAFlowModel(schema, preprocessor, relationships, _model_config()).eval()

    structurally_missing, report = synthesize(
        model,
        preprocessor,
        flow_steps=2,
        conditions={"workclass": "Never-worked", "education": "Bachelors"},
        rows=4,
        device=torch.device("cpu"),
    )
    reverse_restricted, _ = synthesize(
        model,
        preprocessor,
        flow_steps=2,
        conditions={"occupation": "Adm-clerical"},
        rows=16,
        device=torch.device("cpu"),
    )

    assert structurally_missing["occupation"].isna().all()
    assert structurally_missing["education-num"].tolist() == [13] * 4
    assert report.violations_before_repair["never_worked_has_no_occupation"] == 0
    assert report.violations_before_repair["education_matches_education_num"] == 0
    assert not reverse_restricted["workclass"].eq("Never-worked").any()


def test_adult_row_specific_conditions_are_encoded_as_immutable_context(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    conditions = pd.DataFrame(
        {
            "income": ["<=50K", ">50K"],
            "occupation": [pd.NA, "Exec-managerial"],
        }
    )

    batch = encode_conditions(preprocessor, conditions)
    income_index = adult_metadata.schema.column_names.index("income")
    occupation_index = adult_metadata.schema.column_names.index("occupation")
    age_index = adult_metadata.schema.column_names.index("age")

    assert batch.mask[:, income_index].all()
    assert batch.mask[:, occupation_index].all()
    assert not batch.mask[:, age_index].any()
    assert batch.encoded.states[0, occupation_index] == int(ValueState.NATURAL_MISSING)
    assert batch.encoded.states[0, age_index] == int(ValueState.ARTIFICIAL_MASK)


def test_conditions_reject_unknown_categories_and_invalid_numeric_values(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)

    with pytest.raises(ValueError, match="Unknown values.*income"):
        encode_conditions(preprocessor, {"income": "maybe"}, rows=1)
    with pytest.raises(ValueError, match="above 100"):
        encode_conditions(preprocessor, {"age": 101}, rows=1)
    with pytest.raises(ValueError, match="education_matches_education_num"):
        encode_conditions(
            preprocessor,
            {"education": "Bachelors", "education-num": 1},
            rows=1,
        )


def test_adult_arbitrary_cell_imputation_preserves_all_observed_values(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    relationships = torch.eye(len(schema.features))
    model = TabJEPAFlowModel(schema, preprocessor, relationships, _model_config()).eval()
    # Test value imputation independently of the untrained missingness heads.
    for head in model.decoder.missing_heads:
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.constant_(head.bias, -100.0)
    incomplete = adult_frame.iloc[:3].copy()
    incomplete.index = pd.Index([10, 20, 30], name="source_row")
    incomplete.loc[10, "age"] = np.nan
    incomplete.loc[20, "income"] = pd.NA
    incomplete.loc[30, "occupation"] = pd.NA
    observed = incomplete.notna()

    result, _ = impute(
        model,
        preprocessor,
        incomplete,
        flow_steps=2,
        device=torch.device("cpu"),
    )

    assert result.index.equals(incomplete.index)
    assert pd.notna(result.loc[10, "age"])
    assert pd.notna(result.loc[20, "income"])
    assert pd.notna(result.loc[30, "occupation"])
    normalized_input = preprocessor.inverse_transform(preprocessor.transform(incomplete))
    normalized_input.index = incomplete.index
    for name in schema.column_names:
        rows = observed[name]
        pd.testing.assert_series_equal(
            result.loc[rows, name],
            normalized_input.loc[rows, name],
            check_names=False,
            check_dtype=False,
        )


def test_imputation_uses_a_per_cell_context_mask(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    incomplete = adult_frame.iloc[:2].copy()
    incomplete.loc[incomplete.index[0], "age"] = np.nan
    incomplete.loc[incomplete.index[1], "income"] = pd.NA
    incomplete = incomplete.drop(columns=["occupation"])

    batch = encode_imputation(preprocessor, incomplete)
    age = adult_metadata.schema.column_names.index("age")
    income = adult_metadata.schema.column_names.index("income")
    occupation = adult_metadata.schema.column_names.index("occupation")

    assert not batch.mask[0, age]
    assert batch.mask[1, age]
    assert batch.mask[0, income]
    assert not batch.mask[1, income]
    assert not batch.mask[:, occupation].any()
    assert batch.encoded.states[0, age] == int(ValueState.ARTIFICIAL_MASK)
    assert batch.encoded.states[1, income] == int(ValueState.ARTIFICIAL_MASK)
    assert np.all(
        batch.encoded.states[:, occupation] == int(ValueState.ARTIFICIAL_MASK)
    )


def test_partially_observed_rows_support_multiple_joint_completions_and_uncertainty(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    relationships = torch.eye(len(schema.features))
    model = TabJEPAFlowModel(schema, preprocessor, relationships, _model_config()).eval()
    partial = adult_frame.loc[:1, ["age", "sex", "income"]].copy()
    partial.index = pd.Index(["row-a", "row-b"], name="record")
    partial.loc["row-b", "income"] = pd.NA

    result = complete_rows(
        model,
        preprocessor,
        partial,
        flow_steps=2,
        completions_per_row=3,
        device=torch.device("cpu"),
    )

    assert len(result.samples) == 6
    assert result.samples.index.names == ["source_row", "completion"]
    assert result.samples.loc["row-a", "age"].tolist() == [39] * 3
    assert result.samples.loc["row-a", "sex"].tolist() == ["Male"] * 3
    assert result.samples.loc["row-a", "income"].tolist() == ["<=50K"] * 3
    assert result.samples.loc["row-b", "income"].notna().all()
    assert set(result.uncertainty["source_row"]) == {"row-a", "row-b"}
    assert "occupation" in set(result.uncertainty["column"])
    income_summary = result.uncertainty[
        (result.uncertainty["source_row"] == "row-b")
        & (result.uncertainty["column"] == "income")
    ].iloc[0]
    assert income_summary["samples"] == 3
    assert income_summary["missing_rate"] == 0.0


def test_imputation_can_return_null_in_a_nullable_column(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """The missingness head's decision must survive for a nullable column.

    Imputation used to overwrite every sampled state with ``OBSERVED``, so a value
    drawn from a head that was never conditioned on the cell being present was emitted
    instead of a null -- ``occupation``'s ``not_collected`` semantics could not survive
    a round trip, and `remaining_missing` reported ~0 whatever the model did.
    """

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    model = TabJEPAFlowModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    ).eval()
    occupation = schema.column_names.index("occupation")
    # Force the missingness head for occupation to fire.
    with torch.no_grad():
        model.decoder.missing_heads[occupation].bias.fill_(20.0)
        model.decoder.missing_heads[occupation].weight.zero_()
    incomplete = adult_frame.iloc[:3].copy()
    incomplete["occupation"] = pd.NA

    result, _ = impute(
        model, preprocessor, incomplete, flow_steps=2, device=torch.device("cpu")
    )

    assert result["occupation"].isna().all()
    # A non-nullable target is still always filled.
    incomplete_age = adult_frame.iloc[:3].copy()
    incomplete_age["age"] = np.nan
    filled, _ = impute(
        model, preprocessor, incomplete_age, flow_steps=2, device=torch.device("cpu")
    )
    assert filled["age"].notna().all()


def test_an_observed_null_can_be_conditioned_on_instead_of_filled(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    incomplete = adult_frame.iloc[:2].copy()
    incomplete["occupation"] = pd.NA
    incomplete.loc[incomplete.index[0], "workclass"] = pd.NA
    targets = incomplete.isna()
    targets["occupation"] = False  # a real "not collected", not a request to fill

    batch = encode_imputation(preprocessor, incomplete, targets)
    occupation = schema.column_names.index("occupation")
    workclass = schema.column_names.index("workclass")

    # The null occupation is context, and it reaches the encoder as natural missingness.
    assert batch.mask[:, occupation].all()
    assert (batch.encoded.states[:, occupation] == int(ValueState.NATURAL_MISSING)).all()
    # The null workclass is still a target.
    assert not batch.mask[0, workclass]
    assert batch.encoded.states[0, workclass] == int(ValueState.ARTIFICIAL_MASK)

    model = TabJEPAFlowModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    ).eval()
    result, _ = impute(
        model,
        preprocessor,
        incomplete,
        flow_steps=2,
        targets=targets,
        device=torch.device("cpu"),
    )

    assert result["occupation"].isna().all()


def test_a_null_in_a_non_nullable_column_cannot_be_context(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    preprocessor = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    incomplete = adult_frame.iloc[:2].copy()
    incomplete["age"] = np.nan
    targets = incomplete.isna()
    targets["age"] = False

    with pytest.raises(ValueError, match="not nullable"):
        encode_imputation(preprocessor, incomplete, targets)


def test_synthesis_is_reproducible_from_an_explicit_generator(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """A library caller must not have to mutate the process-global RNG."""

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    model = TabJEPAFlowModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    ).eval()

    def sample(seed: int) -> pd.DataFrame:
        frame, _ = synthesize(
            model,
            preprocessor,
            flow_steps=2,
            rows=8,
            device=torch.device("cpu"),
            generator=torch.Generator().manual_seed(seed),
        )
        return frame

    pd.testing.assert_frame_equal(sample(3), sample(3))
    assert not sample(3).equals(sample(4))


def test_refinement_rounds_condition_each_pass_on_the_others(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """Every generated cell must be re-decoded with the rest of the row as context.

    The point is the *conditioning*, so the test records what the encoder was shown on
    each pass rather than asserting on the sampled values: pass 0 sees no context, and
    every later pass sees a row where only its own group is hidden.
    """

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    model = TabJEPAFlowModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    ).eval()
    columns = len(schema.features)
    rows = 6
    hidden_per_pass: list[torch.Tensor] = []
    original_encode = model.jepa.encode_online

    def recording_encode(values, states, hidden_features=None):
        hidden_per_pass.append(hidden_features.clone())
        return original_encode(values, states, hidden_features=hidden_features)

    model.jepa.encode_online = recording_encode  # type: ignore[method-assign]

    sampled_values, sampled_states = model.sample_unconditional(
        rows, torch.device("cpu"), flow_steps=2, generator=torch.Generator().manual_seed(1)
    )
    single_pass = len(hidden_per_pass)
    hidden_per_pass.clear()
    model.sample_conditional(
        torch.zeros((rows, columns)),
        torch.full((rows, columns), int(ValueState.ARTIFICIAL_MASK), dtype=torch.long),
        torch.zeros((rows, columns), dtype=torch.bool),
        flow_steps=2,
        generator=torch.Generator().manual_seed(1),
        refinement_rounds=3,
    )

    assert single_pass == 1
    # One unconditional pass plus one pass per round.
    assert len(hidden_per_pass) == 4
    assert bool(hidden_per_pass[0].all()), "the first pass has no context by construction"
    refinement = torch.stack(hidden_per_pass[1:])
    # Generated columns partition once; reconstructed placeholders stay hidden.
    expected = torch.ones((rows, columns), dtype=torch.long)
    expected[:, sorted(model.decoder.reconstructed)] = 3
    assert torch.equal(refinement.sum(dim=0), expected)
    # Every pass leaves the rest of the row visible as context.
    for hidden in hidden_per_pass[1:]:
        assert not bool(hidden.all())
    assert sampled_values.shape == (rows, columns)
    assert sampled_states.shape == (rows, columns)


def test_refinement_preserves_conditions_and_rejects_negative_rounds(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    model = TabJEPAFlowModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    ).eval()

    frame, _ = synthesize(
        model,
        preprocessor,
        flow_steps=2,
        conditions={"income": ">50K", "sex": "Female", "age": 39},
        rows=4,
        device=torch.device("cpu"),
        refinement_rounds=2,
    )

    assert frame["income"].tolist() == [">50K"] * 4
    assert frame["sex"].tolist() == ["Female"] * 4
    assert frame["age"].tolist() == [39] * 4

    with pytest.raises(ValueError, match="refinement_rounds"):
        model.sample_conditional(
            torch.zeros((2, len(schema.features))),
            torch.zeros((2, len(schema.features)), dtype=torch.long),
            torch.zeros((2, len(schema.features)), dtype=torch.bool),
            flow_steps=2,
            refinement_rounds=-1,
        )


def test_a_reconstructed_derived_column_is_not_modelled(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """No decode loss, no draw, no constraint penalty -- and still consistent output.

    ``education-num`` is a deterministic function of ``education`` whose source cannot be
    missing, so reconstruction covers every row. Training a head for it spent capacity on
    a lookup and the model still disagreed with the mapping on ~45% of sampled rows.
    """

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    model = TabJEPAFlowModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    )
    education_num = schema.column_names.index("education-num")
    assert model.decoder.reconstructed == frozenset({education_num})

    encoded = preprocessor.transform(adult_frame)
    values = torch.from_numpy(encoded.values)
    states = torch.from_numpy(encoded.states)
    mask = torch.ones_like(states, dtype=torch.bool)
    losses = model.representation_losses(values, states, mask)
    sum(losses.values()).backward()

    # The head receives no gradient at all.
    head = model.decoder.value_heads[education_num]
    assert all(parameter.grad is None for parameter in head.parameters())
    # Its neighbours still do.
    other = model.decoder.value_heads[schema.column_names.index("age")]
    assert all(parameter.grad is not None for parameter in other.parameters())

    # And the sampled output is exactly the mapping, not the model's guess.
    model.eval()
    frame, report = synthesize(
        model, preprocessor, flow_steps=2, rows=16, device=torch.device("cpu")
    )
    expected = frame["education"].map(
        next(
            constraint.parameters["mapping"]
            for constraint in schema.constraints
            if constraint.kind == "derived_mapping"
        )
    )
    assert frame["education-num"].tolist() == expected.tolist()
    # Reconstruction happens before the constraint pass, so it is no longer reported as
    # a repair.
    assert report.repairs.get("education_matches_education_num", 0) == 0


def test_refinement_never_feeds_an_undrawn_derived_cell_back_as_context(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """The regression test for the items 23 and 24 interaction.

    A reconstructed derived column is not drawn by the decoder, so during sampling its
    cell holds the encoded zero it was initialized with. The first refinement
    implementation re-encoded that placeholder as *observed context*, and because
    ``education`` is a bijection of ``education-num`` the passes rewrote education to
    match it: ``Some-college`` went from 23% of rows to 59% at two rounds and 78% at
    four, against a real 22%.
    """

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    model = TabJEPAFlowModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    ).eval()
    education_num = schema.column_names.index("education-num")
    assert education_num in model.decoder.reconstructed
    columns = len(schema.features)
    rows = 4
    hidden_per_pass: list[torch.Tensor] = []
    original_encode = model.jepa.encode_online

    def recording_encode(values, states, hidden_features=None):
        hidden_per_pass.append(hidden_features.clone())
        return original_encode(values, states, hidden_features=hidden_features)

    model.jepa.encode_online = recording_encode  # type: ignore[method-assign]

    model.sample_unconditional(
        rows,
        torch.device("cpu"),
        flow_steps=2,
        generator=torch.Generator().manual_seed(2),
        refinement_rounds=3,
    )

    assert len(hidden_per_pass) == 4
    # In every pass, the un-drawn derived column stays hidden from the encoder.
    for hidden in hidden_per_pass:
        assert bool(hidden[:, education_num].all())
    # Other columns are still context in the refinement passes -- that is the point.
    others = [index for index in range(columns) if index != education_num]
    for hidden in hidden_per_pass[1:]:
        assert not bool(hidden[:, others].all())


def test_a_supplied_derived_condition_stays_context_during_refinement(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata
) -> None:
    """Hiding applies to placeholders, not to values the caller actually supplied."""

    schema = adult_metadata.schema
    preprocessor = TabularPreprocessor(schema).fit(adult_frame)
    model = TabJEPAFlowModel(
        schema, preprocessor, torch.eye(len(schema.features)), _model_config()
    ).eval()
    education_num = schema.column_names.index("education-num")
    rows, columns = 3, len(schema.features)
    condition_mask = torch.zeros((rows, columns), dtype=torch.bool)
    condition_mask[:, education_num] = True
    hidden_per_pass: list[torch.Tensor] = []
    original_encode = model.jepa.encode_online

    def recording_encode(values, states, hidden_features=None):
        hidden_per_pass.append(hidden_features.clone())
        return original_encode(values, states, hidden_features=hidden_features)

    model.jepa.encode_online = recording_encode  # type: ignore[method-assign]

    model.sample_conditional(
        torch.zeros((rows, columns)),
        torch.full((rows, columns), int(ValueState.OBSERVED), dtype=torch.long),
        condition_mask,
        flow_steps=2,
        generator=torch.Generator().manual_seed(2),
        refinement_rounds=2,
    )

    for hidden in hidden_per_pass:
        assert not bool(hidden[:, education_num].any())


@pytest.mark.parametrize('mean', [-2.0, 2.0])
def test_truncated_logistic_sampling_matches_tail_probability(mean: float) -> None:
    import math

    head = MixtureLogisticHead(1, 1, False, torch.linspace(-1, 1, 101))
    with torch.no_grad():
        head.projection.weight.zero_()
        head.projection.bias.copy_(torch.tensor([0.0, mean, math.log(0.05)]))
    draws = head.sample(torch.zeros(30000, 1), 0.0,
                        generator=torch.Generator().manual_seed(17))
    # In these far tails the truncated logistic is almost exponential:
    # P(distance from the near boundary > .05) = exp(-1).
    interior = draws > -0.95 if mean < 0 else draws < 0.95
    assert float(interior.float().mean()) == pytest.approx(math.exp(-1), abs=0.012)
    assert float(((draws == -1) | (draws == 1)).float().mean()) < 0.001
    assert torch.isfinite(draws).all()


def test_separate_clean_head_trains_encoder_without_changing_generation_head(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata,
) -> None:
    prep = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    encoded = prep.transform(adult_frame)
    values, states = torch.from_numpy(encoded.values), torch.from_numpy(encoded.states)
    model = TabJEPAFlowModel(adult_metadata.schema, prep, torch.eye(values.shape[1]),
                            {**_model_config(), 'separate_decoder_heads': True,
                             'clean_reconstruction_weight': 0.25}).eval()
    clean, _ = model.jepa.encode_online(values, states)
    terms = model.clean_decoder.loss(clean[:, 1:], values, states)
    (terms.numeric + terms.categorical + terms.missing).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for p in model.jepa.online_tokenizer.value_modules.parameters())
    assert all(p.grad is None for p in model.decoder.parameters())
    assert all(p.grad is None for p in model.predictor_decoder.parameters())
    assert all(p.grad is None for p in model.jepa.target_encoder.parameters())


def test_target_is_deterministic_immediately_after_construction(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata,
) -> None:
    prep = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    encoded = prep.transform(adult_frame)
    model = TabJEPAFlowModel(adult_metadata.schema, prep, torch.eye(len(prep.schema.features)),
                            {**_model_config(), 'dropout': 0.5})
    values, states = torch.from_numpy(encoded.values), torch.from_numpy(encoded.states)
    torch.testing.assert_close(model.jepa.encode_target(values, states),
                               model.jepa.encode_target(values, states), rtol=0, atol=0)


def test_within_column_diagnostic_detects_column_identity_collapse() -> None:
    from tabjepa.models.jepa import TabJEPA

    target = torch.randn(1, 5, 32).expand(16, -1, -1).clone()
    metrics = TabJEPA.collapse_diagnostics(target, torch.ones(16, 5, dtype=torch.bool))
    assert metrics['target_std'] > 0
    assert metrics['target_within_std'] == 0


def test_separate_generation_head_uses_all_teacher_targets_regardless_of_mask(
    adult_frame: pd.DataFrame, adult_metadata: DatasetMetadata,
) -> None:
    prep = TabularPreprocessor(adult_metadata.schema).fit(adult_frame)
    encoded = prep.transform(adult_frame)
    values, states = torch.from_numpy(encoded.values), torch.from_numpy(encoded.states)
    model = TabJEPAFlowModel(adult_metadata.schema, prep, torch.eye(values.shape[1]),
                            {**_model_config(), 'separate_decoder_heads': True}).eval()
    predicted = torch.randn(*values.shape, 32)
    target = torch.randn_like(predicted)
    gradients = []
    for mask in [torch.ones_like(states).bool(), torch.arange(values.shape[1])[None, :] == 0]:
        model.zero_grad(set_to_none=True)
        terms = model._representation_terms(predicted, target, values, states,
                                            mask.expand_as(states), diagnostics=False)
        terms['decode_numeric'].backward()
        gradients.append(model.decoder.value_heads[0].projection.weight.grad.clone())
    torch.testing.assert_close(*gradients, rtol=0, atol=0)
