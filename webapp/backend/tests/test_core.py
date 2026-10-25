"""Torch-free tests for schema description, conditions, CSV pre-flight, stats and jobs."""

from __future__ import annotations

import io
import time

import numpy as np
import pandas as pd
import pytest

from conftest import FakeLoaded, real_checkpoints, toy_frame
from tabjepa_studio.conditions import (
    ConditionError,
    check_condition_frame,
    filter_rows,
    marginal_frame,
    parse_generation,
)
from tabjepa_studio.csv_inspect import prepare_imputation, read_csv_upload
from tabjepa_studio.jobs import JobManager, Job, RunOptions
from tabjepa_studio.registry import ModelRegistry, peek_checkpoint
from tabjepa_studio.schema_view import describe_schema, numeric_domain
from tabjepa_studio.stats import ks_distance, summarize


# ------------------------------------------------------------------- schema view
def test_describe_schema_is_derived_from_the_preprocessor(toy_preprocessor, toy_reference):
    description = describe_schema({"id": "x"}, toy_preprocessor, toy_reference)
    columns = {column["name"]: column for column in description["columns"]}
    assert list(columns) == toy_preprocessor.schema.column_names
    # Learned vocabulary (not declared) is exposed exactly, ordered by frequency.
    assert [c["value"] for c in columns["color"]["categories"]] == ["red", "green", "blue"]
    assert columns["color"]["nullable"] is True and columns["code"]["nullable"] is False
    assert [c["value"] for c in columns["code"]["categories"]] == ["1", "2", "3"]
    visits = columns["visits"]["numeric"]
    assert visits["integer"] is True and visits["step"] == 1.0
    assert visits["declared_upper"] == 100.0 and visits["max"] <= 100.0
    amount = columns["amount"]["numeric"]
    assert amount["decimals"] == 2 and amount["min"] >= 0.0
    assert columns["level_num"]["derived_from"] == "level"
    assert description["derived"]["level_num"]["source"] == "level"
    assert {c["kind"] for c in description["constraints"]} == {"derived_mapping", "conditional_missing"}
    assert description["reference"]["source"] == "quantile_grid"


def test_numeric_domain_is_training_range_within_bounds(toy_preprocessor):
    frame = toy_frame()
    domain = numeric_domain(toy_preprocessor, "visits")
    assert domain["min"] == frame["visits"].min() and domain["max"] == frame["visits"].max()


def test_reference_prefers_holdout(toy_reference_holdout):
    assert toy_reference_holdout.source == "holdout" and toy_reference_holdout.rows == 300
    shares = toy_reference_holdout.discrete_shares("code")
    assert set(shares) == {"1", "2", "3"} and abs(sum(shares.values()) - 1) < 1e-9
    profile = toy_reference_holdout.numeric_profile("visits")
    assert abs(sum(profile["histogram"]["shares"]) - 1) < 1e-9
    assert profile["missing_rate"] == 0.0


# -------------------------------------------------------------------- conditions
def _spec(pre, conditions, rows=10, strategy="marginal"):
    return parse_generation(pre, {"strategy": strategy, "scenarios": [{"rows": rows, "conditions": conditions}]}, 10_000)


def test_unconditional_default(toy_preprocessor):
    spec = parse_generation(toy_preprocessor, {"rows": 25}, 1000)
    assert spec.total_rows == 25 and spec.scenarios[0].conditions == []


@pytest.mark.parametrize(
    "condition, message",
    [
        ({"column": "nope", "op": "equals", "value": 1}, "unknown column"),
        ({"column": "color", "op": "equals", "value": "purple"}, "not in the model's vocabulary"),
        ({"column": "code", "op": "missing"}, "not nullable"),
        ({"column": "visits", "op": "equals", "value": 1000}, "outside the allowed range"),
        ({"column": "visits", "op": "equals", "value": 3.5}, "decimal place"),
        ({"column": "amount", "op": "equals", "value": 1.234}, "decimal place"),
        ({"column": "color", "op": "between", "min": 1, "max": 2}, "not available for discrete"),
        ({"column": "visits", "op": "in", "values": [1]}, "not available for numeric"),
        ({"column": "visits", "op": "between", "min": 9, "max": 3}, "greater than max"),
        ({"column": "color", "op": "in", "values": []}, "non-empty"),
        ({"column": "color", "op": "equals", "value": True}, "not in the model's vocabulary"),
    ],
)
def test_invalid_conditions_are_rejected(toy_preprocessor, condition, message):
    with pytest.raises(ConditionError, match=message):
        _spec(toy_preprocessor, [condition])


def test_categories_resolve_dtype_insensitively(toy_preprocessor):
    spec = _spec(toy_preprocessor, [{"column": "code", "op": "equals", "value": 2.0}])
    assert spec.scenarios[0].fixed == {"code": "2"}


def test_constraint_conflicts_are_caught(toy_preprocessor):
    with pytest.raises(ConditionError, match="requires detail to be missing"):
        _spec(toy_preprocessor, [{"column": "flag", "op": "equals", "value": "N"},
                                 {"column": "detail", "op": "equals", "value": "alpha"}])
    with pytest.raises(ConditionError, match="requires detail to be missing"):
        _spec(toy_preprocessor, [{"column": "flag", "op": "in", "values": ["N", "Y"]},
                                 {"column": "detail", "op": "equals", "value": "alpha"}])
    # Consistent: flag=N with detail missing, and flag=Y with detail set.
    _spec(toy_preprocessor, [{"column": "flag", "op": "equals", "value": "N"}, {"column": "detail", "op": "missing"}])
    _spec(toy_preprocessor, [{"column": "flag", "op": "equals", "value": "Y"},
                             {"column": "detail", "op": "equals", "value": "beta"}])
    with pytest.raises(ConditionError, match="must follow its source"):
        _spec(toy_preprocessor, [{"column": "level", "op": "equals", "value": "high"},
                                 {"column": "level_num", "op": "equals", "value": 1}])
    with pytest.raises(ConditionError, match="must follow its source"):
        _spec(toy_preprocessor, [{"column": "level", "op": "in", "values": ["low", "high"]},
                                 {"column": "level_num", "op": "between", "min": 1, "max": 2}])
    _spec(toy_preprocessor, [{"column": "level", "op": "equals", "value": "mid"},
                             {"column": "level_num", "op": "equals", "value": 2}])


def test_duplicate_column_and_row_limit(toy_preprocessor):
    with pytest.raises(ConditionError, match="more than once"):
        _spec(toy_preprocessor, [{"column": "color", "op": "equals", "value": "red"},
                                 {"column": "color", "op": "missing"}])
    with pytest.raises(ConditionError, match="server limit"):
        parse_generation(toy_preprocessor, {"rows": 20}, 10)


def test_marginal_expansion(toy_preprocessor, toy_reference):
    rng = np.random.default_rng(0)
    spec = _spec(
        toy_preprocessor,
        [
            {"column": "color", "op": "in", "values": ["red", "blue"], "weights": [3, 1]},
            {"column": "visits", "op": "between", "min": 10, "max": 12},
            {"column": "amount", "op": "between", "min": 5.5, "max": 20.25},
            {"column": "flag", "op": "equals", "value": "Y"},
            {"column": "detail", "op": "missing"},
        ],
        rows=400,
    )
    frame = marginal_frame(spec.scenarios[0], toy_preprocessor, toy_reference, rng)
    assert len(frame) == 400
    assert frame["color"].value_counts().to_dict() == {"red": 300, "blue": 100}
    assert frame["visits"].between(10, 12).all() and set(frame["visits"]) <= {10, 11, 12}
    assert frame["amount"].between(5.5, 20.25).all()
    assert np.allclose(frame["amount"], frame["amount"].round(2))
    assert (frame["flag"] == "Y").all() and frame["detail"].isna().all()
    # All-fixed scenario -> None (the caller broadcasts a mapping, like --conditions).
    fixed = _spec(toy_preprocessor, [{"column": "flag", "op": "equals", "value": "Y"}])
    assert marginal_frame(fixed.scenarios[0], toy_preprocessor, toy_reference, rng) is None


def test_single_integer_between_has_mass(toy_preprocessor, toy_reference, toy_reference_holdout):
    rng = np.random.default_rng(1)
    for reference in (toy_reference, toy_reference_holdout):
        values = reference.draw_between("visits", 11, 11, 50, rng)
        assert (values == 11).all()


def test_filter_rows(toy_preprocessor):
    spec = _spec(toy_preprocessor, [{"column": "code", "op": "in", "values": ["1", "3"]},
                                    {"column": "visits", "op": "between", "min": 5, "max": 15}], strategy="filter")
    frame = pd.DataFrame({"code": ["1", "2", "3.0", None], "visits": [5, 10, 15, 10]})
    assert filter_rows(frame, spec.scenarios[0].set_conditions).tolist() == [True, False, True, False]


def test_condition_csv_checks(toy_preprocessor):
    good = pd.DataFrame({"color": ["red", None], "visits": [10, 12]})
    check_condition_frame(toy_preprocessor, good, 100)
    with pytest.raises(ConditionError, match="unknown columns"):
        check_condition_frame(toy_preprocessor, pd.DataFrame({"zzz": [1]}), 100)
    with pytest.raises(ConditionError, match="not nullable"):
        check_condition_frame(toy_preprocessor, pd.DataFrame({"code": [1, None]}), 100)
    with pytest.raises(ConditionError, match="vocabulary"):
        check_condition_frame(toy_preprocessor, pd.DataFrame({"color": ["mauve"]}), 100)


# ------------------------------------------------------------------ CSV preflight
def _csv(frame: pd.DataFrame, na_values=None) -> pd.DataFrame:
    return read_csv_upload(frame.to_csv(index=False).encode(), na_values)


def test_imputation_preflight(toy_preprocessor):
    frame = toy_frame(20, seed=5).drop(columns=["amount"])
    frame.insert(0, "row_id", range(20))
    frame.loc[0, "color"] = "?"
    frame.loc[1, "code"] = np.nan  # int-coded categorical respelled as float by pandas
    frame.loc[2, "visits"] = 5000  # above declared upper bound
    frame.loc[3, "code"] = 9  # unknown category
    frame.loc[4, "level_num"] = 3.0 if frame.loc[4, "level"] != "high" else 1.0  # derived conflict
    upload = _csv(frame, ["?"])
    prepared = prepare_imputation(toy_preprocessor, upload)
    report = prepared.report
    assert not report["can_run"]
    assert report["omitted"] == ["amount"] and report["extra"][0]["name"] == "row_id"
    joined = " | ".join(report["errors"])
    assert "code: 1 invalid" in joined and "visits: 1 invalid" in joined and "level_mapping" in joined
    by_name = {c["name"]: c for c in report["columns"]}
    assert by_name["color"]["nulls"] >= 1 and by_name["code"]["invalid"] == 1

    fixed = prepare_imputation(toy_preprocessor, upload, invalid_policy="impute")
    assert fixed.report["can_run"]
    assert pd.isna(fixed.frame.loc[3, "code"]) and pd.isna(fixed.frame.loc[2, "visits"])
    assert pd.isna(fixed.frame.loc[4, "level_num"])
    positions = {name: i for i, name in enumerate(toy_preprocessor.schema.column_names)}
    assert fixed.target_mask[:, positions["amount"]].all()  # omitted column -> every row
    assert fixed.target_mask[3, positions["code"]] and fixed.target_mask[1, positions["code"]]
    assert fixed.column_order[0] == "row_id" and fixed.column_order[-1] == "amount"
    assert list(fixed.passthrough.columns) == ["row_id"]


def test_observed_null_columns_keep_invalid_cells_as_targets(toy_preprocessor):
    frame = toy_frame(10, seed=6)
    frame.loc[0, "color"] = None  # genuine absence -> context
    frame.loc[1, "color"] = "mauve"  # invalid -> blanked -> must still be a target
    prepared = prepare_imputation(
        toy_preprocessor, _csv(frame), observed_null_columns=["color"], invalid_policy="impute"
    )
    targets = prepared.targets
    assert targets is not None
    assert not targets.loc[0, "color"] and targets.loc[1, "color"]
    bad = prepare_imputation(toy_preprocessor, _csv(frame), observed_null_columns=["code"])
    assert any("not nullable" in item for item in bad.report["errors"])


def test_precision_rounding_and_clamp_warnings(toy_preprocessor):
    frame = toy_frame(10, seed=7)
    frame.loc[0, "amount"] = 12.3456
    frame.loc[1, "visits"] = 99  # inside declared bounds, above training max
    frame.loc[2, "color"] = None
    prepared = prepare_imputation(toy_preprocessor, _csv(frame))
    assert prepared.report["can_run"]
    assert prepared.frame.loc[0, "amount"] == 12.35
    assert any("rounded" in item for item in prepared.report["warnings"])
    assert any("clamps" in item for item in prepared.report["warnings"])


def test_nothing_to_impute(toy_preprocessor):
    complete = _csv(toy_frame(5).assign(color="red"))
    # ``detail`` still has structural nulls; declaring them observed leaves nothing to fill.
    assert prepare_imputation(toy_preprocessor, complete).report["can_run"]
    prepared = prepare_imputation(toy_preprocessor, complete, observed_null_columns=["detail"])
    assert not prepared.report["can_run"]


# -------------------------------------------------------------------------- stats
def test_ks_distance():
    a = np.arange(100.0)
    assert ks_distance(a, a) == 0.0
    assert ks_distance(a, a + 1000) == 1.0


def test_summary(toy_preprocessor, toy_reference_holdout):
    frame = toy_frame(500, seed=11)
    summary = summarize(frame, toy_preprocessor, toy_reference_holdout, conditioned={"flag"})
    by_name = {c["name"]: c for c in summary["columns"]}
    assert summary["overview"]["rows"] == 500
    assert by_name["flag"]["conditioned"] and by_name["visits"]["similarity"] > 0.8
    assert by_name["code"]["similarity"] > 0.85
    assert abs(sum(c["share"] for c in by_name["level"]["categories"]) - 1) < 1e-9
    assert by_name["color"]["missing"] == frame["color"].isna().sum()
    assert len(by_name["visits"]["histogram"]["shares"]) == len(by_name["visits"]["reference"]["shares"])


# --------------------------------------------------------------------------- jobs
def _wait(manager: JobManager, job_id: str, timeout: float = 20.0) -> Job:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = manager.get(job_id)
        if job.status in ("done", "error", "cancelled"):
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def _job(kind="generate"):
    return Job(id=JobManager.new_id(), kind=kind, model_id="m", model_label="m", dataset="toy", params={})


def test_generation_job_marginal_and_filter(tmp_path, fake_engine, toy_preprocessor, toy_reference):
    manager = JobManager(tmp_path, fake_engine, chunk_rows=64)
    loaded = FakeLoaded(toy_preprocessor)
    payload = {
        "strategy": "marginal",
        "add_scenario_column": True,
        "scenarios": [
            {"name": "A", "rows": 150, "conditions": [{"column": "flag", "op": "equals", "value": "Y"}]},
            {"name": "B", "rows": 70, "conditions": [{"column": "color", "op": "in", "values": ["red", "green"]}]},
            {"name": "C", "rows": 30, "conditions": []},
        ],
    }
    spec = parse_generation(toy_preprocessor, payload, 10_000)
    options = RunOptions(seed=5, flow_steps=8, refinement_rounds=1)
    job = manager.submit(_job(), manager.generation_work(loaded_fn=lambda: loaded, spec=spec, options=options,
                                                         reference=toy_reference))
    job = _wait(manager, job.id)
    assert job.status == "done", job.error
    assert job.result_rows == 250
    page = manager.page(job.id, offset=0, limit=10, sort="visits", descending=True)
    assert page["total"] == 250 and page["columns"][0] == "scenario"
    visits = [row[page["columns"].index("visits")] for row in page["rows"]]
    assert visits == sorted(visits, reverse=True)
    result = pd.read_csv(manager.file(job.id, "result"))
    assert (result.loc[result["scenario"] == "A", "flag"] == "Y").all()
    assert set(result.loc[result["scenario"] == "B", "color"]) <= {"red", "green"}
    assert job.constraint_report["repairs"] == {"level_mapping": job.constraint_report["model_calls"]}
    # Chunking: 150 rows at 64/chunk = 3 calls for A, each broadcasting a mapping.
    a_calls = [call for call in fake_engine.calls if isinstance(call["conditions"], dict) and call["conditions"] == {"flag": "Y"}]
    assert [call["rows"] for call in a_calls] == [64, 64, 22]
    assert all(call["flow_steps"] == 8 and call["refinement_rounds"] == 1 for call in fake_engine.calls)

    # Filter strategy keeps only rows satisfying the set conditions.
    spec = parse_generation(toy_preprocessor, {**payload, "strategy": "filter", "add_scenario_column": False}, 10_000)
    job = manager.submit(_job(), manager.generation_work(loaded_fn=lambda: loaded, spec=spec, options=options,
                                                         reference=toy_reference))
    job = _wait(manager, job.id)
    assert job.status == "done", job.error
    result = pd.read_csv(manager.file(job.id, "result"))
    assert len(result) == 250 and "scenario" not in result.columns
    assert set(result.iloc[150:220]["color"]) <= {"red", "green"}

    # Persistence: a fresh manager reloads finished jobs and can page them.
    reloaded = JobManager(tmp_path, fake_engine, chunk_rows=64)
    assert reloaded.get(job.id).status == "done"
    assert reloaded.page(job.id, limit=5)["total"] == 250


def test_filter_strategy_reports_shortfall(tmp_path, fake_engine, toy_preprocessor, toy_reference):
    manager = JobManager(tmp_path, fake_engine, chunk_rows=128)
    import tabjepa_studio.jobs as jobs_module

    spec = parse_generation(
        toy_preprocessor,
        {"strategy": "filter", "scenarios": [{"rows": 40, "conditions": [
            {"column": "amount", "op": "between", "min": numeric_domain(toy_preprocessor, "amount")["min"],
             "max": numeric_domain(toy_preprocessor, "amount")["min"]}]}]},
        10_000,
    )
    original = jobs_module.FILTER_MAX_OVERSAMPLE
    jobs_module.FILTER_MAX_OVERSAMPLE = 3
    try:
        job = manager.submit(_job(), manager.generation_work(
            loaded_fn=lambda: FakeLoaded(toy_preprocessor), spec=spec, options=RunOptions(), reference=toy_reference))
        job = _wait(manager, job.id)
    finally:
        jobs_module.FILTER_MAX_OVERSAMPLE = original
    assert job.status == "done" and job.result_rows < 40
    assert any("acceptance" in item for item in job.warnings)


def test_imputation_job_single_and_multiple(tmp_path, fake_engine, toy_preprocessor, toy_reference):
    manager = JobManager(tmp_path, fake_engine, chunk_rows=16)
    frame = toy_frame(40, seed=13).drop(columns=["amount"])
    frame.insert(0, "row_id", np.arange(40) + 1000)
    frame.loc[::3, "visits"] = np.nan
    frame.loc[::5, "color"] = None
    upload = _csv(frame)
    prepared = prepare_imputation(toy_preprocessor, upload)
    assert prepared.report["can_run"], prepared.report["errors"]
    loaded = FakeLoaded(toy_preprocessor)
    job = manager.submit(_job("impute"), manager.imputation_work(
        loaded_fn=lambda: loaded, prepared=prepared, completions=1, options=RunOptions(), reference=toy_reference))
    job = _wait(manager, job.id)
    assert job.status == "done", job.error
    result = pd.read_csv(manager.file(job.id, "result"))
    assert list(result.columns) == list(upload.columns) + ["amount"]
    assert (result["row_id"] == upload["row_id"]).all()
    assert result["visits"].notna().all() and result["amount"].notna().all()
    observed = upload["visits"].notna()
    assert (result.loc[observed, "visits"] == upload.loc[observed, "visits"]).all()
    page = manager.page(job.id, limit=40)
    visits_col = page["columns"].index("visits")
    assert [row[visits_col] for row in page["imputed"]] == upload["visits"].isna().tolist()
    assert all(row[page["columns"].index("amount")] for row in page["imputed"])
    assert not any(row[0] for row in page["imputed"])  # passthrough column never flagged
    assert job.summary["overview"]["imputed_cells"] == prepared.report["target_cells"]
    assert job.summary["imputed_columns"]

    job = manager.submit(_job("impute"), manager.imputation_work(
        loaded_fn=lambda: loaded, prepared=prepared, completions=3, options=RunOptions(), reference=toy_reference))
    job = _wait(manager, job.id)
    assert job.status == "done", job.error
    result = pd.read_csv(manager.file(job.id, "result"))
    assert len(result) == 120 and list(result.columns[:3]) == ["source_row", "completion", "row_id"]
    assert (result.groupby("source_row")["row_id"].nunique() == 1).all()
    assert result["source_row"].tolist() == list(np.repeat(np.arange(40), 3))
    assert job.has_uncertainty and manager.page(job.id, table="uncertainty")["total"] == 40
    mask_page = manager.page(job.id, limit=6)
    assert len(mask_page["imputed"]) == 6


def test_cancel_and_errors(tmp_path, fake_engine, toy_preprocessor, toy_reference):
    manager = JobManager(tmp_path, fake_engine, chunk_rows=8)

    def boom(job):
        raise RuntimeError("model exploded")

    job = _wait(manager, manager.submit(_job(), boom).id)
    assert job.status == "error" and "model exploded" in job.error

    def slow(job):
        for index in range(200):
            manager._progress(job, index, 200, "tick")
            time.sleep(0.01)

    job = manager.submit(_job(), slow)
    time.sleep(0.1)
    manager.cancel(job.id)
    assert _wait(manager, job.id).status == "cancelled"
    manager.delete(job.id)
    with pytest.raises(KeyError):
        manager.get(job.id)


def test_run_options():
    defaults = {"flow_steps": 128, "refinement_rounds": 2}
    assert RunOptions.parse({}, defaults).flow_steps == 128
    assert RunOptions.parse({"flow_steps": "0"}, defaults).flow_steps == 0
    with pytest.raises(ValueError):
        RunOptions.parse({"seed": -1}, defaults)
    with pytest.raises(ValueError):
        RunOptions.parse({"refinement_rounds": 1.5}, defaults)


# ----------------------------------------------------------- real checkpoints
@pytest.mark.skipif(not real_checkpoints(), reason="no trained checkpoints under artifacts/")
def test_real_checkpoints_describe_without_torch(tmp_path):
    from conftest import REPO
    from tabjepa_studio.reference import Reference

    entries = ModelRegistry([REPO / "artifacts"]).scan()
    assert entries and all(entry.header is not None for entry in entries), [e.error for e in entries]
    assert len({entry.id for entry in entries}) == len(entries)
    for path in real_checkpoints():
        header = peek_checkpoint(path)
        from tabjepa.data.preprocessing import TabularPreprocessor

        pre = TabularPreprocessor.from_state_dict(header["preprocessor"])
        reference = Reference(pre, path, header["split"])
        description = describe_schema({"id": "x"}, pre, reference)
        assert len(description["columns"]) == len(pre.schema.column_names)
        for column in description["columns"]:
            if column["family"] == "numeric":
                assert column["numeric"]["min"] <= column["numeric"]["max"]
            else:
                assert column["categories"]
        # Every schema accepts an unconditional request and a per-column equals on
        # the most frequent category / median of each column.
        conditions = []
        for column in description["columns"]:
            if column["family"] == "discrete":
                conditions.append({"column": column["name"], "op": "equals", "value": column["categories"][0]["value"]})
        parse_generation(pre, {"rows": 5}, 100)
        for condition in conditions:
            parse_generation(pre, {"scenarios": [{"rows": 5, "conditions": [condition]}]}, 100)


# ------------------------------------------------------- audit regressions
def test_declared_missing_tokens_and_duplicate_headers(toy_preprocessor):
    frame = toy_frame(10, seed=21)
    frame["color"] = frame["color"].astype(object)
    frame.loc[0, "color"] = "unknown"
    prepared = prepare_imputation(toy_preprocessor, _csv(frame), observed_null_columns=["color"])
    assert prepared.report["can_run"] and pd.isna(prepared.frame.loc[0, "color"])
    assert not prepared.targets.loc[0, "color"]  # a declared "unknown" is real absence here
    assert any("declared missing-value tokens" in item for item in prepared.report["warnings"])
    with pytest.raises(ValueError, match="duplicate column names"):
        read_csv_upload(b"color,color\nred,blue\n")


def test_marginal_derived_targets_follow_their_source(toy_preprocessor, toy_reference):
    spec = _spec(toy_preprocessor, [{"column": "level", "op": "in", "values": ["low", "high"]},
                                    {"column": "level_num", "op": "between", "min": 1, "max": 3}], rows=200)
    frame = marginal_frame(spec.scenarios[0], toy_preprocessor, toy_reference, np.random.default_rng(4))
    expected = frame["level"].map({"low": 1, "mid": 2, "high": 3})
    assert (frame["level_num"] == expected).all()
    fixed = _spec(toy_preprocessor, [{"column": "level", "op": "equals", "value": "mid"},
                                     {"column": "level_num", "op": "between", "min": 1, "max": 3}], rows=50)
    frame = marginal_frame(fixed.scenarios[0], toy_preprocessor, toy_reference, np.random.default_rng(4))
    assert (frame["level_num"] == 2).all()


def test_condition_csv_checks_precision_and_constraints(toy_preprocessor):
    with pytest.raises(ConditionError, match=r"decimal place.*rows \[1\]"):
        check_condition_frame(toy_preprocessor, pd.DataFrame({"amount": [12.345, 3.5]}), 100)
    with pytest.raises(ConditionError, match=r"level_mapping.*rows \[2\]"):
        check_condition_frame(toy_preprocessor, pd.DataFrame({"level": ["low", "high"], "level_num": [1, 1]}), 100)
    with pytest.raises(ConditionError, match="no_detail_without_flag"):
        check_condition_frame(toy_preprocessor, pd.DataFrame({"flag": ["N"], "detail": ["alpha"]}), 100)
    frame = pd.DataFrame({"color": ["unknown", "red"]})
    warnings = check_condition_frame(toy_preprocessor, frame, 100)
    assert warnings and pd.isna(frame.loc[0, "color"])


def test_rows_must_be_finite(toy_preprocessor):
    for rows in (float("nan"), float("inf")):
        with pytest.raises(ConditionError, match="positive integer"):
            parse_generation(toy_preprocessor, {"scenarios": [{"rows": rows}]}, 100)
    with pytest.raises(ValueError, match="JSON object"):
        RunOptions.parse([1, 2], {"flow_steps": 1, "refinement_rounds": 0})


def test_completions_with_clashing_upload_columns(tmp_path, fake_engine, toy_preprocessor, toy_reference):
    manager = JobManager(tmp_path, fake_engine, chunk_rows=16)
    frame = toy_frame(12, seed=22)
    frame.loc[::2, "visits"] = np.nan
    frame.insert(0, "completion", 7)
    frame.insert(0, "source_row", np.arange(12) + 100)
    prepared = prepare_imputation(toy_preprocessor, _csv(frame))
    job = manager.submit(_job("impute"), manager.imputation_work(
        loaded_fn=lambda: FakeLoaded(toy_preprocessor), prepared=prepared, completions=2,
        options=RunOptions(), reference=toy_reference))
    job = _wait(manager, job.id)
    assert job.status == "done", job.error
    result = pd.read_csv(manager.file(job.id, "result"))
    assert list(result.columns[:4]) == ["_source_row", "_completion", "source_row", "completion"]
    assert (result["source_row"] == np.repeat(np.arange(12) + 100, 2)).all()


@pytest.mark.skipif(not real_checkpoints(), reason="no trained checkpoints under artifacts/")
def test_every_real_holdout_passes_its_own_preflight():
    """A model's own held-out rows (booleans, int-coded categories, nulls) must be accepted."""

    from tabjepa.data.preprocessing import TabularPreprocessor
    from tabjepa_studio.reference import Reference

    for path in real_checkpoints():
        holdout = path.parent / "holdout.csv"
        if not holdout.is_file():
            continue
        header = peek_checkpoint(path)
        pre = TabularPreprocessor.from_state_dict(header["preprocessor"])
        upload = read_csv_upload(holdout.read_bytes())
        upload.iloc[::3, 0] = np.nan
        prepared = prepare_imputation(pre, upload.head(300), invalid_policy="impute")
        assert prepared.report["can_run"], (path, prepared.report["errors"])
        from tabjepa.canonical import canonical_key

        for column in prepared.report["columns"]:
            if not column["invalid"]:
                continue
            # Only a *learned* vocabulary can miss a held-out value (a category seen
            # only outside the training split); a declared one never should.
            feature = pre.schema.feature(column["name"])
            assert not feature.categories, (path, column)
            known = {canonical_key(v) for v in pre.categories(column["name"])}
            assert not any(canonical_key(v) in known for v in column["invalid_examples"]), (path, column)
        reference = Reference(pre, path, header["split"])
        summary = summarize(read_csv_upload(holdout.read_bytes()), pre, reference)
        for column in summary["columns"]:
            if column["family"] == "discrete" and column["similarity"] is not None:
                # Identical to the reference up to held-out values outside the vocabulary.
                assert column["similarity"] > 0.98, (path, column["name"], column["similarity"])
