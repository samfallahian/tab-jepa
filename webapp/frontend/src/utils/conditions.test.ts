// Run with `npm test` (Node >= 22.6, type stripping) or `npx tsx src/utils/conditions.test.ts`.
import assert from "node:assert/strict";
import type { Column, ModelDetail, ScenarioDraft } from "../types";
import {
  canonicalKey,
  changeOperator,
  conditionError,
  newCondition,
  operatorsFor,
  restrictionFor,
  scenarioErrors,
  snap,
} from "./conditions.ts";

const quantiles = { p01: 18, p05: 20, p25: 28, p50: 37, p75: 48, p95: 63, p99: 74, min: 17, max: 90 };
const age: Column = {
  name: "age", kind: "count", role: "feature", nullable: false, missing_semantics: "unknown", transform: "quantile",
  relationship_groups: [], derived_from: null, family: "numeric",
  numeric: { min: 17, max: 90, declared_lower: 17, declared_upper: 100, decimals: 0, step: 1, integer: true },
  reference: { mean: 38, std: 13, quantiles, missing_rate: 0, histogram: { edges: [17, 90], shares: [1] } },
};
const discrete = (name: string, values: string[], nullable = false, derived_from: string | null = null): Column => ({
  name, kind: "categorical", role: "feature", nullable, missing_semantics: "not_applicable", transform: "vocabulary",
  relationship_groups: [], derived_from, family: "discrete",
  categories: values.map((value, i) => ({ value, frequency: i === 0 ? 0.6 : 0.4 / (values.length - 1) })),
  reference: { shares: {}, missing_rate: 0 },
});
const workclass = discrete("workclass", ["Private", "Never-worked", "State-gov"]);
const occupation = discrete("occupation", ["Sales", "Tech-support"], true);
const education = discrete("education", ["HS-grad", "Bachelors"]);
const educationNum: Column = { ...age, name: "education-num", derived_from: "education",
  numeric: { ...age.numeric!, min: 1, max: 16 } };
const code = discrete("code", ["1", "2", "3"]);

const model = {
  id: "m", label: "m", path: "", root: "", size_bytes: 0, modified: "", error: null, dataset: "toy", metadata: {},
  columns: [age, workclass, occupation, education, educationNum, code],
  constraints: [
    { name: "never_worked", kind: "conditional_missing", severity: "hard", enforcement: "repair",
      parameters: { if: { column: "workclass", equals: "Never-worked" }, target: "occupation" } },
    { name: "edu", kind: "derived_mapping", severity: "hard", enforcement: "repair",
      parameters: { source: "education", target: "education-num", mapping: { "HS-grad": 9, Bachelors: 13 } } },
  ],
  derived: { "education-num": { source: "education", mapping: { "HS-grad": 9, Bachelors: 13 } } },
  reference: { source: "holdout", path: null, rows: 10, note: "" },
  defaults: { generate: { flow_steps: 128, refinement_rounds: 2 }, impute: { flow_steps: 128, refinement_rounds: 0 }, seed: 17, max_rejection_attempts: 10 },
  limits: { max_rows: 1000, max_upload_mb: 10 },
} as ModelDetail;

const scenario = (conditions: ScenarioDraft["conditions"]): ScenarioDraft => ({ key: "s", name: "s", rows: 10, conditions });
let passed = 0;
const test = (name: string, fn: () => void) => {
  fn();
  passed += 1;
  console.log(`ok - ${name}`);
};

test("canonical keys match the backend", () => {
  assert.equal(canonicalKey(13), "13");
  assert.equal(canonicalKey("13.0"), "13");
  assert.equal(canonicalKey(" Sales "), "Sales");
  assert.equal(canonicalKey(null), "");
});

test("operators follow the schema", () => {
  assert.deepEqual(operatorsFor(age), ["equals", "between"]);
  assert.deepEqual(operatorsFor(occupation), ["equals", "in", "missing"]);
  assert.deepEqual(operatorsFor(workclass), ["equals", "in"]);
});

test("new conditions start at the mode / median", () => {
  assert.equal(newCondition(workclass, "c").value, "Private");
  assert.equal(newCondition(age, "c").value, 37);
  const between = changeOperator(age, newCondition(age, "c"), "between");
  assert.deepEqual([between.min, between.max], [28, 48]);
  assert.equal(snap(age, 36.6), 37);
});

test("numbers are bounded to the domain and precision", () => {
  const s = (value: number) => scenario([{ key: "a", column: "age", op: "equals", value }]);
  assert.equal(conditionError(model, s(40), s(40).conditions[0]), null);
  assert.match(conditionError(model, s(95), s(95).conditions[0])!, /training range/);
  assert.match(conditionError(model, s(40.5), s(40.5).conditions[0])!, /whole number/);
  const range = scenario([{ key: "a", column: "age", op: "between", min: 50, max: 30 }]);
  assert.match(conditionError(model, range, range.conditions[0])!, /greater than/);
});

test("categories must come from the vocabulary", () => {
  const bad = scenario([{ key: "a", column: "workclass", op: "equals", value: "Astronaut" }]);
  assert.match(conditionError(model, bad, bad.conditions[0])!, /vocabulary/);
  const respelled = scenario([{ key: "a", column: "code", op: "in", values: ["2.0", "3"] }]);
  assert.equal(conditionError(model, respelled, respelled.conditions[0]), null);
  const missing = scenario([{ key: "a", column: "workclass", op: "missing" }]);
  assert.match(conditionError(model, missing, missing.conditions[0])!, /not nullable/);
});

test("conditional missingness restricts both sides", () => {
  const s = scenario([
    { key: "a", column: "workclass", op: "equals", value: "Never-worked" },
    { key: "b", column: "occupation", op: "equals", value: "Sales" },
  ]);
  assert.ok(restrictionFor(model, s, "occupation").mustBeMissing);
  assert.deepEqual(restrictionFor(model, s, "workclass").forbidden?.values, ["Never-worked"]);
  assert.equal(scenarioErrors(model, s).length, 2);
  const ok = scenario([
    { key: "a", column: "workclass", op: "equals", value: "Never-worked" },
    { key: "b", column: "occupation", op: "missing" },
  ]);
  assert.deepEqual(scenarioErrors(model, ok), []);
});

test("derived mappings pin the target", () => {
  const s = scenario([
    { key: "a", column: "education", op: "equals", value: "Bachelors" },
    { key: "b", column: "education-num", op: "equals", value: 9 },
  ]);
  assert.deepEqual(restrictionFor(model, s, "education-num").allowed?.values, ["13"]);
  assert.match(conditionError(model, s, s.conditions[1])!, /follows education/);
  const range = scenario([
    { key: "a", column: "education", op: "in", values: ["HS-grad", "Bachelors"] },
    { key: "b", column: "education-num", op: "between", min: 9, max: 12 },
  ]);
  assert.match(conditionError(model, range, range.conditions[1])!, /must include/);
});

test("a numeric range containing a trigger value is rejected", () => {
  const numericTrigger = {
    ...model,
    constraints: [
      ...model.constraints,
      { name: "minors", kind: "conditional_missing", severity: "hard", enforcement: "repair",
        parameters: { if: { column: "age", equals: 17 }, target: "occupation" } },
    ],
  } as ModelDetail;
  const bad = scenario([
    { key: "a", column: "age", op: "between", min: 17, max: 30 },
    { key: "b", column: "occupation", op: "equals", value: "Sales" },
  ]);
  assert.match(conditionError(numericTrigger, bad, bad.conditions[1])!, /range for age includes 17/);
  const ok = scenario([
    { key: "a", column: "age", op: "between", min: 18, max: 30 },
    { key: "b", column: "occupation", op: "equals", value: "Sales" },
  ]);
  assert.deepEqual(scenarioErrors(numericTrigger, ok), []);
});

test("weights and rows are validated", () => {
  const s = scenario([{ key: "a", column: "workclass", op: "in", values: ["Private", "State-gov"], weights: [0, 0] }]);
  assert.match(conditionError(model, s, s.conditions[0])!, /positive/);
  assert.match(scenarioErrors(model, { ...scenario([]), rows: 0 })[0], /positive/);
});

console.log(`${passed} passed`);
