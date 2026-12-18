# Dataset metadata

[Metadata files](metadata) are versioned descriptions of input parsing, column meaning and constraints. Training and evaluation share the same schema. The [configuration](CONFIG_INSTRUCTION.md) sets the order of generation.

## Minimal example

```yaml
metadata_version: 1
dataset:
  name: my_table
  grain: one row per visit
csv:
  header: true
  delimiter: ","
  null_values: ["", "?"]
columns:
  - name: visits
    type: count
    nullable: false
    bounds: {lower: 0}
    relationship_groups: [activity]
  - name: duration
    type: continuous
    nullable: false
    bounds: {lower: 0}
    relationship_groups: [activity]
  - name: purchased
    type: boolean
    role: target
    categories: ["False", "True"]
constraints:
  - name: no_visits_zero_duration
    type: derived_mapping
    severity: hard
    enforcement: repair
    source: visits
    target: duration
    mapping: {0: 0}
```

Use stable column names, a clear row grain and a consistent null convention. Configure source-specific options such as `encoding`, `skiprows`, `strip_whitespace` and `decimal` under `csv`. Use column-level `missing_values` for sentinels that mean absence only in one field. Generated CSVs use headers, commas and blank nulls.

## Field semantics

- Use `continuous` for measurements, `count` for integers, and `date` with `date_format` for calendar days. Declare physical bounds and decimal precision where meaningful. Date bounds use the declared format. Numeric features use quantile encoding. Likelihood heads teach the model to reconstruct them.
- Use `categorical` for nominal labels such as ZIP codes, `ordinal` for ordered levels and `boolean` for two-valued flags. Quote labels that YAML might interpret as numbers or Booleans. Declare `categories` for a known domain or omit it to learn a vocabulary from training rows.
- Use `role: target` for the outcome used by the utility and imputation benchmarks. Use `role: derived` plus `derived_from` for a deterministic companion. Place both in one block with the source first. A partial implication such as zero visits implying zero duration belongs in a rule.
- Set `nullable` and document `missing_semantics`. An observed absence carries information. A deliberately hidden value carries none. Relationship groups influence masks and attention. They can include correlated fields that vary independently.

## Rules used by the suite

| Rule | Meaning | Example |
| --- | --- | --- |
| `derived_mapping` | Known keys imply target values. `exclusive: true` also reserves mapped outputs for those keys. | Adult education and education number, Shoppers counts and durations |
| `conditional_missing` | A trigger requires a null. With `exclusive: true` a known non-trigger requires a present target. | Bank campaign history, Adult occupation |
| `ordering` | Comparable observed values follow nondecreasing order. | California bedrooms and rooms, MAGIC width and length |
| `year_sum_limit` | The sum of known terms must fit within the year of a known date. | Enrollment year plus completed years of study at graduation |

Use `enforcement: validate` for ordering and year bounds. Mapping and missingness rules can request `repair` on mutable fields. Unresolved hard violations trigger rejection. Validation reports also count soft violations. Supply only rules justified by domain knowledge. Heart and Fraud rely on their column domains and relationship groups.

The runner snapshots metadata and fingerprints its bytes. A changed file requires a new run. When moving an existing checkpoint, use its archived `metadata.yaml` and an identical source CSV. Keep the source, snapshots and generated artifacts private.
