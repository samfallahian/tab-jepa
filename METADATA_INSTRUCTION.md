# Dataset Metadata Instructions

TabJEPA-Flow ingests two user-owned files:

1. one CSV containing all rows;
2. one YAML metadata file describing how to parse and model that CSV.

The training configuration points to both files:

```yaml
data:
  csv_path: data/my-dataset.csv
  metadata_path: metadata/my-dataset.yaml
```

The complete Adult example is [`metadata/adult.yaml`](metadata/adult.yaml). The metadata loader validates the contract before splitting data or constructing the model, so malformed types, undeclared columns, invalid categories, missing non-nullable values, and unsupported constraints fail early.

## 1. Complete metadata template

```yaml
# Required. Incremented only when the metadata contract changes incompatibly.
metadata_version: 1

# Required dataset identity plus optional descriptive provenance.
dataset:
  name: my_dataset
  version: "1.0"
  description: Short human-readable purpose of the dataset.
  source: https://example.org/dataset
  license: License name or internal-use terms
  citation: Optional citation text
  owner: Optional organizational owner

# Optional CSV parsing section. Values below show defaults unless noted.
csv:
  header: true
  delimiter: ","
  encoding: utf-8
  quotechar: '"'
  escapechar: null
  comment: null
  skiprows: 0
  skipinitialspace: false
  strip_whitespace: true
  null_values: []
  keep_default_na: true
  allow_extra_columns: false
  decimal: "."
  thousands: null

# Required. Include every expected CSV column, even ignored columns and IDs.
columns:
  - name: record_id
    role: identifier

  - name: age
    role: feature
    type: count
    nullable: false
    missing_semantics: unknown
    missing_values: ["not recorded"]
    transform: quantile
    decoder: mixture_logistic
    bounds:
      lower: 0
      upper: 120
    relationship_groups: [demographics]

  - name: annual_income
    role: target
    type: continuous
    nullable: true
    missing_semantics: not_collected
    transform: log1p_quantile
    decoder: zero_inflated_mixture_logistic
    # Use 2 for currency with cents, 0 for integer-valued currency,
    # or omit for unrestricted continuous output.
    decimal_places: 2
    bounds:
      lower: 0
    relationship_groups: [finance]

  - name: education_level
    role: feature
    type: ordinal
    nullable: false
    categories: [primary, secondary, bachelors, masters, doctorate]
    transform: ordered_vocabulary
    relationship_groups: [education]

  - name: postal_code
    role: feature
    type: categorical
    nullable: true
    transform: vocabulary
    high_cardinality_threshold: 20000
    relationship_groups: [geography]

  - name: internal_note
    role: ignore

# Optional supported row constraints.
constraints:
  - name: education_code_matches_level
    type: derived_mapping
    severity: hard
    enforcement: repair
    source: education_level
    target: education_code
    mapping:
      primary: 1
      secondary: 2
      bachelors: 3
      masters: 4
      doctorate: 5

  - name: unemployed_has_no_employer
    type: conditional_missing
    severity: hard
    enforcement: repair
    if:
      column: employment_status
      equals: unemployed
    target: employer
```

## 2. `metadata_version`

- Required: yes
- Type: integer
- Current value: `1`

The loader rejects missing or unsupported versions. This prevents a newer program from silently interpreting an older metadata layout incorrectly.

## 3. `dataset`

### `dataset.name`

- Required: yes
- Type: non-empty string

A stable machine-readable dataset name. It is embedded in checkpoints, validation output, generated artifact metadata, and the reconstructed schema.

Use lowercase letters, numbers, underscores, or hyphens when possible. Changing the name should mean the dataset definition has materially changed.

### Optional descriptive fields

All other `dataset` keys are preserved as checkpoint metadata but do not change model behavior. Recommended fields are:

- `version`: version of the source data or metadata definition;
- `description`: intended population and purpose;
- `source`: origin URL, database, or internal system;
- `license`: usage restrictions;
- `citation`: attribution text;
- `owner`: responsible team;
- `created_at` or `snapshot_date`: data snapshot information;
- `notes`: important caveats.

Do not put secrets, credentials, tokens, or personally identifying records in metadata because it is copied into model checkpoints.

## 4. `csv` parsing

The parsing section describes the physical file before feature preprocessing.

### `csv.header`

- Type: boolean
- Default: `true`

When `true`, the first non-skipped row contains column names. When `false`, column names are assigned in the exact order of the `columns` list.

### `csv.delimiter`

- Type: one-character string
- Default: `","`

Examples include comma `","`, tab `"\t"`, pipe `"|"`, and semicolon `";"`.

### `csv.encoding`

- Type: string
- Default: `utf-8`

Examples: `utf-8`, `utf-8-sig`, or `latin-1`. Prefer UTF-8 when producing new files.

### `csv.quotechar`

- Type: one-character string
- Default: double quote

Character enclosing values that contain delimiters or line breaks.

### `csv.escapechar`

- Type: one-character string or `null`
- Default: `null`

Optional escape character used by the source CSV.

### `csv.comment`

- Type: one-character string or `null`
- Default: `null`

When present, text after this character is ignored by the CSV parser. Avoid enabling it when the character can legitimately appear in categorical values.

### `csv.skiprows`

- Type: nonnegative integer
- Default: `0`

Number of physical rows skipped before parsing the header or data.

### `csv.skipinitialspace`

- Type: boolean
- Default: `false`

Removes whitespace immediately following a delimiter. The provided `adults.csv` requires `true` because values appear as `, State-gov`.

### `csv.strip_whitespace`

- Type: boolean
- Default: `true`

Strips leading and trailing whitespace from all string-valued cells after parsing. This prevents accidental categories such as `"Private"` and `" Private"` from becoming distinct.

### `csv.null_values`

- Type: list of strings
- Default: empty list

Global tokens interpreted as natural missing values in any column. The Adult example declares `"?"`.

Do not add a token that is a legitimate category. Per-column missing tokens should instead use `columns[].missing_values`.

### `csv.keep_default_na`

- Type: boolean
- Default: `true`

When enabled, pandas also recognizes its standard NA tokens. Set to `false` when strings such as `NA` are valid categories rather than missing values.

### `csv.allow_extra_columns`

- Type: boolean
- Default: `false`

When `false`, every CSV column must have metadata. This is the safest setting because newly added source columns cannot be silently ignored.

When `true`, columns absent from metadata are discarded. Explicit `role: ignore` is preferred because it records that the omission is intentional.

### `csv.decimal`

- Type: one-character string
- Default: `"."`

Decimal separator for numerical columns.

### `csv.thousands`

- Type: one-character string or `null`
- Default: `null`

Optional thousands separator, such as `","`. Ensure it does not conflict with the CSV delimiter unless numerical values are properly quoted.

## 5. `columns`

The metadata must list every expected CSV column exactly once. Column names are case-sensitive after leading and trailing whitespace is removed from the header.

### `columns[].name`

- Required: yes
- Type: non-empty string

Must match the CSV header, or provide the assigned name/order when `csv.header: false`.

### `columns[].role`

- Required: no
- Default: `feature`
- Values: `feature`, `target`, `derived`, `identifier`, `ignore`

| Role | Behavior |
|---|---|
| `feature` | Included in representation learning and generation |
| `target` | Included like a feature and marked as an evaluation/conditioning target |
| `derived` | Included in the model and normally repaired by a deterministic constraint |
| `identifier` | Required in the input CSV but excluded from training and generated output |
| `ignore` | Required in the input CSV but excluded from training and generated output |

The current generative model treats `feature` and `target` symmetrically during unsupervised training. `target` records intended downstream use; it does not make the model supervised.

Identifier values such as UUIDs, account numbers, or row IDs should not be modeled as ordinary high-cardinality categoricals. Allocate new identifiers after generation.

### `columns[].type`

- Required: yes for `feature`, `target`, and `derived`
- Not required for `identifier` or `ignore`
- Values: `continuous`, `count`, `discrete`, `integer`, `ordinal`, `categorical`, `category`, `boolean`

Aliases:

- `discrete` and `integer` map to `count`;
- `category` maps to `categorical`.

Choose types by semantics, not only storage dtype:

| Type | Use for | Avoid for |
|---|---|---|
| `continuous` | Measurements with meaningful interpolation | IDs and unordered codes |
| `count` | Integer counts or integer-valued measurements | Ordered labels without metric distance |
| `ordinal` | Ordered categories such as low/medium/high | Unordered names |
| `categorical` | Nominal categories | Unique identifiers |
| `boolean` | Exactly two declared states | Nullable three-state values unless `nullable: true` |

Datetime and relational/entity-key generation are not implemented in the current vertical slice. Decompose datetimes into modeled components or mark them ignored until a dedicated decoder is added.

### `columns[].nullable`

- Type: boolean
- Default: `false`

If `false`, ingestion fails when the column contains a global default NA, a `csv.null_values` token, or a per-column missing token. If `true`, natural missingness is retained as a separate learned value state.

### `columns[].missing_semantics`

- Type: string
- Default: `unknown`

Recommended values include:

- `unknown`;
- `not_collected`;
- `not_applicable`;
- `withheld`;
- a domain-specific label.

This is currently descriptive checkpoint metadata. The model distinguishes natural missingness from artificial JEPA masking, but does not yet learn separate embeddings for multiple natural-missing reasons in one column.

### `columns[].missing_values`

- Type: list of strings
- Default: empty list

Tokens interpreted as missing only in this column. Values are whitespace-normalized before comparison.

### `columns[].transform`

- Required: no; defaults by type

| Type | Supported transforms | Default |
|---|---|---|
| `continuous` | `quantile`, `log1p_quantile` | `quantile` |
| `count` | `quantile`, `log1p_quantile` | `quantile` |
| `ordinal` | `ordered_vocabulary` | `ordered_vocabulary` |
| `categorical` | `vocabulary` | `vocabulary` |
| `boolean` | `vocabulary` | `vocabulary` |

Use `log1p_quantile` for nonnegative or signed heavy-tailed values such as monetary amounts. It applies a signed `log1p` before the empirical quantile transform and is reversible.

### `columns[].decoder`

- Required: no; defaults by type

Supported numerical decoders:

- `mixture_logistic`;
- `zero_inflated_mixture_logistic`.

Use zero inflation when exact zero is a genuine point mass rather than simply a small numerical value. Categorical, ordinal, and boolean columns use a categorical probability head.

### `columns[].decimal_places`

- Type: integer from `0` through `12`, or omitted
- Default for `continuous`: omitted, preserving unrestricted decimals
- Effective default for `count`: `0`
- Valid for: `continuous` and `count`

Controls output precision independently of the statistical feature type:

```yaml
# Continuously modeled, but generated as whole-number values.
- name: transaction_amount_whole_units
  type: continuous
  decimal_places: 0

# Continuously modeled currency with cents.
- name: transaction_amount
  type: continuous
  decimal_places: 2

# Continuously modeled measurement with unrestricted output precision.
- name: temperature
  type: continuous
  # decimal_places omitted
```

This distinction is useful when interpolation and continuous density modeling make sense, but the stored domain has fixed precision. It does not convert a continuous column into a categorical or count model.

The setting is enforced in three places:

1. ingestion rejects source values with greater precision than declared;
2. inverse transformation rounds generated values to the declared precision;
3. constraint repair reapplies precision before CSV output.

`decimal_places: 0` produces nullable integer output rather than strings such as `178047.0`. Count columns are intrinsically integral and may omit the field or explicitly set it to `0`. A count column cannot request nonzero decimal places.

### `columns[].bounds`

- Type: mapping
- Fields: `lower`, `upper`; either may be omitted

Bounds are validated on observed CSV values and enforced after inverse transformation during generation. Count columns must also contain integer-valued observations.

Example:

```yaml
bounds:
  lower: 0
  upper: 100
```

Use domain-valid bounds, not merely training-set minima and maxima, unless the source definition makes those extrema hard limits.

### `columns[].categories`

- Type: ordered YAML list
- Required for: `ordinal` and `boolean`
- Optional for: `categorical`

For ordinal columns, list categories from lowest to highest. For booleans, declare exactly two values. When categories are declared, ingestion rejects any observed value outside the list.

For nominal categoricals with unknown or evolving vocabularies, omit `categories`; the vocabulary is fitted on the training split only. Unseen validation categories receive an `[UNKNOWN]` state.

### `columns[].high_cardinality_threshold`

- Type: positive integer
- Default: `20000`

Marks when a categorical vocabulary should be considered high-cardinality. The reversible vocabulary and checkpoint preserve all repeated categories. The current decoder still uses exact softmax; adaptive/hierarchical decoding is a planned optimization, so identifier-like columns must use `role: identifier` rather than relying on this threshold.

### `columns[].relationship_groups`

- Type: list of strings
- Default: empty list

Declares domain-informed column groups. Columns sharing a group receive a minimum relationship score and can be masked together during JEPA training.

Examples: `demographics`, `employment`, `finance`, `household`, `laboratory`, `outcomes`.

A column may belong to multiple groups. These are priors, not causal claims.

### `columns[].derived_from`

- Type: column-name string or `null`
- Default: `null`

Records the primary source of a derived field. To enforce the relationship, also declare a supported constraint. This field alone does not calculate or repair the target.

## 6. Constraints

Constraints operate both before decoder sampling and after generated values are
inverse-transformed. Observed context can imply a deterministic value, structural
missingness, or a restricted categorical support; those restrictions are applied
before sampling. Numerical bounds are defined directly on columns, while cross-column
rules appear in the top-level `constraints` list.

Every constraint has:

- `name`: unique descriptive name;
- `type`: supported constraint implementation;
- `severity`: `hard` or `soft`;
- `enforcement`: `repair` or `validate`;
- `weight`: optional nonnegative multiplier for differentiable penalties; default `1.0`.

`repair` reports the number of violations and modifies generated rows. `validate` reports violations without changing values.

Every hard rule is validated again afterward. Unresolved hard violations trigger
bounded rejection sampling in high-level synthesis and imputation; exhausting the
attempt limit raises an error. Immutable user conditions and observed imputation
cells are never repaired.

### `derived_mapping`

Maps categories from one modeled column to deterministic values in another modeled column:

```yaml
- name: education_matches_code
  type: derived_mapping
  severity: hard
  enforcement: repair
  source: education
  target: education_code
  mapping:
    high-school: 1
    bachelors: 2
    masters: 3
```

The target should normally use `role: derived` and identify the source with `derived_from`.

### `conditional_missing`

Requires a target column to be missing when another column equals a particular value:

```yaml
- name: unemployed_has_no_employer
  type: conditional_missing
  severity: hard
  enforcement: repair
  if:
    column: employment_status
    equals: unemployed
  target: employer
```

Both referenced columns must be modeled, and the target should be nullable.

Observed context also restricts decoder support for these rules:

- `derived_mapping`: a known source forces its mapped target; a known target restricts
  a discrete source to categories that map back to it;
- `conditional_missing`: a matching known source forces target missingness; a known
  observed target removes the trigger from a discrete source's support.

Constraint reports include counts before and after repair, performed repairs,
unresolved hard violations, rejection attempts, and an overall validity property.

Unsupported constraint types are rejected rather than ignored. Additional algebraic, comparison, uniqueness, and relational constraints remain future extensions.

## 7. Ingestion validation

Before training, the loader checks:

- metadata version;
- dataset name;
- non-empty and unique column definitions;
- supported roles, types, transforms, and constraints;
- CSV file existence and parseability;
- required and unexpected CSV columns;
- numerical conversion;
- integer validity for count columns;
- declared numerical bounds and decimal precision;
- non-nullable missing values;
- ordinal and boolean category declarations;
- observed values against declared category support;
- constraint references to modeled columns.

Vocabulary fitting, empirical quantiles, and relationship estimation happen only after the train/validation split, preventing validation leakage.

## 8. Running the attached Adult CSV

The supplied file can be run without copying it into the repository:

```bash
tabjepa-train \
  --config configs/adult-smoke.yaml \
  --csv-path /Users/deeplearning/Downloads/adults.csv \
  --metadata-path metadata/adult.yaml
```

For the full configuration:

```bash
tabjepa-train \
  --config configs/adult.yaml \
  --csv-path /Users/deeplearning/Downloads/adults.csv
```

Command-line paths override the corresponding values in the training YAML. The checkpoint stores the fitted preprocessing state and resolved dataset schema, so the original metadata is not required merely to sample from that checkpoint.

## 9. New-dataset checklist

Before training a new dataset:

1. Ensure one row represents one independently generated record.
2. Give the CSV stable, unique column names.
3. List every CSV column in metadata.
4. Mark identifiers and unsupported free text as `identifier` or `ignore`.
5. Select semantic types rather than trusting inferred CSV dtypes.
6. Declare missing tokens and nullability explicitly.
7. Provide exact ordinal order and boolean categories.
8. Choose domain bounds, decimal precision, and numerical transforms.
9. Identify genuinely zero-inflated numerical columns.
10. Add meaningful relationship groups.
11. Encode deterministic cross-column rules using supported constraints.
12. Run the smoke configuration and inspect ingestion errors.
13. Inspect generated preview rows and constraint repair counts.
14. Use a distinct output directory before starting a full experiment.
