# TabJEPA Studio

TabJEPA Studio is a browser GUI for trained TabJEPA-Flow checkpoints. Pick a saved model,
then generate rows (freely or under conditions) or upload an incomplete CSV and have the
model fill it in. Results appear as a summary card and a paginated table, and every
result can be downloaded as CSV.

The app contains no dataset knowledge. Every column, vocabulary, numeric range, precision,
nullability rule and constraint it shows comes from the checkpoint being used, so a new
dataset, or new columns in an existing one, appear in the GUI as soon as a model trained
on them is saved. Nothing in `webapp/` needs to change.

```
webapp/
  backend/     FastAPI service (package tabjepa_studio) that wraps the tabjepa library
  frontend/    React + TypeScript single-page app (Vite)
  start.sh     starts both for local use
```

## 1. Install and run

The backend runs in the same Python environment as `tabjepa` itself, because it calls the
library directly (`load_checkpoint`, `synthesize`, `impute`, `complete_rows`). From the
repository root:

```bash
source .venv/bin/activate                 # the environment you train with
uv pip install -e .                       # tabjepa (skip if already installed)
uv pip install -r webapp/backend/requirements.txt
cd webapp/frontend && npm install && cd ../..
```

Then start both processes:

```bash
webapp/start.sh
```

and open <http://localhost:5173>. The script runs the API on port 8000 and the Vite dev
server on 5173; the dev server proxies `/api` to the API, so there is one origin and no
CORS setup. To run them separately:

```bash
# terminal 1
cd webapp/backend
uvicorn tabjepa_studio.api:app --port 8000

# terminal 2
cd webapp/frontend
npm run dev
```

For a single-process setup, build the frontend once with `npm run build`. The backend then
serves the built app from `webapp/frontend/dist` at <http://localhost:8000>, with the API
under `/api` on the same port.

Node 18 or newer and Python 3.10–3.13 are required (`npm test` needs Node 22.6 or newer;
see section 10).

## 2. Where models come from

On startup, and whenever you press **Rescan**, the backend searches the configured model
directories recursively for `.pt` files. By default that is the repository's `artifacts/`
folder, so both `tabjepa-train` output (`artifacts/<dataset>/checkpoint.pt`) and benchmark
runs (`artifacts/runs/<timestamp>/checkpoints/<dataset>/checkpoint.pt`) are found. Symlinks
such as `artifacts/runs/latest` are not followed, so nothing is listed twice. Point
`TABJEPA_MODEL_DIRS` at other folders to add them (colon-separated on macOS and Linux).

Listing is fast because the backend reads only the small pickled header of each checkpoint
(schema, fitted vocabularies, quantile grids, sampling defaults) and skips the weights. The
weights are loaded on the first run against a model and kept in a small in-memory cache.
A checkpoint rewritten in place (retrained to the same path) is detected by its
modification time, and the next request uses the new file.
Checkpoints in a format the installed `tabjepa` cannot load (anything before format 3) are
listed but cannot be selected.

Checkpoints are Python pickles, just as `torch.load(..., weights_only=False)` treats them
in the CLIs. Only point the studio at directories you trust.

When a `holdout.csv` sits next to a checkpoint (every training run writes one), it becomes
the *reference*: the real, held-out rows the GUI compares everything against. Without it,
the reference falls back to what the checkpoint stores: exact training frequencies for
categories and an approximation for numbers reconstructed from the fitted quantile grid.
The GUI says which one is in use.

## 3. The screen

The dark column on the left is the model's schema. Each column is listed with its type
(`real`, `int`, `cat`, `bool`, `ord`), its allowed values or range, whether it is
nullable, whether it is rebuilt from another column, and a small chart of its reference
distribution. While you are building conditions, selecting a column adds a condition on it
to the active scenario.

The right side has three tabs: **Generate**, **Impute a CSV** and **Runs**. When a run
starts, its progress, summary and rows appear underneath the form that started it, so you
can adjust and rerun without losing sight of the last result.

## 4. Generating rows

### Unconditional generation

Leave the scenario without conditions, set the number of rows and press **Generate**.
Every column is sampled from the model with the same library call, defaults and seeding as
`tabjepa-sample --rows N`. Requests larger than one chunk (2,048 rows by default) are
drawn chunk by chunk from the same seeded generator, so they are equally reproducible but
not bit-identical to a single CLI call.

### Conditions

A condition fixes or restricts one column. Which conditions a column accepts is decided by
its schema, not by its name:

| Condition | Available for | What you choose |
|---|---|---|
| **is** | every column | one category from the model's vocabulary, or one number inside the allowed range |
| **is one of** | categorical, boolean and ordinal columns | several categories, optionally with your own proportions |
| **is between** | numeric columns | a minimum and a maximum inside the allowed range |
| **is missing** | nullable columns only | nothing; the cell is fixed as empty |

The GUI makes invalid conditions impossible to express, and the backend checks every rule
again before anything runs:

* **Categories** are picked from a list of exactly the values the checkpoint was fitted
  on, shown with their training frequency. The search box only filters that list; there
  is no way to type a new category. Values are matched the way `tabjepa` matches them, so
  an integer-coded category written `2.0` in a CSV is the same as `2`.
* **Numbers** must lie inside the column's allowed range and at its output precision
  (whole numbers for `count` columns, `decimal_places` for others). The allowed range is
  the *training range* intersected with the declared `bounds`. The training range matters
  because the model's encoder clamps anything outside it: conditioning `age` on 120 for a
  model trained up to 90 would silently be treated, and written back, as 90. The GUI
  therefore refuses such values instead of letting them be rewritten. Each numeric
  condition shows the range and the reference quartiles to help pick a sensible value.
* **Missing** is offered only for columns declared `nullable`.
* **Declared constraints** narrow the remaining choices. With a `derived_mapping` (for
  example `education` → `education-num`), fixing the source pins the target to its mapped
  value. With a `conditional_missing` rule (for example `workclass = Never-worked` makes
  `occupation` empty), the target must be conditioned as missing, and values that would
  force a conflicting column empty are shown struck through. Learned derived columns
  (`role: derived` without a hand-written mapping) are handled the same way.

### Scenarios

A request can contain several scenarios, each with its own row count and conditions; the
output is one table. Use this for balanced or contrastive sets, for example 1,000 rows with
`income is >50K` and 1,000 rows with `income is <=50K`. With more than one scenario you can
add a `scenario` column that records which scenario produced each row. **Duplicate** copies
a scenario so you can change one condition.

### How "is one of" and "is between" are generated

The model conditions on exact cell values, so a condition that allows several values needs
a strategy. When a scenario contains one, the form asks which to use:

* **Assign a value to each row** (default). Each row is given one concrete value drawn from
  the reference distribution restricted to your set, and the model conditions on it
  exactly. For **is one of**, rows are split across the chosen categories by their training
  frequencies, or by your proportions if you set them. For **is between**, values are drawn
  from the reference rows inside the interval (or from the fitted quantile grid when no
  reference row falls inside). This is fast and always returns every row. Its limitation is
  that the drawn values do not respond to your *other* conditions: `age is between 18 and
  25` together with `education is Doctorate` draws ages from the overall 18–25 distribution.
* **Keep matching model samples**. Only the exact conditions (`is`, `is missing`) go to the
  model; rows are then kept only when they fall inside every set, and the model is sampled
  again until the scenario is full. This follows the model's own joint distribution
  exactly, but a rare set needs many draws. It stops after 50 draws per requested row and
  returns what it has, with a warning that states the acceptance rate.

### Row-by-row conditions from a CSV

**Row-by-row CSV** accepts a file with one row per output row, exactly like
`tabjepa-sample --conditions-csv`. Every column present in the file is fixed as given, a
blank cell (or a column's declared `missing_values` token) means "condition on missing"
(nullable columns only), and every schema column the file leaves out is generated. Before
the run, the whole file is checked with the rules the library applies (vocabulary,
allowed range, precision, declared constraints) and every problem is reported with its
row number.

### Sampler settings

The collapsed **Sampler settings** panel is pre-filled from the checkpoint's `sampling`
config: flow steps and refinement rounds, plus seed 17 and 10 resampling attempts, which
are the CLI defaults. With the same seed and settings, a run is reproducible. Runs are
processed in chunks of `TABJEPA_STUDIO_CHUNK_ROWS` rows that share one seeded generator, so
reproducibility also assumes the same chunk size.

## 5. Imputing a CSV

Upload a CSV with gaps. Blank cells, each column's declared `missing_values` tokens from
the dataset metadata (for example `unknown`), and any extra null tokens you list (for
example `?`) are filled by the model conditioned on everything observed in the same row. Observed cells
are never changed, and schema columns the file leaves out are generated for every row. This
is the same operation as `tabjepa-impute`.

As soon as a file is chosen, it is checked against the schema and a report lists, per
column, the blanks, the cells that will be filled, and every problem found at once:

* **Unknown categories, non-numeric values, and numbers outside the declared bounds** stop
  the run in `tabjepa`. The report lists them all. Tick **Treat invalid cells as gaps and
  fill them** to turn them into cells for the model to fill instead.
* **Observed cells that contradict a declared constraint** also stop the run; with the same
  option ticked, the dependent cell is regenerated.
* **Numbers with more decimals than the column allows** are rounded to its precision
  (`tabjepa` rejects them; the model rounds its own outputs the same way). This is listed
  as a warning.
* **Observed numbers outside the training range** are accepted by `tabjepa`, but its
  encoder clamps them and the imputed file then contains the clamped value. This is listed
  as a warning so it is never silent.
* **Columns the schema does not know**, such as IDs or notes, are kept unchanged in the
  output by default; untick the option to drop them.
* **Declared missing-value tokens** (a column's `missing_values` in the metadata, which
  the training loader also treats as null) are read as blanks and listed as a warning.
  `tabjepa-impute` does not apply them, so a raw source file works here without
  pre-cleaning.
* **Categories that appear only outside the training split** (possible when the
  vocabulary was learned rather than declared) are unknown to the model and reported as
  invalid.

Three kinds of imputation are available:

1. **Fill every gap once.** One completed table with the same rows as the upload.
2. **Draw several completions per row.** Each input row is completed N times
   independently. The output has `source_row` (the 0-based position of the input row, as
   in `tabjepa-impute`) and `completion` columns so every alternative traces back to its
   input row (if the upload already has columns with those names, the new ones get a
   leading underscore), and a second table, **Per-cell uncertainty**,
   summarises each filled cell across the N draws: missing rate, distinct values, and mean,
   standard deviation, minimum and maximum for numbers, or mode and mode probability for
   categories. Both tables can be downloaded. This matches `--completions-per-row` and
   `--uncertainty-output`.
3. **Blanks that are real answers.** In a nullable column a blank can mean the value
   genuinely does not exist (for example `occupation` when `missing_semantics` is
   `not_collected`). Ticking the column keeps its blanks and lets the model condition on
   them instead of filling them. This matches `--observed-null-columns`. Cells blanked
   because they were invalid are still filled.

Refinement rounds default to 0 for imputation because that is what `tabjepa-impute` does;
raise it in **Sampler settings** if you want the same re-decoding passes generation uses.

## 6. Results

While a run is in progress, a progress bar shows the current chunk. **Cancel run** stops
it after the chunk being processed. Runs are processed one at a time; a second run waits
until the first finishes.

The **summary card** has three parts:

* Headline figures: rows, columns, missing cells, exact duplicate rows, and run time. For
  imputation it also shows cells filled, rows touched, and cells the model deliberately
  left blank (a nullable column, or missingness required by a constraint).
* Run details: the sampler settings, the constraint repairs `tabjepa` made (per declared
  constraint), the largest number of resampling rounds needed, and the conditions of each
  scenario.
* One tile per column, with the output drawn as solid teal bars over the reference in pale
  grey on the same bins or categories, a few statistics against the reference (mean,
  median, standard-deviation ratio and range for numbers; most common value and number of
  distinct values for categories), and a **similarity** score from 0 to 1. For numbers it
  is 1 − the Kolmogorov–Smirnov distance to the reference; for categories, 1 − the total
  variation distance. Conditioned columns are tagged and left out of the average, since
  they are meant to differ. For imputation, **Filled cells only** restricts the tiles to
  the values the model produced.

These are per-column sanity checks. They do not measure cross-column structure, detection
or privacy; use `tabjepa-evaluate` on the downloaded CSV for that.

The **Rows** table is paginated on the server, so only one page is ever sent to the
browser, whatever the size of the result. Choose 25 to 250 rows per page, jump to a page,
or click a column header to sort (ascending, descending, then back to the original order).
Cells the model filled during imputation are highlighted in amber; `∅` marks an empty cell.

**Download CSV** saves the full result. The **Runs** tab lists earlier runs for the
selected model with their status, row count and time; each can be reopened, downloaded or
deleted. Results are stored under `webapp/backend/.studio-jobs/`, so they survive a restart
of the backend.

## 7. New datasets and new columns

Train a model the usual way (a metadata YAML, a config, `tabjepa-train`) and rescan. The
new checkpoint appears in the model list, and its columns, types, vocabularies, ranges,
nullability and constraints drive every form automatically. The same applies when columns
are added to an existing dataset and the model is retrained. The only requirement is that
the checkpoint is readable by the installed `tabjepa` version.

One limit follows from what `tabjepa` supports: `datetime` and `identifier` columns are not
modelled, so declare them `role: ignore` as the metadata guide describes. An imputation
upload can still carry such columns through unchanged as unknown columns. Long
vocabularies (hundreds of ZIP codes, say) are fine; the category picker is searchable.

## 8. Configuration

All settings are environment variables read by the backend at startup.

| Variable | Default | Meaning |
|---|---|---|
| `TABJEPA_MODEL_DIRS` | `<repo>/artifacts` | Directories searched for checkpoints, separated by `:` (`;` on Windows) |
| `TABJEPA_DEVICE` | `auto` | `auto`, `cuda`, `cuda:N`, `mps` or `cpu`, as in the CLIs |
| `TABJEPA_STUDIO_JOBS_DIR` | `webapp/backend/.studio-jobs` | Where results are stored |
| `TABJEPA_STUDIO_MAX_ROWS` | `200000` | Largest generation request or imputation output |
| `TABJEPA_STUDIO_CHUNK_ROWS` | `2048` | Rows per model call; bounds memory and sets progress granularity |
| `TABJEPA_STUDIO_MODEL_CACHE` | `2` | Loaded models kept in memory |
| `TABJEPA_STUDIO_MAX_UPLOAD_MB` | `200` | Largest accepted upload |
| `TABJEPA_STUDIO_FRONTEND` | `webapp/frontend/dist` | Built frontend served at `/` when present |
| `TABJEPA_STUDIO_CORS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed browser origins when the frontend is served elsewhere |

On the frontend side, `TABJEPA_API` changes the dev-server proxy target and `VITE_API_BASE`
points a built frontend at an API on another origin.

## 9. REST API

The frontend uses only these endpoints, which are also usable from scripts. Interactive
documentation is at <http://localhost:8000/docs> while the backend is running.

| Method and path | Purpose |
|---|---|
| `GET /api/health` | Device, model directories, limits |
| `GET /api/models` | Rescan and list checkpoints |
| `GET /api/models/{id}` | Schema, vocabularies, domains, constraints, reference profiles, defaults |
| `POST /api/models/{id}/generate` | Start a generation run (JSON body, below) |
| `POST /api/models/{id}/generate/conditions-csv` | Start a run from a row-by-row conditions CSV (multipart: `file`, `options`) |
| `POST /api/models/{id}/impute/inspect` | Check an upload against the schema without running (multipart) |
| `POST /api/models/{id}/impute` | Start an imputation run (multipart: `file`, `options`) |
| `GET /api/jobs` | List runs; `?model_id=` filters |
| `GET /api/jobs/{job}` | Status, progress, warnings, summary |
| `POST /api/jobs/{job}/cancel` | Cancel a queued or running run |
| `DELETE /api/jobs/{job}` | Delete a finished run and its files |
| `GET /api/jobs/{job}/rows` | One page: `table=result\|uncertainty`, `offset`, `limit` (≤ 1000), `sort`, `desc` |
| `GET /api/jobs/{job}/download` | The full CSV: `table=result\|uncertainty` |

A generation body looks like this (column names and values come from `GET /api/models/{id}`):

```json
{
  "strategy": "marginal",
  "add_scenario_column": true,
  "scenarios": [
    {"name": "high income", "rows": 1000, "conditions": [
      {"column": "income", "op": "equals", "value": ">50K"},
      {"column": "age", "op": "between", "min": 30, "max": 45},
      {"column": "sex", "op": "in", "values": ["Female", "Male"], "weights": [1, 1]}
    ]},
    {"name": "free", "rows": 1000, "conditions": []}
  ],
  "options": {"seed": 17, "flow_steps": 128, "refinement_rounds": 2, "max_rejection_attempts": 10}
}
```

`strategy` is `marginal` (assign a value to each row) or `filter` (keep matching model
samples). The imputation `options` field is a JSON string with `na_values`,
`observed_null_columns`, `invalid_policy` (`error` or `impute`), `extra_columns` (`keep` or
`drop`), `completions_per_row`, and the same sampler settings. Invalid requests return
HTTP 422 with a message naming the scenario, column and rule.

## 10. Development

```bash
# backend tests: no torch and no checkpoint needed; a fake engine stands in for the model
cd webapp/backend
uv pip install -r requirements-dev.txt
pytest

# frontend: type check, condition-rule tests, production build
cd webapp/frontend
npm run typecheck
npm test          # Node >= 22.6; on older Node use: npx tsx src/utils/conditions.test.ts
npm run build
```

`engine.py` is the only backend module that imports torch. Everything else (checkpoint
discovery, schema description, condition validation and expansion, upload checks,
statistics, the job queue) is testable without it, and the backend tests exercise it
against the real checkpoints under `artifacts/` when they exist.

## 11. Troubleshooting

**"No checkpoints found".** Check the directories listed in the message (or
`GET /api/health`), set `TABJEPA_MODEL_DIRS`, and press **Rescan**.

**"torch unavailable" in the top bar.** The backend is running in an environment without
`tabjepa`'s dependencies. Start it from the repository's `.venv`.

**A run fails with unresolved hard constraint violations.** The conditions leave the model
too little room to produce valid rows within the resampling budget. Relax a condition or
raise **Resampling attempts**.

**"Keep matching model samples" returned fewer rows than asked.** The set is rare under the
other conditions; the warning gives the acceptance rate. Widen the set or switch to
**Assign a value to each row**.

**The backend is not reachable.** The frontend expects the API on port 8000 in development;
see `TABJEPA_API` above if it runs elsewhere.
