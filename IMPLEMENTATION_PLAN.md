# TabJEPA-Flow: Implementation Plan

## 1. Objective

Build a deep generative model for heterogeneous tabular data that combines:

1. a type-aware, reversible representation of tabular values;
2. a Joint-Embedding Predictive Architecture (JEPA) that learns predictable cross-column structure;
3. a conditional residual flow model that represents multimodal and irreducible uncertainty;
4. type-specific probabilistic decoders;
5. schema-aware relationship modeling and logical-constraint enforcement.

The central modeling hypothesis is:

> The JEPA predictor should model the conditionally predictable component of a row, while a joint residual flow should model the correlated, multimodal uncertainty that remains.

The same trained model should support:

- unconditional row synthesis;
- class- or feature-conditional synthesis;
- arbitrary-column imputation;
- completion of partially observed rows;
- constrained generation;
- reusable self-supervised row representations.

The initial scope is a **single table with mixed column types**. Multi-table relationships, foreign keys, sequence-valued cells, images, and long free-text fields are future extensions.

---

## 2. Design principles

1. **JEPA is not the full generator.** It predicts target representations from observed context but does not, by itself, define a sufficiently expressive sampling distribution.
2. **Column order is not semantics.** Use column identity, type, and schema metadata embeddings rather than ordinary positional encoding.
3. **Missing is a value state, not a preprocessing nuisance.** Natural missingness, artificial masking, unknown categories, and not-applicable values must remain distinguishable.
4. **Generation must be type-correct by construction.** Continuous, categorical, ordinal, count, and missingness outputs require different likelihoods and sampling logic.
5. **Correlated target columns must be generated jointly.** Independent output heads can reproduce marginals while destroying higher-order relationships.
6. **Hard constraints require hard enforcement.** Differentiable penalties can improve constraint satisfaction but cannot guarantee it.
7. **Every fitted transform uses training data only.** Dataset splitting occurs before vocabularies, quantiles, bins, dependency statistics, or normalization parameters are fitted.
8. **Identifiers are not ordinary categoricals.** Unique or near-unique IDs should normally be excluded, regenerated separately, or modeled through an explicit entity process.

---

## 3. End-to-end architecture

```mermaid
flowchart LR
    X["Mixed-type row"] --> PP["Schema-aware preprocessing"]
    PP --> TOK["Type-aware column tokenizer"]

    TOK --> CORR["Mask and corrupt selected columns"]
    TOK --> TE["EMA target encoder: clean complete row"]

    CORR --> CE["Context set transformer: visible columns"]
    CE --> P["JEPA predictor: target-column queries"]

    TE --> HT["Clean target embeddings"]
    P --> HP["Predicted target embeddings"]

    HT --> RES["Residual targets"]
    HP --> RES
    RES --> FLOW["Conditional joint residual flow"]
    CE --> FLOW

    FLOW --> HS["Sampled target embeddings"]
    HP --> HS
    HS --> DEC["Type-specific probabilistic decoders"]
    DEC --> INV["Inverse transforms"]
    INV --> CONS["Constraint engine and validator"]
    CONS --> OUT["Synthetic or completed row"]
```

### 3.1 Row and token representation

For row \(x=(x_1,\ldots,x_D)\), create one token per column:

\[
e_j = e_{\text{column}(j)}
    + e_{\text{type}(j)}
    + e_{\text{state}(j)}
    + f_j(x_j)
    + e_{\text{schema}(j)}.
\]

Where:

- \(e_{\text{column}(j)}\) identifies the column;
- \(e_{\text{type}(j)}\) identifies continuous, count, ordinal, categorical, or another supported type;
- \(e_{\text{state}(j)}\) distinguishes observed, naturally missing, artificially masked, unknown, and not-applicable states;
- \(f_j\) is a type-specific value encoder;
- \(e_{\text{schema}(j)}\) optionally encodes bounds, group membership, semantic descriptions, or learned relationship metadata.

Add a learned `[ROW]` token for a global row representation. Do not use ordinary sequence positions as the primary indication of column identity.

### 3.2 Context encoder

Use a transformer or set transformer over visible column tokens plus `[ROW]`:

\[
H_C = f_\theta(x_C, C, A),
\]

where \(C\) is the set of visible columns and \(A\) is an optional column-relationship attention bias.

The context encoder must not receive the values of artificially masked target columns. It may receive their column identities only through predictor query tokens.

### 3.3 EMA target encoder

The target encoder has the same architecture as the context encoder and sees the clean row:

\[
H = f_{\bar\theta}(x),
\]

with stop-gradient target representations and exponential-moving-average updates:

\[
\bar\theta \leftarrow \tau\bar\theta + (1-\tau)\theta.
\]

Start \(\tau\) near `0.996` and schedule it toward `0.9999`.

### 3.4 JEPA predictor

For target columns \(T\), construct learned target queries \(q_T\), containing column, type, state, and schema embeddings. A cross-attention predictor estimates their clean representations:

\[
\hat H_T = g_\psi(H_C, q_T).
\]

The initial JEPA objective is cosine distance or normalized Huber distance:

\[
\mathcal L_{\text{JEPA}}
= \frac{1}{|T|}\sum_{j\in T}
\left(1-\cos\left(\hat h_j,\operatorname{sg}(h_j)\right)\right).
\]

The predictor estimates the structurally expected representation, not the complete conditional distribution.

### 3.5 Conditional residual flow

Define target residuals:

\[
r_T = \operatorname{sg}(H_T)-\hat H_T.
\]

The residual flow generates all target-column residuals jointly. For rectified flow:

\[
r_0\sim\mathcal N(0,I), \qquad r_1=r_T,
\]

\[
r_t=(1-t)r_0+t r_1, \qquad t\sim\mathcal U(0,1),
\]

\[
\mathcal L_{\text{flow}}
=\mathbb E\left[
\left\|v_\omega(r_t,t,H_C,\hat H_T,q_T,A)-(r_1-r_0)\right\|_2^2
\right].
\]

At inference, integrate the learned velocity field from noise to a residual sample \(\tilde r_T\), then construct:

\[
\tilde H_T=\hat H_T+\tilde r_T.
\]

The flow network should be a target-token transformer with:

- self-attention among target tokens, preserving joint target dependencies;
- cross-attention to context tokens;
- time embeddings;
- column/type/schema embeddings;
- optional relationship-biased attention.

### 3.6 Type-specific decoders

Each sampled embedding is decoded with a head appropriate to its declared schema type:

\[
p_\phi(x_j,m_j\mid \tilde h_j, H_C, q_j).
\]

The decoder must also be trained on clean target embeddings so that the target representation remains value-informative rather than becoming overly invariant.

---

## 4. Data contract and schema

Implement an explicit schema rather than inferring all behavior from a dataframe dtype.

### 4.1 `FeatureSpec`

Each column specification should contain at least:

```yaml
name: annual_income
kind: continuous
nullable: true
missing_semantics: unknown
transform: log1p_quantile
bounds:
  lower: 0
  upper: null
decoder: zero_inflated_mixture_logistic
relationship_groups:
  - employment
constraints:
  - annual_income >= 0
```

Recommended fields:

- `name`
- `kind`: `continuous`, `count`, `ordinal`, `categorical`, `boolean`, `datetime`, or `identifier`
- `nullable`
- `missing_semantics`: `unknown`, `not_applicable`, `not_collected`, or domain-specific states
- `unknown_category_policy`
- `transform`
- `bounds`
- `categories` or vocabulary policy
- ordered labels for ordinal data
- high-cardinality strategy
- decoder family
- generation eligibility
- conditioning eligibility
- relationship groups
- per-column and cross-column constraints

### 4.2 `DatasetSchema`

The table-level schema should include:

- feature specifications;
- columns excluded from model training;
- identifier regeneration rules;
- conditionable columns;
- column relationship graph;
- row-level logical constraints;
- uniqueness constraints;
- dataset-level constraints;
- optional sensitive attributes for subgroup evaluation;
- train/validation/test split policy.

The serialized schema and fitted preprocessing state are versioned artifacts required for both training and inference.

---

## 5. Data encoding and feature preprocessing

### 5.1 Split before fitting

Perform the split before calculating:

- normalization statistics;
- empirical CDFs or quantile knots;
- category vocabularies and frequencies;
- rare-category groupings;
- mixture parameters;
- mutual information or correlation graphs;
- constraint thresholds learned from data.

Persist fitted transformations. Validation and test sets only call `transform`, never `fit` or `fit_transform`.

### 5.2 Continuous variables

Continuous variables can be skewed, bounded, heavy-tailed, multimodal, zero-inflated, or contain point masses. A single global z-score plus MSE decoder is insufficient.

#### Default continuous pipeline

1. Preserve a natural-missing indicator.
2. Apply a schema transform when domain support is known:
   - `log1p` for nonnegative heavy-tailed values;
   - signed log for heavy-tailed signed values;
   - logit transform for values strictly inside known bounds;
   - no transform when already well-scaled.
3. Fit a robust empirical quantile transform on observed training values.
4. Clip only the transformed numerical input to a recorded training range; do not silently clip final generated values unless the schema declares a hard bound.
5. Encode the scalar using piecewise-linear embeddings, learned Fourier features, or RBF features before projection to the model width.

The recommended default is a **monotonic empirical-CDF transform plus piecewise-linear numerical embedding**. Store the inverse empirical CDF for decoding.

#### Multimodal continuous distributions

Do not discretize a multimodal continuous column into a categorical column merely to make training easier. Preserve continuity and use a distributional decoder such as:

\[
p(x_j\mid h_j)=\sum_{k=1}^{K}\pi_{jk}(h_j)
\operatorname{Logistic}\left(x_j;\mu_{jk}(h_j),s_{jk}(h_j)\right),
\]

or a mixture of Gaussians in transformed space.

Implementation choices:

- begin with `K=5` mixture components;
- use numerically stable log-sum-exp likelihoods;
- enforce positive scales using `softplus` plus a minimum scale;
- use a zero-inflated or hurdle mixture for genuine point masses such as zero;
- use one-sided or bounded parameterizations when support is known;
- inverse-transform sampled values back to the original scale.

The residual flow models joint and conditional multimodality in latent space; the mixture decoder handles remaining within-column uncertainty and local distribution shape.

### 5.3 Discrete and count variables

Treat bounded low-support integers differently from unbounded counts.

- Small bounded integer support: categorical or ordinal distribution, depending on semantics.
- Ordered rating such as 1–5: ordinal, not nominal categorical.
- Nonnegative event count: Poisson, negative-binomial, or zero-inflated negative-binomial decoder.
- Large integer measurement with nearly continuous behavior: continuous encoding followed by valid rounding and support enforcement.

For a negative-binomial decoder, predict positive mean and dispersion parameters. Sample an integer directly rather than sampling a continuous value and applying arbitrary rounding.

### 5.4 Ordinal variables

Store the declared order explicitly. Never derive order from lexical sorting.

Encoding options:

- learned category embedding plus normalized rank;
- monotonic ordinal embedding;
- cumulative threshold representation.

The recommended decoder is cumulative/ordered logistic:

\[
P(x_j\leq k\mid h_j)=\sigma(b_{jk}-s_j(h_j)),
\]

where thresholds are constrained to be increasing. This retains ordering while allowing nonlinear relationships with other columns.

### 5.5 Categorical variables

#### Low and medium cardinality

For manageable vocabularies:

- fit the vocabulary on training data only;
- reserve distinct `[MISSING]`, `[UNKNOWN]`, and optionally `[RARE]` tokens;
- use learned input embeddings;
- use a categorical softmax decoder;
- never use supervised target encoding in the unsupervised generative pipeline because it introduces target dependence and leakage risk.

Do not merge rare categories solely because they are rare if they are substantively important. Make rare grouping a schema decision and evaluate rare-category coverage separately.

#### High-cardinality categorical variables

First classify the column into one of these cases:

1. **Identifier-like:** values are unique or almost unique and carry no reusable semantics. Exclude from the model and regenerate using a deterministic ID allocator.
2. **Entity key:** values refer to persistent entities and their relationships matter. A single-table row generator is insufficient; defer to an entity or relational extension.
3. **Large semantic vocabulary:** many values repeat and have meaningful conditional structure. Model it explicitly.

For a large semantic vocabulary, implement one or more of:

- adaptive or hierarchical softmax;
- frequency-based vocabulary tiers;
- shared subword/text-derived embeddings when category names contain useful semantics;
- approximate nearest-neighbor retrieval over category embeddings followed by exact reranking;
- sampled softmax during training with exact or restricted-support evaluation;
- schema-defined candidate masking when context rules eliminate most categories.

Avoid feature hashing as the final decoder representation because collisions make exact inverse decoding impossible. Hashing may be used as an auxiliary input feature, but generation still requires a reversible category index.

Recommended first implementation:

- exact softmax for cardinality up to a configurable threshold, initially `20,000`;
- adaptive softmax above the threshold;
- exclude columns whose uniqueness ratio exceeds a configurable identifier threshold, initially `0.98`, unless explicitly overridden;
- frequency-balanced masked sampling so rare categories contribute useful JEPA and decoder gradients;
- report top-k probability calibration and rare-category recall in addition to overall likelihood.

### 5.6 Boolean variables

Use a categorical embedding or Bernoulli value encoder and a Bernoulli decoder. Preserve missing as a third state when nullable; do not coerce missing to `false`.

### 5.7 Datetime variables

When included, decompose datetimes into semantically relevant components:

- linear or relative timestamp;
- hour/day/week/month cyclic features;
- weekend or holiday indicators when supplied by the domain;
- timezone-normalized values.

Generation should reconstruct a valid timestamp and then validate component consistency. Avoid independently generating year, month, and day without a calendar-valid decoder or constraint.

### 5.8 Missing-value representation

Maintain separate masks for:

\[
m_j^{\text{natural}},\quad
m_j^{\text{artificial}},\quad
m_j^{\text{unknown}},\quad
m_j^{\text{not-applicable}}.
\]

Required behavior:

- naturally missing values receive a learned missing-state embedding;
- artificially masked observed values receive a different mask-state embedding;
- unknown categories at inference receive `[UNKNOWN]`, not `[MISSING]`;
- structural `not applicable` values receive a separate state when the distinction is meaningful;
- the context encoder never sees a neutral-filled value as if it were observed;
- neutral fill values exist only to satisfy tensor storage and are always accompanied by state masks.

For synthesis, model natural missingness explicitly:

\[
p(x_j,m_j\mid h_j)
=p(m_j\mid h_j)\,p(x_j\mid m_j,h_j).
\]

Generation order for a nullable feature is:

1. sample its missingness state;
2. if observed, sample its value from the appropriate decoder;
3. if missing or not applicable, emit the declared missing representation.

If missingness is constrained by another feature—for example, `spouse_income` is not applicable when `marital_status = single`—the constraint engine must mask invalid missingness/value states.

### 5.9 Preprocessing round-trip requirements

Every supported column type must implement:

```text
fit(training_column, feature_spec)
transform(column) -> encoded values + state masks
inverse_transform(encoded_or_sampled_values, state masks) -> domain values
validate(domain_values) -> violations
```

Unit tests must cover exact categorical and ordinal round trips, tolerated numerical round trips, missing-state preservation, unseen categories, bounds, tail values, and serialization consistency.

---

## 6. Column relationships

Tabular dependencies do not follow a spatial neighborhood. Model relationships through both unconstrained attention and optional schema/learned graph signals.

### 6.1 Relationship graph

Represent column relationships using adjacency or edge features \(A_{ij}\). Sources may include:

- schema-declared domain relationships;
- shared semantic groups;
- continuous–continuous dependence;
- categorical–categorical association;
- mixed-type dependence;
- relationships implied by logical constraints.

Learned relationship statistics must be calculated on training data only. Possible initial estimators include:

- absolute Spearman correlation for monotonic continuous relationships;
- normalized mutual information for categorical pairs;
- correlation ratio or mutual-information estimators for mixed pairs;
- optional conditional mutual information in later versions.

Convert scores to a sparse graph using top-k neighbors per column plus all schema-declared edges. Do not interpret statistical edges as causal relationships.

### 6.2 Using relationships in the model

Use the graph in three places:

1. **Attention bias**

   \[
   \operatorname{Attention}(Q,K,V)
   =\operatorname{softmax}\left(
   \frac{QK^\top}{\sqrt d}+B(A)
   \right)V.
   \]

2. **Mask construction:** mask related blocks together so the model learns difficult cross-group completion rather than only trivial local prediction.
3. **Target flow:** retain self-attention among all target tokens and optionally emphasize graph-connected targets.

The unconstrained attention path must remain available so an inaccurate relationship graph cannot permanently block discovery of new dependencies.

### 6.3 Relationship-aware masking

Use a mixture of:

- independent random masks;
- whole semantic-group masks;
- graph-neighborhood masks;
- complements of graph neighborhoods;
- single-column targets;
- all-column targets.

This trains the model to handle both easy and difficult conditional distributions.

---

## 7. Logical constraints

Constraints are classified by their scope and enforcement mechanism.

### 7.1 Constraint classes

1. **Column-domain constraints**
   - nonnegative income;
   - bounded percentage;
   - valid category membership;
   - integer-valued counts.
2. **Row-level algebraic constraints**
   - `total = subtotal + tax`;
   - `start_date <= end_date`;
   - component sums equal a declared total.
3. **Conditional logical constraints**
   - if `employment_status = unemployed`, then `employer` is not applicable;
   - if `age < 16`, then `driver_license = false`;
   - a category restricts the valid support of another column.
4. **Uniqueness and cross-row constraints**
   - primary key uniqueness;
   - maximum counts by group;
   - aggregate totals.
5. **Relational constraints**
   - foreign keys and parent-child cardinalities. These are out of scope for the first single-table model.

### 7.2 Constraint representation

Implement a small typed constraint API or declarative DSL. Each constraint should provide:

```text
columns_involved
validate(row_or_batch)
differentiable_penalty(model_outputs)     # when possible
restrict_support(partial_row, target)     # when possible
repair(row)                               # optional and explicit
severity: hard | soft
```

### 7.3 Enforcement hierarchy

Apply constraints in this order:

1. **Architectural parameterization** for support constraints:
   - `softplus` for positive parameters;
   - sigmoid plus affine transform for bounded values;
   - categorical masks for valid categories;
   - ordered thresholds for ordinal outputs.
2. **Conditional support masking** before sampling:
   - set invalid categorical logits to negative infinity;
   - disallow invalid missingness states;
   - restrict decoder components based on observed conditions.
3. **Training penalties** for differentiable cross-column rules.
4. **Constraint-aware sampling guidance** for difficult soft constraints.
5. **Post-generation validation** for every row.
6. **Rejection or explicit repair** for any remaining hard violations.

A generic penalty is:

\[
\mathcal L_{\text{constraint}}
=\sum_{c\in\mathcal C_{\text{soft}}}
w_c\,\mathbb E[\rho_c(\tilde x)],
\]

where \(\rho_c=0\) when the constraint is satisfied. For an inequality \(a(x)\leq b(x)\):

\[
\rho_c(x)=\operatorname{ReLU}(a(x)-b(x))^2.
\]

Penalty-only enforcement is never considered sufficient for a hard business rule.

### 7.4 Derived columns

If a column is deterministically derived from others, prefer one of:

- exclude it from the generative targets and recompute it after generation;
- generate base columns first and calculate the derived column;
- retain it only as an auxiliary consistency objective.

Generating deterministic columns independently wastes model capacity and creates avoidable violations.

---

## 8. Training objectives

The total loss is:

\[
\mathcal L =
\lambda_J\mathcal L_{\text{JEPA}}
+\lambda_F\mathcal L_{\text{flow}}
+\lambda_D\mathcal L_{\text{decode}}
+\lambda_M\mathcal L_{\text{missing}}
+\lambda_C\mathcal L_{\text{constraint}}
+\lambda_R\mathcal L_{\text{representation}}.
\]

Where:

- \(\mathcal L_{\text{decode}}\) is the sum of type-appropriate negative log-likelihoods, normalized so high-cardinality or high-dimensional columns do not dominate automatically;
- \(\mathcal L_{\text{missing}}\) is missing-state cross-entropy or Bernoulli loss;
- \(\mathcal L_{\text{constraint}}\) contains differentiable soft-constraint penalties;
- \(\mathcal L_{\text{representation}}\) optionally contains variance/covariance regularization if EMA targets alone do not prevent collapse.

Initial weights:

```yaml
lambda_jepa: 1.0
lambda_flow: 1.0
lambda_decode: 1.0
lambda_missing: 0.5
lambda_constraint: 0.1
lambda_representation: 0.01
```

These are starting values, not fixed recommendations. Monitor per-objective gradient norms and decoded validation metrics.

---

## 9. Masking and corruption policy

For each row, sample a masking mode:

| Mode | Initial probability | Purpose |
|---|---:|---|
| Random subset, mask rate sampled broadly | 45% | General arbitrary conditioning |
| Single target column | 15% | Strong individual conditionals |
| Schema or graph group | 15% | Difficult relationship learning |
| All except a small context | 10% | Sparse-context completion |
| All columns masked | 10% | Unconditional generation |
| Rare-value-focused mask | 5% | Tail and rare-category learning |

For the random-subset mode, draw a mask fraction from a broad beta or uniform distribution rather than using a fixed percentage.

Natural missing cells are not eligible as clean artificial-mask targets unless the target is explicitly their missingness state. Keep natural and artificial masks separate throughout the loss computation.

---

## 10. Training schedule

### Stage A: preprocessing validation

- Fit schema-driven transforms on the training split.
- Run round-trip and support tests.
- Generate a dataset profile containing types, cardinalities, missingness, multimodality diagnostics, and constraint violation rates.
- Freeze and version the fitted preprocessing artifact.

### Stage B: target representation and decoding

Train the tokenizer, encoders, JEPA predictor, missingness heads, and type-specific decoders:

\[
\mathcal L_B=
\mathcal L_{\text{JEPA}}
+\mathcal L_{\text{decode}}
+\mathcal L_{\text{missing}}
+\mathcal L_{\text{representation}}.
\]

Exit criteria:

- stable non-collapsed embedding variance;
- acceptable held-out reconstruction likelihood;
- accurate reconstruction of rare and tail values;
- correct missing-state reconstruction.

### Stage C: residual flow

- Freeze the target encoder and initially freeze or slowly update the context encoder and predictor.
- Train the joint residual flow.
- Include all-masked examples.
- Evaluate unconditional and conditional samples in transformed and original spaces.

### Stage D: low-rate joint fine-tuning

- Jointly update the context encoder, predictor, flow, and decoders.
- Keep the target encoder EMA-only.
- Introduce soft-constraint losses gradually.
- Train decoders on a mixture of clean target embeddings and flow-generated embeddings to reduce exposure mismatch.

### Stage E: calibration

- Calibrate categorical temperatures and mixture scales on validation data.
- Choose constraint sampling thresholds.
- Select flow integration steps based on the quality/speed frontier.

---

## 11. Sampling algorithms

### 11.1 Unconditional synthesis

1. Create `[MASK]` state tokens for every generative column.
2. Obtain empty-context JEPA predictions from schema/query tokens.
3. Sample all target residuals jointly from the flow.
4. Add residuals to JEPA predictions.
5. Sample missingness states and values with type-specific decoders.
6. Apply inverse transforms.
7. Recompute deterministic derived columns.
8. Enforce hard conditional supports.
9. Validate, reject, or explicitly repair remaining violations.
10. Allocate fresh identifiers outside the neural generator.

### 11.2 Conditional synthesis

1. Validate and encode supplied condition values.
2. Treat them as immutable context tokens.
3. Query all unspecified target columns.
4. Mask output supports using constraints implied by the conditions.
5. Sample targets jointly.
6. Never overwrite the conditions during repair.

### 11.3 Imputation

1. Treat observed values as immutable context.
2. Preserve the distinction between cells being imputed and natural missingness states learned by the generator.
3. Sample multiple completions when uncertainty is important.
4. Return uncertainty summaries, not only one point estimate.

### 11.4 Wide-table block generation

For very wide tables:

1. choose anchor groups using the relationship graph;
2. sample anchors jointly;
3. add them to context;
4. sample remaining groups in a randomized or graph-based order;
5. optionally remask low-confidence values and refine.

Train with varied block orders so generation does not depend on one arbitrary column ordering.

---

## 12. Initial model configuration

```yaml
model:
  embedding_dim: 192
  context_layers: 6
  predictor_layers: 3
  flow_layers: 6
  decoder_hidden_dim: 256
  attention_heads: 6
  dropout: 0.10
  use_row_token: true
  use_relationship_bias: true

target_encoder:
  ema_start: 0.996
  ema_end: 0.9999

continuous:
  default_transform: quantile
  value_embedding: piecewise_linear
  bins: 64
  decoder: mixture_logistic
  mixture_components: 5

categorical:
  exact_softmax_max_cardinality: 20000
  high_cardinality_decoder: adaptive_softmax
  identifier_uniqueness_threshold: 0.98
  min_frequency_for_default_vocab: 5

flow:
  method: rectified_flow
  training_time_distribution: uniform
  initial_sampling_steps: 32

optimization:
  optimizer: adamw
  learning_rate: 0.0003
  joint_finetune_learning_rate: 0.00003
  weight_decay: 0.01
  gradient_clip_norm: 1.0
```

Scale down to an embedding width of `128` and four encoder layers for small datasets. Scale up only after demonstrating data-limited versus capacity-limited behavior.

---

## 13. Proposed repository structure

```text
tab-jepa/
├── README.md
├── IMPLEMENTATION_PLAN.md
├── pyproject.toml
├── configs/
│   ├── model/base.yaml
│   ├── data/example.yaml
│   └── experiment/
├── src/tabjepa/
│   ├── schema.py
│   ├── data/
│   │   ├── split.py
│   │   ├── profiling.py
│   │   ├── preprocessing.py
│   │   ├── transforms/
│   │   └── dataset.py
│   ├── models/
│   │   ├── tokenizer.py
│   │   ├── context_encoder.py
│   │   ├── target_encoder.py
│   │   ├── predictor.py
│   │   ├── residual_flow.py
│   │   ├── decoders.py
│   │   └── tabjepa_flow.py
│   ├── masking/
│   │   ├── random.py
│   │   ├── relationship.py
│   │   └── rare_value.py
│   ├── relationships/
│   │   ├── graph.py
│   │   └── estimators.py
│   ├── constraints/
│   │   ├── base.py
│   │   ├── column.py
│   │   ├── row.py
│   │   ├── engine.py
│   │   └── validation.py
│   ├── training/
│   │   ├── stage_b_representation.py
│   │   ├── stage_c_flow.py
│   │   └── stage_d_joint.py
│   ├── sampling.py
│   └── evaluation/
│       ├── fidelity.py
│       ├── utility.py
│       ├── privacy.py
│       └── constraints.py
└── tests/
    ├── test_preprocessing_roundtrip.py
    ├── test_missing_states.py
    ├── test_high_cardinality.py
    ├── test_mask_leakage.py
    ├── test_decoders.py
    ├── test_constraints.py
    └── test_sampling.py
```

---

## 14. Evaluation plan

All reported metrics use unseen real test data and multiple random seeds.

### 14.1 Fidelity

- continuous marginal Wasserstein distance and KS statistic;
- categorical Jensen-Shannon distance and total-variation distance;
- rare-category coverage;
- tail-quantile error;
- pairwise correlation/association error by type pair;
- higher-order classifier two-sample test;
- nearest-neighbor coverage and duplicate rate;
- missingness-rate and conditional-missingness error;
- multimodal peak and component-coverage diagnostics.

### 14.2 Utility

- train on synthetic, test on real using CatBoost/XGBoost and representative neural models;
- regression, classification, or ranking metrics appropriate to the dataset;
- subgroup utility and rare-class utility;
- imputation accuracy and uncertainty calibration when applicable.

### 14.3 Conditional correctness

- exact preservation of supplied conditions;
- conditional marginal and joint distribution error;
- validity under condition-implied support restrictions;
- multiple-sample diversity for the same context.

### 14.4 Constraints

- violation rate per hard and soft constraint;
- rejection and repair rates;
- distribution distortion introduced by enforcement;
- validity before and after the constraint engine.

### 14.5 Privacy diagnostics

- exact training-row matches;
- distance-to-closest-record distributions;
- membership inference;
- attribute inference;
- subgroup privacy diagnostics.

These are empirical diagnostics, not formal privacy guarantees. Formal privacy requires a mechanism such as differentially private training and separate privacy accounting.

---

## 15. Baselines and ablations

### Baselines

- Gaussian copula or another statistical baseline;
- CTGAN and TVAE;
- TabDDPM;
- TabSyn;
- TabDiff;
- latent flow using the same preprocessing and decoder but no JEPA loss.

### Required ablations

| Variant | Question answered |
|---|---|
| Decoder-only autoencoder | Is the latent representation reconstructible? |
| Deterministic JEPA decoder | Does JEPA learn useful conditional structure? |
| Latent flow without JEPA | Does JEPA add value over an ordinary latent generator? |
| JEPA plus direct latent flow | Is residual decomposition necessary? |
| JEPA plus residual flow | Does separating predictable structure from uncertainty help? |
| Independent target flows | Is joint target modeling necessary? |
| Random masks only | Does relationship-aware masking help? |
| No relationship bias | Does the graph help beyond unconstrained attention? |
| MSE continuous decoder | Does mixture likelihood improve multimodal fidelity? |
| Coerced missing values | Does explicit missingness modeling matter? |
| Penalty-only constraints | How much do hard support restrictions add? |

Report parameter counts and sampling time so improvements are not explained only by scale or compute.

---

## 16. Implementation milestones

### Milestone 0: experimental contract

- Select 3–5 benchmark datasets spanning all required feature types.
- Define fixed splits, metrics, baselines, and compute budget.
- Write schemas and constraint examples.

### Milestone 1: reversible data layer

- Implement schema objects and profiling.
- Implement continuous, count, ordinal, low-cardinality categorical, high-cardinality categorical, boolean, and missing-state transforms.
- Implement serialization and round-trip tests.
- Implement identifier detection and exclusion warnings.

**Deliverable:** validated encoded tensors and exact/reasonable inverse transformations.

### Milestone 2: tokenizer, target encoder, and decoders

- Implement column tokens and set transformer.
- Implement all type-specific likelihood heads.
- Train reconstruction-only baseline.
- Validate multimodal, rare-category, and missingness recovery.

**Deliverable:** reconstructible non-generative latent model.

### Milestone 3: JEPA representation learning

- Add context corruption, EMA target encoder, and predictor.
- Add masking curriculum.
- Add collapse and leakage tests.
- Evaluate conditional reconstruction and frozen representations.

**Deliverable:** stable TabJEPA backbone.

### Milestone 4: residual flow generation

- Implement joint conditional rectified flow.
- Train all-masked and partially masked modes.
- Support unconditional, conditional, and imputation sampling.

**Deliverable:** first end-to-end generative model.

### Milestone 5: relationships and constraints

- Implement relationship graph construction and attention bias.
- Implement relationship-aware masking.
- Implement constraint API, support masking, penalties, validation, rejection, and explicit repair.

**Deliverable:** schema-aware constrained generation.

**Current implementation status:** implemented for the first-version constraint
vocabulary (`derived_mapping`, `conditional_missing`, column domains, and categorical
supports). Enforcement includes context-derived support restriction, opt-in
differentiable penalties, immutable-aware validation and repair, after-repair hard
validation, and bounded rejection sampling. Algebraic, uniqueness, cross-row, and
relational constraint types remain later extensions as described in Section 7.1.

### Milestone 6: evaluation and research ablations

- Run baselines and required ablations.
- Measure fidelity, utility, coverage, constraints, speed, and privacy diagnostics.
- Identify which dataset regimes benefit from JEPA.

**Deliverable:** reproducible benchmark report and go/no-go decision for further scaling.

**Current implementation status:** the schema-aware `tabjepa-evaluate` pipeline now
reports numeric and categorical marginal fidelity, missingness, mixed-type pairwise
associations, a cross-validated classifier two-sample test, train-on-candidate/test-on-real
utility, constraint violations, exact matches and duplicates, plus row-aligned imputation
accuracy when the original incomplete data is supplied. Multi-seed benchmark orchestration,
domain-specific utility models, subgroup/rare-category analysis, calibrated nearest-neighbor
privacy tests, membership/attribute inference, and research ablations remain benchmark-layer
extensions.

---

## 17. Acceptance criteria for the first complete version

1. Every supported type round-trips through preprocessing and inverse transformation.
2. Natural missingness is distinguishable from artificial masking and unknown categories.
3. Unconditional generation works with no observed feature values.
4. Conditional generation never changes supplied conditions.
5. Joint target sampling produces multiple valid completions for ambiguous contexts.
6. Generated categorical and ordinal values always belong to their declared support.
7. Hard row-level constraints have zero violations after final validation.
8. Identifier columns are regenerated separately or explicitly approved for modeling.
9. The full evaluation can be reproduced from versioned configuration and preprocessing artifacts.
10. The JEPA-plus-residual-flow model is compared with a capacity-matched flow without JEPA.

---

## 18. Key risks and mitigations

| Risk | Mitigation |
|---|---|
| JEPA representations discard exact value information | Jointly train type-specific reconstruction likelihoods |
| Representation collapse | EMA teacher, normalization, variance monitoring, optional variance/covariance regularization |
| Deterministic averaging of multimodal targets | Joint conditional residual flow and distributional decoders |
| Rare categories disappear | Frequency-aware masking, balanced losses, reversible vocabulary, rare-coverage metrics |
| High-cardinality softmax is too expensive | Adaptive/hierarchical softmax; exclude identifier-like columns |
| Quantile transforms hide point masses | Explicit zero/hurdle states and mixture decoder |
| Missingness is confused with masking | Separate state embeddings and loss masks |
| Learned relationship graph encodes noise | Preserve unrestricted attention and ablate graph bias |
| Constraint penalties still yield invalid samples | Architectural support, conditional masking, validation, rejection/repair |
| Post-hoc repair distorts distributions | Measure pre/post-enforcement fidelity and prefer generative enforcement |
| Model memorizes small training data | Capacity control, early stopping, nearest-neighbor and membership diagnostics; DP training if required |
| JEPA adds complexity without generative benefit | Capacity-matched no-JEPA ablation as an early decision gate |

---

## 19. Recommended first research experiment

Start with one dataset containing:

- several continuous columns, including at least one skewed or multimodal variable;
- a count or discrete variable;
- an ordinal variable;
- low- and high-cardinality categorical variables;
- natural missingness;
- at least two meaningful logical constraints;
- a downstream prediction target used only for evaluation.

Implement the following sequence:

1. reconstruction-only heterogeneous autoencoder;
2. TabJEPA with deterministic decoding;
3. capacity-matched latent rectified flow without JEPA;
4. TabJEPA plus direct latent flow;
5. TabJEPA plus residual flow;
6. relationship-aware masking and attention;
7. constraint-aware decoding and validation.

The primary research result should establish whether residual decomposition improves conditional fidelity, multimodal coverage, sample efficiency, or downstream utility—not merely whether the largest final model wins an aggregate benchmark.

---

## 20. References

- Assran et al., [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243).
- Chen et al., [Denoising with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2410.03755).
- Kotelnikov et al., [TabDDPM: Modelling Tabular Data with Diffusion Models](https://arxiv.org/abs/2209.15421).
- Zhang et al., [Mixed-Type Tabular Data Synthesis with Score-based Diffusion in Latent Space](https://arxiv.org/abs/2310.09656).
- Shi et al., [TabDiff: a Mixed-type Diffusion Model for Tabular Data Generation](https://arxiv.org/abs/2410.20626).
- Du et al., [ReMasker: Imputing Tabular Data with Masked Autoencoding](https://openreview.net/forum?id=KI9NqjLVDT).
