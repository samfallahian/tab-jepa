# TabJEPA architecture and innovation

TabJEPA builds a row one block at a time. At each step it asks **which training rows lead the model to make a similar prediction for the next field?** It then takes a value and its missingness state from a matched training row, called a donor. The next block can use a different donor.

Consider two records in the Adult dataset. Their observed fields may lead to similar predictions for weekly work hours and quite different predictions for income. How close the records are depends on which field the matcher is filling.

## From raw data to a generated table

```mermaid
flowchart TD
    S[CSV and schema] --> T[Training split]
    S --> V[Validation split]
    S --> H[Test split]
    T --> P[Fit transforms and relationship matrix]
    P --> J[Masked JEPA training]
    V --> B[Select weights on fixed masks]
    J --> B
    B --> C[Frozen online encoder and predictor]
    T --> D[Private training donors]
    C --> K[Predict the same hidden field on both sides]
    D --> K
    Q[Empty or partially observed requests] --> K
    K --> A[Assign eligible donor values]
    A -->|More blocks| K
    A -->|Complete rows| R[Repair, check hard rules and screen copies]
    R -->|Retry pending requests| K
    R --> O[Rows and generation report]
    H --> E[Evaluation]
    O --> E
    T --> E
```

### 1. Learn one predictive representation

[Training](src/tabjepa/train.py) splits before fitting preprocessing, empirical vocabularies and the relationship matrix. The tokenizer combines field identity, value and state. It distinguishes observations, naturally absent values, unknown categories and deliberately hidden cells. Relationships bias attention between fields.

The online Transformer encodes visible context. The predictor issues a vector for each field. During training a second encoder sees the complete row and supplies a detached target vector. Its weights track the online tokenizer and encoder by exponential moving average (EMA). The teacher stays in evaluation mode.

The objective combines masked cosine distance to the teacher, typed numeric and categorical reconstruction losses, a missingness loss and an optional constraint penalty. A clean online reconstruction path encourages the encoder to preserve differences among rows. The likelihood heads and EMA teacher participate in training only.

The default recipes draw a generation prefix on 30% of rows, hiding the next block and all subsequent blocks. Single-field, group, rare-category, all-hidden and random masks teach the same predictor to handle partial records. Fixed validation masks and an all-hidden pass give a repeatable reconstruction-based selection score. Effective rank and within-column variation help diagnose collapse. Selection is a proxy for generation quality. Test rows never choose the checkpoint.

### 2. Compare predictions with identical information

Let `V` be the visible columns and `j` the next hidden field. For a partial row `x`, define its prediction vector as

```text
k(j, V, x) = predictor_j(online_encoder(mask_outside(V, x)))
```

[Matching](src/tabjepa/matching.py) computes this function on the request and every training donor. It hides values **and their missingness states** outside `V`. A donor’s true value for `j` cannot influence its prediction vector through the input. Hard eligibility filters can still inspect the value to establish whether transferring it would be legal.

For a fixed request the same field may be visible much earlier than in a typical generation sequence. Keys therefore depend on both the predicted field and the complete visible mask. The matcher caches arrays in memory within one frozen model and donor set. It never shares them across checkpoints.

### 3. Generate an unconditional batch by permutation

1. Start as many empty requests as there are training donors. With no context every prediction would coincide, so randomly permute the first block.
2. Predict the next field on the partial requests and the corresponding masked donors. Estimate a leading direction of pooled variation by power iteration. Project each group onto that direction and split both at the same rank, preferring a large gap shared by the two projections.
3. Repeat within paired partitions. Randomize ties and assign a random permutation within each terminal group. Every donor supplies the current block exactly once per full proposal batch. This avoids constructing a dense all-pairs distance matrix for unconditional generation.
4. Transfer the block together, including natural absences. Singleton continuous fields receive local rank perturbations within sign, with reflection at the boundaries and zero left in place. Discrete fields, integer counts, dates and deterministic companions retain their donor values during transfer.
5. Make the assigned fields visible and continue. Repeat batches as needed to fill the requested row count after screening.

Each permutation preserves the empirical block frequencies **before** smoothing, repairs, rejection and truncation. The final output can have different frequencies. Rows within a batch are dependent. Matching local prediction vectors cannot guarantee a correct joint distribution.

Unconditional generation defaults to [logistic target matching](EVALUATION.md#compare-final-target-matching) when the schema has one discrete target, its training labels are fully observed with exactly two classes, and it occupies a separate final block after the predictors. This changes only the final pairing space. A balanced logistic regression learns a direction in the frozen prediction vectors using the training donors' labels. The matcher projects both requests and donors onto that direction before partitioning. The projection is fitted once per generation call, without test rows. Donors receive in-sample scores, so check overfitting and rare-class support. No generated label is taken from a classifier threshold. The assigned donor still supplies the label.

### 4. Generate with conditions and impute

[Conditional generation](src/tabjepa/synthesis.py) locks all supplied fields at step one, including explicit nulls and late outcomes. For a request with `education-num=13`, only donors with the matching education level can complete the education block. Matching uses the same fixed education code when predicting every other field.

Requests sharing a visible mask are processed together. Each request draws uniformly with replacement across requests from its nearest eligible donors in squared Euclidean prediction distance. The pool includes ties at the cutoff. This supports a single request or thousands of repetitions of one condition. It gives up the permutation frequency guarantee. An empty eligible pool raises an error. Sparse support can yield concentrated draws. The `eligibility` report gives the minimum eligible pool and the number of requests below the configured neighborhood size per block, including retries.

Imputation uses the same operation with a cell-level target mask. It prefers observed donor values where feasible and can exclude the known source position. Multiple completions repeat the joint draw with a seeded random stream. Natural nulls can remain locked. The [imputation guide](IMPUTATION.md) explains how to measure coverage and categorical probability error on deliberately hidden test values.

### 5. Apply domain knowledge and screen results

Generation plans must partition all modeled columns exactly once. Each companion must be determined by its source on training rows. The plans make different assumptions across datasets.

| Dataset | Design decision |
| --- | --- |
| Adult | Transfer education and its numeric code together. Preserve structural occupation absence. |
| California Housing | Check that bedrooms do not exceed rooms. Generate the house value last. |
| Bank Marketing | Generate previous contacts before campaign history. Align required missing day counts with zero previous contacts. |
| Online Shoppers | Assign counts before durations, with zero counts forcing zero durations. Put PageValues immediately before Revenue. |
| MAGIC Gamma | Check width against length and the brightest-pixel fraction against the two-pixel fraction. |
| Heart Disease | Use smaller groups and neighborhoods for the small training table. |
| Credit Card Fraud | Retain the class as the last block, use a wider conditional neighborhood and evaluate more generated rows for the rare label. |
| Vega Weather | Check that the daily minimum does not exceed the daily maximum. Generate precipitation last. |
| Forest Fires | Retain month and weekday as separate fields. Generate burned area last. |
| Palmer Penguins | Validate the species and island combination against the study's sampling locations. Generate body mass last. |

For upper bounds on years and ages, unconditional assignment attempts feasible swaps that conserve the block’s marginal and missing pattern. Conditional assignment filters feasible donors as rules become decidable. The [constraint engine](src/tabjepa/constraints.py) repairs only mutable cells. After repair the matcher rejects unresolved hard violations and exact training-row copies for synthesis. Imputation retains and counts exact matches to avoid excluding correct completions. A bounded retry loop either returns the requested count or reports failure.

### 6. Preserve provenance and manage cost

A [format-4 checkpoint](src/tabjepa/checkpoint.py) contains the online tokenizer, encoder and predictor weights, fitted preprocessing, schema, relationship matrix, resolved plan, split positions and fingerprints. To sample, the loader verifies the original source and metadata and rebuilds donors from training positions only. It needs no holdout file. The benchmark archives the holdout for [evaluation](EVALUATION.md).

Generation reports count all proposals, including unused rows in the final batch. Per-block assignment counts, distinct donor counts and maximum use describe retained rows. The report includes the CSV and checkpoint digests. These protect against accidentally mixing runs.

With `N` donors and embedding width `d`, one float32 key array occupies `4 × N × d` bytes. At 227,847 donors and width 192 that is about 167 MiB per mask and field. The default 256 MiB cache limits retained arrays. Each unconditional batch still processes all donors, even for a small output. Conditional distance computation is chunked and still scans all donor keys for each query. Many unique masks can be expensive.

## What the design contributes

The contribution is the combination of a **field-specific learned matching space**, **balanced block assignment** for full tables and **constrained local draws** for partial observations. The same predictor handles all three workloads. Its training masks mirror the information available when a block is generated. Its assignment strategy reflects whether the task calls for a whole population or a specific completion.

This design depends on access to sensitive records. It can reproduce rare values, predictor combinations and near copies. Exact-row screening supplies no differential privacy guarantee. Keep donors, prediction vectors, checkpoints, reports and outputs private pending a disclosure review. Assess fidelity, utility, conditional support and imputation uncertainty independently before drawing conclusions about performance.
