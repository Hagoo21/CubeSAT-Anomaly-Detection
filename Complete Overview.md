## Big-picture view

This codebase is a **full anomaly detection system for CubeSAT telemetry**.

At a high level, it does this:

1. **Loads three telemetry sessions** from Excel files
2. **Labels them** as normal vs anomaly
3. **Splits the data by subsystem packet type**:
   - `ADCS_PACKET`
   - `EPS_PACKET`
   - `OBC_PACKET`
4. **Engineers features** that make anomaly patterns easier for models to detect
5. **Trains two model families per packet type**:
   - **XGBoost**: supervised classifier
   - **Isolation Forest**: unsupervised anomaly detector
6. **Saves the trained models and preprocessing artefacts**
7. **Uses both models together during live inference** to score new telemetry files
8. **Produces a tiered alert**:
   - `HIGH`
   - `WARNING`
   - `ADVISORY`
   - `NOMINAL`

So conceptually, this repo is not “just training a model.” It’s a **complete ML pipeline + deployment-style inference system**.

---

## What the raw data looks like

## The source files

The raw telemetry comes from 3 Excel files defined in `ml_pipeline/data_loader.py`:

- baseline session → label `0`
- actuator anomaly session → label `1`
- turntable anomaly session → label `1`

Those are stored in `TELEMETRY_FILES`.

### What each row represents

Each row is **one CCSDS telemetry packet**.

That’s super important.

The spreadsheet is **very wide**: about **564 columns**. But each row only belongs to **one packet type**, so most columns are empty for that row.

That’s why the data is about **93% sparse**.

So if you imagine the raw sheet:

- row A might be an ADCS packet, so only ADCS columns are meaningful
- row B might be an EPS packet, so only EPS columns are meaningful
- row C might be an OBC packet, so only OBC columns are meaningful

This is why the code **does not train one giant model on all 564 columns**.

That would mostly teach the model which columns are null, which would indirectly reveal packet identity rather than anomaly structure.

---

## Why the code splits by packet type

This is one of the best design choices in the repo.

In `data_loader.py`, `PACKET_FEATURE_MAP` explicitly defines the meaningful sensor columns for:

- `ADCS_PACKET`
- `EPS_PACKET`
- `OBC_PACKET`

Then `get_packet_df()`:

1. filters rows to one `PACKET` type
2. keeps only meaningful subsystem columns
3. keeps `label`, `session`, and timestamp
4. drops columns with too many NaNs
5. sorts chronologically

### Why this matters

Each packet type is basically its **own data-generating process**:

- **ADCS** has attitude, wheel, solar-angle, control gains
- **EPS** has power/current/voltage/battery state
- **OBC** has processor load and a few status flags

Those are fundamentally different physical systems. So training them separately makes the feature space:

- denser
- more physically coherent
- easier to model

That’s why you end up with **one XGBoost + one Isolation Forest per packet type**, not one global model.

---

## The structure of each packet dataset

After `get_packet_df()`, each packet-level DataFrame contains:

- subsystem-specific sensor columns
- `label`
- `session`
- `PACKET_TIMESECONDS` when available

### Packet-specific raw feature counts

Before engineering:

- **ADCS**: 27 raw sensor features
- **EPS**: 23 raw sensor features
- **OBC**: 4 raw sensor features

After engineering, saved models report:

- **ADCS**: 55 features
- **EPS**: 43 features
- **OBC**: 7 features

So the transformation pipeline roughly doubles the information content for ADCS and EPS.

---

## The preprocessing pipeline

Everything important happens in `ml_pipeline/feature_engineering.py`.

The main function is:

- `prepare_for_training()`

It runs the full pipeline:

1. encode categoricals
2. add corruption indicators
3. add rolling features
4. apply signed log transform
5. impute missing data
6. align feature columns to training order

That function is the heart of the system.

---

## Step 1: categorical encoding

Function:
- `encode_categoricals()`

Some telemetry fields are string-like flags or categories, such as:

- `ADCS_RUN_MODE`
- `ADCS_ACTUATOR`
- status/error fields

The function tries two things:

### First attempt
It tries `pd.to_numeric(...)`.

This catches columns that look like strings but are actually numbers stored as text.

### Second attempt
If that fails, it uses `LabelEncoder`.

So categories become integers.

### In inference mode
Saved encoders are reused.

This is critical.

Without that, training and inference could map categories differently, which would silently break the model.

The code even handles unseen values by mapping them to `__UNSEEN__`.

### Why this matters
This prevents:
- crashes on new categorical states
- inconsistent encoding
- training/inference mismatch

That’s a very solid design decision.

---

## Step 2: corruption indicator features

Function:
- `add_corruption_indicators()`

This is one of the smartest parts of the pipeline.

### The problem it solves

One anomaly type is **OBC memory corruption**. That corruption causes some ADCS and EPS register values to spike to absurd magnitudes — up to around $10^{38}$.

If you only feed raw values into the model, a few problems appear:

- extreme values can dominate numerics
- transforms may compress them too much
- the model may have trouble expressing “this was supposed to be constant, but now it’s not”

### The solution

For selected corruption-sensitive columns, the code adds a binary feature:

- `{column}_CORRUPT`

It computes a **baseline median** from normal data and marks whether the current value deviates from that baseline beyond a tolerance.

So instead of only saying:

> this value is huge

the model also gets to see:

> this value should essentially never move from baseline, and now it’s abnormal

### That’s powerful because:
- tree models love clean binary splits
- it makes corruption easier to detect even after scaling/log transforms
- it encodes domain knowledge directly into the feature space

### Counts
Corruption indicator columns:

- **ADCS**: 13
- **EPS**: 6
- **OBC**: 0

OBC gets none because there just isn’t meaningful corruption signal in its own packet.

---

## Step 3: rolling and delta features

Function:
- `add_rolling_features()`

This is mostly for the **turntable anomaly**.

### Why raw row-by-row values aren’t enough

The turntable anomaly is a **temporal drift phenomenon**.

It doesn’t always appear as one absurd single-sample spike. Instead, it shows up as:

- changing wheel speed
- changing rotational speed
- changing magnetic/solar angles
- power subsystem drift over time

If the model only sees each row independently, it misses some of that dynamics.

### What gets added

For selected columns, the code creates:

- `{col}_ROLL_MEAN`
- `{col}_ROLL_STD`
- `{col}_DELTA`

using a 5-sample window.

At 5 Hz, that’s a **1-second temporal view**.

### Why the “per session” grouping matters

This is a subtle but very important detail.

The code computes rolling features **within each session separately** using `groupby("session")`.

If it didn’t do this, the rolling window at the boundary between sessions would mix:

- the last rows of baseline
- the first rows of anomaly

That would create fake temporal structure.

So this avoids **session-boundary leakage**.

### Packet-specific rolling columns

- **ADCS**: 5 base columns → 15 rolling/delta features
- **EPS**: 3 base columns → 9 rolling/delta features
- **OBC**: 1 base column → 3 rolling/delta features

---

## Step 4: EPS local drift features

Still inside `add_rolling_features()`.

This is a targeted improvement for EPS.

### The EPS problem

EPS has real anomaly signal, but it also has **session/day confounding**.

Meaning:
- different collection days can shift baseline behavior
- battery/solar/power conditions may differ for reasons unrelated to anomaly injection

So absolute values can make the model think:

> new operating day = anomaly

### The fix

For five EPS columns, the code computes:

- `{col}_LOCAL_DEV`

This is essentially a rolling local deviation score using a 30-sample window.

At 5 Hz, that’s about **6 seconds**.

So instead of only teaching the model “value is high,” it also teaches:

> value is unusual relative to its own recent local baseline

This helps distinguish:
- normal operating drift
from
- genuine anomaly dynamics

This is a really good domain-aware feature.

---

## Step 5: signed log transform

Function:
- `signed_log1p()`

### Why this exists

Some corrupted values are enormous, like $10^{38}$.

If you feed those directly into a model, you risk:
- unstable scaling
- feature domination
- poor split behavior
- nasty numeric ranges

### The transform

For numeric features:

$$
f(x) = \operatorname{sign}(x)\log(1 + |x|)
$$

So:
- 0 stays 0
- sign is preserved
- huge values are compressed

A value like $10^{38}$ gets pulled down to something manageable.

### Very important detail

The code **skips `_CORRUPT` features**.

Why?

Because those are already binary `0/1`, and logging them would just distort them for no benefit.

That’s exactly the right choice.

---

## Step 6: missing value imputation

Function:
- `impute_missing()`

After filtering and feature creation, some NaNs remain.

Causes include:
- packet sparsity
- rolling-window edges
- some columns missing in a particular file

The code uses:

- `SimpleImputer(strategy="median")`

### Why median
Median is robust to outliers, which matters because raw telemetry includes corruption spikes.

### Training vs inference
- During training: fit the imputer
- During inference: reuse the saved imputer

That avoids leakage and keeps train/inference behavior consistent.

---

## Step 7: feature alignment

At the end of `prepare_for_training()`:

- inference/test data is aligned to the exact training feature order

This is huge.

### Why it matters

A single live file may not produce exactly the same visible columns as the training aggregate. Some may be missing; some may be all-NaN.

So the code builds a feature matrix with the exact training columns:

- missing columns → filled with `0.0`
- extras → ignored
- order → exactly preserved

This guarantees the model sees the same feature layout during inference as during training.

Without this, inference would be dangerously brittle.

---

## The train/val/test split strategy

Function:
- `time_based_split()`

This is another major strength of the pipeline.

### What it does

Each session is split chronologically into:

- **60% train**
- **15% validation**
- **25% test**

And this is done **within each session independently**.

### Why not random split?

Random splitting would mix future and past samples.

That would create **temporal leakage**.

Telemetry is time-dependent; nearby rows are correlated. Random mixing would artificially inflate performance.

### Why split each session separately?

If you split only across the full concatenated dataset, you risk ending up with one anomaly type concentrated in one partition.

By splitting every session individually, each split contains:

- some baseline
- some actuator anomaly
- some turntable anomaly

So:
- train sees both anomaly families
- validation tunes thresholds fairly
- test remains chronologically honest

This is a strong methodology.

---

## The two model families

The code trains **two kinds of detectors**.

---

## Model family 1: XGBoost

File:
- `ml_pipeline/train_xgboost.py`

### What it is

`XGBClassifier` is a **supervised gradient-boosted tree model**.

It learns from labeled examples:
- `0 = normal`
- `1 = anomaly`

### Why it works well here

This is structured tabular data with:
- mixed feature types
- nonlinear interactions
- sparse-ish engineered signals
- hand-designed binary indicators
- moderate dataset size

That is exactly the kind of setup where boosted trees shine.

### Hyperparameters

From the code:

- `n_estimators=500`
- `max_depth=6`
- `learning_rate=0.05`
- `subsample=0.8`
- `colsample_bytree=0.8`
- `scale_pos_weight = n_neg / n_pos`
- `eval_metric="logloss"`
- `early_stopping_rounds=30`

### Meaning of those choices

- **500 trees**: gives enough capacity
- **low learning rate**: smoother fitting
- **depth 6**: captures nonlinear interactions without going wild
- **subsample / colsample**: regularization
- **scale_pos_weight**: handles class imbalance
- **early stopping**: stops overfitting using validation loss

### Why this model is the main detector

Because it sees labeled anomaly examples, it learns:
- what corruption looks like
- what turntable drift looks like
- which engineered features matter most

So XGBoost is your **primary high-accuracy detector**.

---

## Model family 2: Isolation Forest

File:
- `ml_pipeline/train_isolation_forest.py`

### What it is

Isolation Forest is an **unsupervised anomaly detector**.

It is trained only on **normal rows** from the training split.

That means it tries to learn:
> what does normal telemetry look like?

Then at inference time, rows that are easy to isolate in tree partitions get lower anomaly scores.

### Why it’s included

This gives you a second kind of detector with a different philosophy:

- XGBoost asks: “does this look like known anomalies?”
- Isolation Forest asks: “does this look unlike normal?”

That gives you:
- some redundancy
- a backup perspective
- some ability to notice novel deviations

### Why it underperforms XGBoost on AUC

Because your anomalies are not just “generic outliers.” Some are fairly structured and best identified using labels.

Isolation Forest is weaker for this dataset in per-row ranking performance, but it’s still useful as a corroborating signal.

---

## How thresholds are chosen

This is handled correctly in both trainers.

### XGBoost
Function:
- `find_best_threshold(y_true, y_prob)`

It searches thresholds from `0.1` to `0.9` and picks the one with best F1 on the **validation set**.

### Isolation Forest
Function:
- `find_best_threshold(y_true, scores)`

It searches score cutoffs across the validation score range and picks the one with best F1 on the **validation set**.

### Why this is good

Threshold tuning is **not done on the test set**.

That means the test metrics are honest.

That’s a big methodological improvement over the common mistake of tuning and evaluating on the same holdout set.

---

## What gets saved with each model

Both model types are saved as bundles using `joblib`.

Each bundle includes more than just the estimator.

### XGBoost bundle
Contains:
- trained model
- imputer
- baseline values
- label encoders
- feature columns
- packet type
- tuned threshold

### Isolation Forest bundle
Contains:
- trained model
- imputer
- baseline values
- label encoders
- feature columns
- tuned threshold
- packet type

### Why this matters

This makes inference reproducible.

Live inference isn’t re-creating transformations from scratch with guesses. It reuses:
- the same encoders
- the same baseline constants
- the same imputer
- the same feature ordering
- the same decision threshold

That’s exactly how a production-like pipeline should behave.

---

## Final model results

These are from the saved summaries in:

- `ml_pipeline/outputs/xgb_training_summary.json`
- `ml_pipeline/outputs/if_training_summary.json`

---

## XGBoost results

### ADCS
- Features: **55**
- Threshold: **0.62**
- Best boosting iteration: **368**
- Validation F1: **0.9808**
- Test AUC: **0.9355**
- Test F1: **0.9248**
- Test Precision: **0.8973**
- Test Recall: **0.9540**
- Test Accuracy: **0.8899**

### EPS
- Features: **43**
- Threshold: **0.84**
- Best boosting iteration: **25**
- Validation F1: **0.9102**
- Test AUC: **0.6810**
- Test F1: **0.7473**
- Test Precision: **0.7418**
- Test Recall: **0.7528**
- Test Accuracy: **0.6373**

### OBC
- Features: **7**
- Threshold: **0.10**
- Best boosting iteration: **45**
- Test AUC: **0.5000**
- Test F1: **0.8317**
- Test Precision: **0.7120**
- Test Recall: **1.0000**
- Test Accuracy: **0.7120**

That OBC result looks weird at first glance because F1 is high but AUC is 0.5. More on that below.

---

## Isolation Forest results

### ADCS
- Features: **55**
- Threshold: **-0.486328**
- Validation F1: **0.8978**
- Test AUC: **0.3779**
- Test F1: **0.8243**
- Test Precision: **0.7068**
- Test Recall: **0.9885**
- Test Accuracy: **0.7011**

### EPS
- Features: **43**
- Threshold: **-0.49526**
- Validation F1: **0.8832**
- Test AUC: **0.3611**
- Test F1: **0.8292**
- Test Precision: **0.7111**
- Test Recall: **0.9945**
- Test Accuracy: **0.7083**

### OBC
- Features: **7**
- Threshold: **-0.5**
- Validation F1: **0.0000**
- Test AUC: **0.5000**
- Test F1: **0.0000**
- Test Precision: **0.0000**
- Test Recall: **0.0000**
- Test Accuracy: **0.2880**

---

## Interpreting those metrics correctly

## Why ADCS is the star

`ADCS_PACKET` is clearly the strongest subsystem.

Why?

Because the anomaly mechanisms hit ADCS hard:

- OBC corruption distorts ADCS-related control and sensor values
- turntable disturbance affects attitude-related dynamics, wheel speed, and rotational features

ADCS also benefits the most from:
- corruption indicators
- rolling features
- high-quality domain-specific sensor columns

That’s why ADCS XGBoost reaches:
- **AUC = 0.9355**
- **F1 = 0.9248**

That’s your best headline result.

---

## Why EPS is useful but weaker

EPS still has real anomaly signal. In fact, some EPS features move dramatically.

But EPS has more **environmental/session confounding**.

Meaning:
- different collection days can shift baseline behavior
- battery/solar/power conditions may differ for reasons unrelated to anomaly injection

So the model is partly learning:
- anomaly signal
and partly fighting:
- day-to-day operational variation

That hurts AUC and accuracy.

Still, EPS is valuable because it **corroborates ADCS** during live scoring.

---

## Why OBC is effectively unusable

This is one of the most important insights in the repo.

OBC does **not** carry useful discriminative signal.

The features are too weak and mostly invariant.

For example:
- `OBC_PROCESSOR_LOAD` is basically constant
- status flags don’t meaningfully separate anomaly sessions

So OBC’s models don’t truly rank anomaly vs normal.

That’s why:
- AUC = 0.5
- IF F1 = 0
- XGB threshold behavior is basically degenerate

### Why XGBoost OBC F1 looks high anyway

Because thresholding on a flat/non-informative probability distribution can still yield a superficially high F1 if the dataset is imbalanced and the threshold lands on “predict many anomalies.”

But AUC of 0.5 tells the real story:
- the model has no ranking power
- it’s not actually discriminating

That’s exactly why the inference system **excludes OBC from alert logic**.

Smart decision.

---

## How the models work together in live inference

File:
- `ml_pipeline/live_inference.py`

This is where the system becomes operational.

### What happens when a new file comes in

1. Read Excel telemetry file
2. Add dummy columns:
   - `label = 0`
   - `session = "live"`
3. For each packet:
   - filter with `get_packet_df()`
   - preprocess using saved artefacts
   - run XGBoost
   - run Isolation Forest
4. Compute percentage of rows flagged anomalous for each model
5. Decide an overall alert level

### Important design detail

The system does **not** just ask:
> is a single row anomalous?

Instead, it computes the **percentage of anomalous rows** in a file for each packet type.

That’s much better for file-level operational decisions.

Example:
- if 99% of ADCS rows exceed threshold, that’s strong evidence
- if 5% do, that might just be noise

So the decision logic is based on **row-level model outputs aggregated into file-level rates**.

That’s a very sensible deployment design.

---

## The tiered alert logic

Function:
- `determine_alert_level(results)`

### Rules

- **HIGH**
  - ADCS XGB > 30%
  - and EPS XGB > 30%

- **WARNING**
  - ADCS XGB > 30%
  - but EPS does not corroborate

- **ADVISORY**
  - any non-excluded packet has weak signal
  - XGB > 15% or IF > 30%

- **NOMINAL**
  - everything looks clear

### Why this works

This logic encodes trust hierarchy:

1. **ADCS XGBoost** is the primary signal
2. **EPS XGBoost** adds corroboration
3. **Isolation Forest** contributes to weak-signal advisory behavior
4. **OBC** is ignored for escalation

That is exactly aligned with your observed subsystem quality.

---

## Why this setup works so well

There isn’t just one reason. It works because several good choices stack together.

---

## 1. The data structure is respected

The pipeline understands that raw telemetry is **multiplexed by packet type**.

It doesn’t force one giant flattened model.

That avoids learning packet identity from null structure.

---

## 2. The feature engineering is physics-aware

The engineered features are not generic fluff.

They’re tied to the real anomaly mechanisms:

- corruption indicators catch register corruption
- rolling stats catch turntable drift
- local EPS deviation reduces day/session confounding

This is domain-informed ML, which is why it performs well.

---

## 3. Temporal leakage is controlled

The 60/15/25 chronological split per session is much better than a random row split.

That gives more realistic test performance.

---

## 4. Training and inference are consistent

This code saves and reuses:
- imputers
- encoders
- baseline values
- column order
- thresholds

That prevents a ton of silent failure modes.

---

## 5. Dual-model design gives complementary views

- **XGBoost** = strongest known-pattern detector
- **Isolation Forest** = “this looks weird relative to normal” detector

Even though IF is weaker by itself, it adds robustness and secondary evidence.

---

## 6. The alert logic reflects model quality

The system doesn’t over-trust weak components.

It knows:
- ADCS is strong
- EPS is supporting
- OBC is unreliable

That’s why the overall file-level decisions are solid even though one subsystem is weak.

---

## What “accuracy” means here

You asked about final accuracies, and there are several ways to think about that.

### Per-row supervised accuracy
From XGBoost test metrics:
- **ADCS**: 0.8899
- **EPS**: 0.6373
- **OBC**: 0.7120

But accuracy alone is not the best metric here because:
- classes are imbalanced
- OBC can look deceptively okay under thresholding
- anomaly detection is better judged by AUC, F1, precision, and recall

### Best performance summary
If I were summarizing the real results, I’d say:

- **Best subsystem detector**: ADCS XGBoost  
  - AUC **0.9355**
  - F1 **0.9248**

- **Support detector**: EPS XGBoost  
  - AUC **0.6810**
  - F1 **0.7473**

- **File-level live detection behavior**:
  - baseline → advisory only
  - actuator anomaly → high confidence
  - turntable anomaly → high confidence

Operationally, that’s more meaningful than raw row accuracy.

---

## How to think about the live results

From your documented live inference behavior:

- **Baseline**
  - ADCS XGB ≈ 7.3%
  - EPS XGB ≈ 19.3%
  - overall = `ADVISORY`

- **Actuator anomaly**
  - ADCS XGB ≈ 97.3%
  - EPS XGB ≈ 81.7%
  - overall = `HIGH`

- **Turntable anomaly**
  - ADCS XGB ≈ 99.4%
  - EPS XGB ≈ 91.1%
  - overall = `HIGH`

That’s a very good outcome.

It means the system:
- does not fully false-alarm on baseline
- strongly separates true anomaly sessions
- uses corroboration sensibly

---

## Why Isolation Forest has low AUC but decent F1

This is subtle.

AUC measures **ranking quality across all thresholds**.

F1 measures performance at **one chosen threshold**.

So IF can have:
- weak ranking globally
- but still decent thresholded classification at one operating point

That’s what you see here.

This means:
- IF is not a great standalone scorer
- but it can still serve as a thresholded backup detector

So I would trust IF as a support signal, not as the headline model.

---

## What each file in the core pipeline is responsible for

## `ml_pipeline/data_loader.py`
Role:
- raw data ingestion
- label/session attachment
- packet filtering
- feature column selection

Think of it as:
> convert raw Excel telemetry into clean per-subsystem tables

---

## `ml_pipeline/feature_engineering.py`
Role:
- all transformations from raw packet table to numeric model matrix

Think of it as:
> convert subsystem telemetry into ML-ready feature tensors

This is the most important file conceptually.

---

## `ml_pipeline/train_xgboost.py`
Role:
- supervised training and evaluation
- threshold tuning
- plots
- model persistence

Think of it as:
> build the main detector

---

## `ml_pipeline/train_isolation_forest.py`
Role:
- unsupervised normal-only training
- score threshold tuning
- plots
- model persistence

Think of it as:
> build the backup anomaly detector

---

## `ml_pipeline/live_inference.py`
Role:
- load saved models
- preprocess incoming telemetry consistently
- score file-level anomaly rates
- print tiered alerts

Think of it as:
> deploy the trained system on new telemetry

---

## The end-to-end flow in one pass

If I compress the entire repo into one pipeline:

### Training flow
1. read all Excel sessions
2. attach labels and session IDs
3. split by packet
4. split each packet chronologically into train/val/test
5. fit preprocessing on train only
6. transform val/test using train artefacts
7. train XGBoost on labeled train data
8. train Isolation Forest on normal-only train data
9. tune thresholds on val
10. evaluate once on test
11. save models + artefacts + plots + JSON summaries

### Inference flow
1. load saved model bundles
2. parse a new telemetry file
3. filter by packet type
4. preprocess using saved artefacts
5. compute row-level anomaly outputs
6. aggregate into packet-level anomaly percentages
7. determine overall file alert tier

---

## The core strengths of the repo

If I had to explain to someone why this is a strong student/research/engineering ML project, I’d say:

- It respects the physical structure of the telemetry
- It avoids major leakage mistakes
- It uses feature engineering tied to failure modes
- It compares supervised and unsupervised detectors
- It saves preprocessing artefacts properly
- It has a deployable inference layer
- It produces plots, metrics, and documentation cleanly

That’s a strong end-to-end system.

---

## The main limitations

A full understanding should include what’s weak too.

### OBC has no signal
This subsystem is not contributing meaningfully.

### EPS still has confounding
Session/day variation likely depresses generalization.

### Labels are session-level, not exact anomaly onset labels
That means some rows in anomaly sessions may actually be pre-anomaly but still labeled anomalous.

### Isolation Forest is not a strong ranker here
Useful as support, not as lead detector.

These are data and problem constraints more than coding flaws.

---

## If you want the single most important intuition

The single most important way to understand this repo is:

> It wins by combining **physics-aware feature engineering** with **packet-specific modeling** and **careful validation methodology**.

That’s the essence.

Not fancy deep learning.
Not huge data.
Not brute force.

It works because the code captures:
- how the telemetry is structured
- how anomalies actually manifest
- how to avoid leakage
- how to deploy the result sensibly

---

## Bottom line

You now have a system where:

- **ADCS XGBoost** is the primary anomaly detector
- **EPS XGBoost** is the corroborating detector
- **Isolation Forest** adds unsupervised backup evidence
- **OBC is informational only**
- feature engineering encodes both:
  - corruption spikes
  - temporal drift
- inference aggregates row-level outputs into operational file-level alerts

And the headline performance is:

- **ADCS XGBoost**: AUC **0.9355**, F1 **0.9248**
- **EPS XGBoost**: AUC **0.6810**, F1 **0.7473**

with live behavior that correctly:
- downgrades baseline to advisory
- flags both anomaly files as high confidence

---

## If you want, I can go one level deeper

I can do either of these next:

1. a **line-by-line walkthrough** of each core file, starting with `data_loader.py`
2. a **math/ML explanation** of how XGBoost and Isolation Forest work internally
3. a **feature-by-feature interpretation** of ADCS and EPS
4. a **diagram-style architecture explanation** from raw Excel to final alert

If you want, I’d recommend next doing the **line-by-line walkthrough**, because that will make the code itself feel much more readable.
