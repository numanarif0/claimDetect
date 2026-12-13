# WARRANTYAI: Automatic Warranty Claim Decisions

A leakage-free and explainable machine learning pipeline that decides warranty claims **at the moment they are registered**. Built during my data science internship at Ford Otosan.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2C8EBB?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat-square&logo=mlflow&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-explainability-555?style=flat-square)

Today the outcome of a warranty claim is known about **16 days** after it is opened. WARRANTYAI produces the decision as soon as the claim is registered and assigns it to one of three classes: **APPROVE** (`ONAY`), **MANUAL_APPROVE** (`MANUEL_ONAY`) or **REJECT** (`RED`).

> All numbers below were measured on **synthetic data**. See [Known limitations](#known-limitations).

---

## Contents

- [Problem](#problem)
- [Results](#results)
- [Core principle](#core-principle)
- [Design decisions](#design-decisions)
- [Installation](#installation)
- [Usage](#usage)
- [Outputs](#outputs)
- [Data schema](#data-schema)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)

---

## Problem

| | |
|---|---|
| Claim volume | ~173 claims per day, all decided by hand |
| Decision time | median **16 days** (`dt_completed_date − dt_registration_date`) |
| Outcome mix | APPROVE 73.2% · MANUAL 12.1% · REJECT 14.8% |

Most claims end up approved anyway, yet every one of them goes through the same manual process. The goal is not to make the decision faster but to **automate** it.

## Results

| Metric | Value |
|---|---|
| ROC-AUC (one-vs-rest, macro) | **0.623** |
| Accuracy | 0.724 |
| Baseline ("always APPROVE") | 0.723 |
| REJECT precision | **72.6%**, about 4.7× the base rate |

Accuracy matching the baseline is expected. The model outputs honest probabilities and APPROVE is a 73% majority, so `argmax` leans toward the majority. That is why the decision is made with a **threshold on the calibrated probability**, not with `argmax` (see [Decision rule](#5-decision-rule-a-threshold-not-argmax)).

## Core principle

> A feature enters the model only if it passes one test: **"Do I have this information at scoring time?"**

When the warranty coverage flags (`ccd_bl_warranty`, `wd_bl_warranty`) were added, the score jumped. But the flag answers "is this job covered by warranty?", which is **the decision itself**. It does not exist yet at scoring time.

Controlled experiment (same model, same split, 9 features):

```
ccd_bl_warranty = 0  (31,652 claims)  ->  REJECT 92.1%
ccd_bl_warranty = 1  (167,206 claims) ->  REJECT  0.1%

HONEST   (9 features)       ROC 0.604
LEAKY    (+3 flags)         ROC 0.828      +0.224
```

The full pipeline showed the same pattern: honest **0.62**, with flags **0.85**. **0.62 was chosen.** Reporting 0.85 would have been misleading.

## Design decisions

### 1. Aggregate to claim level
Raw data is at line level (parts and labour), while the decision is made per claim. 1,000,000 lines become **198,858 unique claims**. This keeps lines of the same claim from ending up in both train and test.

### 2. Point-in-time correctness
Dealer history is a strong signal, but looking at the past is not enough on its own: the information must be **knowable** at scoring time. Two separate time axes are used:

| Feature type | Axis | Reason |
|---|---|---|
| Counts and volume (`dealer_claim_count_30d`) | `reg_date` | how many claims were opened is known at registration |
| Outcome rates (`dealer_prior_red_rate`) | `comp_date` | an outcome is only known on its decision date |

In the naive setup, **58%** of the 30-day window came from the future. The fix cost only 2.3% (denominator 114.5 → 111.9): the set does not shrink, it **shifts**.

> **Rule:** being late is safe, knowing early is leakage.

### 3. Time-based validation
A random split means seeing the future. Train and test are split at the **80th percentile** of `reg_date` (159,086 / 39,772), and cross-validation uses `TimeSeriesSplit`.

### 4. Calibration
`class_weight="balanced"` helps the trees learn the minority classes but distorts the probabilities. `CalibratedClassifierCV(method="sigmoid", cv=5)` maps them back to the real 73/12/15 distribution. Model selection uses `scoring="neg_log_loss"` so that it matches the delivered output.

### 5. Decision rule: a threshold, not argmax
```
risk = 1 − P(APPROVE)

risk <  threshold  ->  auto APPROVE
risk >= threshold  ->  hold for review
```

`1 − P(APPROVE)` pools the MANUAL and REJECT probabilities and catches claims that `P(REJECT)` alone would miss. The threshold is a **business parameter**; changing it does not require retraining:

| Risk appetite | Threshold | Held | Precision | Risk captured |
|---|---|---|---|---|
| Very strict | 0.525 | 398 | 72.6% | 2.6% |
| Strict | 0.501 | 795 | 68.3% | 4.9% |
| Balanced | 0.451 | 1,989 | 63.2% | 11.4% |
| Broad | 0.395 | 3,977 | 56.2% | 20.3% |

### 6. Explainability and traceability
SHAP explains every decision, and MLflow makes every experiment (parameters, metrics, artifacts) reproducible. SHAP also works as a **leakage detector**: if an unexpected column jumps to the top, something is wrong.

## Installation

```bash
pip install pandas numpy scikit-learn lightgbm mlflow matplotlib scipy sentence-transformers
pip install shap          # optional, only for --shap
```

## Usage

```bash
# Default run (embeddings and calibration on)
python modelPipeline.py

# Point to real data
python modelPipeline.py --data /path/to/real_data.csv

# Choose the text feature source
python modelPipeline.py --text-mode tfidf      # tfidf | embedding | both | none

# Smaller search budget for a quick try
python modelPipeline.py --n-iter 8

# SHAP analysis (slow)
python modelPipeline.py --shap

# Turn calibration off (for comparison)
python modelPipeline.py --no-calibration
```

| Argument | Default | Description |
|---|---|---|
| `--data` | `ford_warranty_synthetic_1m_signal.csv` | Training CSV path |
| `--text-mode` | `embedding` | `tfidf` \| `embedding` \| `both` \| `none` |
| `--n-iter` | `30` | Number of `RandomizedSearchCV` trials |
| `--no-calibration` | off | Disables sigmoid calibration |
| `--shap` | off | Produces SHAP attribution plots |

## Outputs

Each run is logged to MLflow under the `Warranty_Ai` experiment.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

**Metrics:** `roc_auc_ovr_macro`, `pr_auc_macro`, `accuracy`, `baseline_acc_all_onay`, `precision_macro`, `recall_macro`, `brier_mean` and per-class `precision_*`, `recall_*`, `f1_*`.

**Artifacts:** `confusion_matrix.png`, `classification_report.txt`, `feature_importance.csv`, `num_features.txt`, `cat_features.txt`, `text_features.txt`. With `--shap` also `shap_summary_bar.png`, `shap_beeswarm_RED.png`, `shap_beeswarm_MANUEL.png`, `shap_importance.csv`.

## Data schema

The pipeline is schema-flexible: it reads the header first, checks `REQUIRED_COLS`, and skips missing **optional** columns with a warning. Required columns:

```
sq_claim_id                    claim id (aggregation key)
cd_claim_status_description    target (ONAY / MANUEL_ONAY / RED)
cd_line_type                   line type (3 = labour, 4 = part)
rf_org_unit_id                 dealer
wo_open_date                   work order open date
dt_registration_date           claim registration date — SCORING TIME
dt_completed_date              decision date — axis for outcome rates
cd_vehicle_group / cd_model / cd_model_year / cd_claim_type
sq_work_order_detail_id        number of detail lines
wo_ch_line_desc                fault description (text)
```

> ⚠️ `cd_line_type` is assumed to be **3 = labour, 4 = part**. If the codes differ in the real schema, about 10 part/labour features silently become zero. Nothing fails, the score just drops. Verify the code list before moving to real data.

## Known limitations

| Finding | Consequence |
|---|---|
| **The data is synthetic** | All metrics come from synthetic data and must not be read as real Ford performance. |
| **MANUAL_APPROVE cannot be learned** | χ²/dof ≈ 1.0 in every slice, a generator artefact. The real trigger is probably an **amount threshold**, and that column is not in the dataset. |
| **21 unique texts** | 1M lines contain only 21 distinct descriptions. Embeddings added only **+0.002 ROC**: the method is right, the data lacks variety. |
| **ROC ceiling ~0.65** | Ceiling measured without the flags. At 0.623 we are close; going further is only possible through leakage. |

> So the investment went into the **architecture**, not the score: leakage defence, point-in-time correctness, schema flexibility and calibration. Anything measured on synthetic data is temporary; the structure is what carries over.

## Roadmap

**Moving to production**
- [ ] Data contract and a pilot on real data
- [ ] Close remaining time leakage with purged / embargoed CV
- [ ] Calibrate the decision threshold with cost data and deploy it
- [ ] Continuous monitoring of model performance (drift)

**Planned capabilities**
- [ ] **Active learning**: feed the real outcomes of decisions back into the model
- [ ] **Free-text enrichment**: mismatch between the complaint and the requested part
- [ ] **Amount-weighted threshold**: decide by expected loss, `P(risky) × claim amount`
- [ ] **Uncertainty quantification**: send uncertain claims to MANUAL_APPROVE with conformal prediction
- [ ] **Network and anomaly detection**: model dealer, vehicle and part relations as a graph
- [ ] **Counterfactual explanations**: "it would have been approved if this condition were different"

---

**Numan Arif Deniz** · Data Science Intern, Ford Otosan Digital Products & Services · [LinkedIn](https://linkedin.com/in/numanarifdeniz)
