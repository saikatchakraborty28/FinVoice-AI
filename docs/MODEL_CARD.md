
# FinVoice AI — Machine Learning Model Card

## 1. Model Information

| Parameter | Value |
|---|---|
| Model name | FinVoice Financial Intent Classifier |
| Model version | V2.2 |
| Developer | Saikat Chakraborty |
| Model type | Multilingual text classification |
| Learning approach | Supervised machine learning |
| Algorithm | Linear Support Vector Machine |
| Feature extraction | TF-IDF |
| Feature types | Word and character n-grams |
| Framework | Scikit-learn |
| Intent classes | 15 |
| Languages | English, Hindi, Bengali |
| Inference environment | Local CPU |
| Confidence threshold | 0.71 |
| Application status | Prototype approved |
| Production status | Not approved |

---

## 2. Model Description

The FinVoice AI intent classifier identifies the
financial intent behind multilingual customer queries.

The model combines sparse TF-IDF representations
with a Linear Support Vector Machine classifier.

Its predictions are supplemented by confidence-aware
acceptance, deterministic safety rules and business
workflow restrictions.

The model is designed for efficient local inference
on consumer-grade computing hardware.

It is not a generative large language model.

---

## 3. Intended Use

The classifier is intended for:

- Multilingual financial query classification.
- Financial information routing.
- Customer-service workflow selection.
- Knowledge-base retrieval.
- Account enquiry identification.
- EMI calculation request identification.
- Complaint recognition and routing.
- Unsupported query handling.
- Educational and portfolio demonstrations.

### Out-of-scope use

The model must not be used independently for:

- Loan approval decisions.
- Credit scoring.
- Customer risk profiling.
- Investment recommendations.
- Real banking transactions.
- Fraud detection decisions.
- Customer authentication.
- Production financial-service authorization.

Intent classification is not financial authorization.

---

## 4. Supported Languages

| Language | Code | V2.2 base samples |
|---|---|---:|
| English | en | 300 |
| Hindi | hi | 300 |
| Bengali | bn | 300 |
| Total | — | 900 |

The dataset also includes financial terminology
such as EMI and loan-related expressions within
multilingual customer queries.

---

## 5. Model Development History

### V1.0 — Baseline

- Dataset size: 225 samples.
- Established the initial classification pipeline.
- Implemented TF-IDF feature extraction.
- Evaluated baseline classification performance.

### V2.0 — Dataset Expansion

- Expanded base dataset: 360 samples.
- Augmented dataset: 2,250 samples.
- Used group-aware data splitting.
- Compared multiple classification algorithms.
- Performed hyperparameter tuning.
- Conducted independent challenge evaluation.

Compared algorithms included:

- Linear SVM.
- Logistic Regression.
- Multinomial Naive Bayes.

The augmented dataset did not automatically produce
better independent generalization.

### V2.1 — Confidence-Aware Classification

- Implemented out-of-fold prediction evaluation.
- Introduced confidence-based prediction acceptance.
- Added clarification and fallback behavior.
- Evaluated the relationship between prediction
  coverage and accepted prediction accuracy.

### V2.2 — Semantic Expansion

- Expanded the final base dataset to 900 samples.
- Added 540 semantic training examples.
- Maintained balanced language and intent distributions.
- Used nested cross-validation.
- Reserved a legacy held-out evaluation split.
- Evaluated an independent synthetic challenge dataset.
- Retained confidence and application-level safety rules.

---

## 6. Model Architecture

```mermaid
flowchart TD
    A[Validated multilingual text] --> B[Text normalization]
    B --> C[Word TF-IDF]
    B --> D[Character TF-IDF]
    C --> E[Combined sparse features]
    D --> E
    E --> F[Linear SVM]
    F --> G[Confidence evaluation]
    G --> H{Prediction acceptance}
    H -->|Accepted| I[Intent routing]
    H -->|Rejected| J[Clarification or fallback]
```

Deterministic safety rules operate alongside the
learned classifier to handle selected sensitive
and unsupported requests.

---

## 7. Dataset Information

| Dataset | Samples | Purpose |
|---|---:|---|
| V1.0 base dataset | 225 | Initial baseline |
| V2.0 base dataset | 360 | Dataset expansion |
| V2.0 augmented dataset | 2,250 | Augmentation experiments |
| V2.2 base dataset | 900 | Final semantic dataset |
| V2.2 development split | 810 | Model development |
| V2.2 legacy held-out split | 90 | Held-out evaluation |
| Independent challenge dataset | 90 | Additional generalization evaluation |

The final model development uses the V2.2
development split.

The 2,250-sample augmented dataset refers to
the earlier V2.0 experiment and should not be
reported as the final V2.2 training dataset.

---

## 8. Feature Engineering

### Word-level TF-IDF

Word-level features represent financial terms and
short expressions that occur within customer queries.

Examples include:

- Personal loan.
- Gold loan.
- Interest rate.
- Payment due.
- Outstanding balance.

### Character-level TF-IDF

Character-level features capture subword patterns
and can help recognize spelling variations and
multilingual word forms.

### Combined feature representation

The model combines word and character features
into a sparse numerical representation.

This allows local classification without requiring
large transformer models or GPU infrastructure.

---

## 9. Training and Validation Methodology

The model development process includes:

1. Dataset preparation and validation.
2. Duplicate and missing-value checks.
3. Development and held-out data separation.
4. Word and character feature extraction.
5. Hyperparameter selection.
6. Nested cross-validation.
7. Final model development.
8. Held-out classification evaluation.
9. Independent challenge evaluation.
10. Confidence-aware inference integration.

The nested validation process is intended to
reduce optimistic evaluation caused by tuning
and assessing a model on the same data split.

---

## 10. Nested Cross-Validation Results

| Outer fold | Accuracy | Macro F1 |
|---|---:|---:|
| Fold 1 | 76.30% | 75.69% |
| Fold 2 | 74.81% | 73.79% |
| Fold 3 | 72.96% | 71.81% |
| Overall out-of-fold accuracy | 74.69% | — |

Fold-to-fold variation indicates that generalization
depends on the training and validation examples.

---

## 11. Legacy Held-Out Evaluation

| Metric | Result |
|---|---:|
| Held-out dataset size | 90 |
| Accuracy | 83.33% |
| Macro F1 score | 83.64% |

The held-out dataset represents the historical
evaluation split.

Its results must be reported separately from
the independent challenge evaluation.

---

## 12. Independent Challenge Evaluation

| Metric | Result |
|---|---:|
| Evaluation samples | 90 |
| Overall classification accuracy | 75.56% |
| Macro F1 score | 72.56% |
| Accepted predictions | 61 |
| Correct accepted predictions | 56 |
| Incorrect accepted predictions | 5 |
| Fallback predictions | 29 |
| Prediction coverage | 67.78% |
| Accepted prediction accuracy | 91.80% |
| Correct and accepted share of all samples | 62.22% |

### Interpretation

The independent challenge evaluation provides
additional evidence of model generalization on
synthetic examples.

The accepted prediction accuracy is calculated
only over the 61 accepted predictions.

It does not represent the classifier's accuracy
across all 90 examples.

The 29 fallback predictions demonstrate the
trade-off between prediction reliability and
automatic classification coverage.

---

## 13. Confidence-Aware Prediction

The deployed inference configuration uses a
confidence acceptance threshold of 0.71.

The inference pipeline can:

- Accept sufficiently confident predictions.
- Request clarification for uncertain predictions.
- Apply supported deterministic financial rules.
- Reject unsupported requests.
- Preserve customer verification requirements.

Rule-based classifications may not have a numeric
ML confidence value.

The confidence value must not be interpreted as
a guaranteed probability that a prediction is
correct for every customer request.

---

## 14. Evaluation Metric Definitions

### Accuracy

Correct predictions divided by the total number
of evaluated examples.

### Macro F1

The arithmetic mean of the class-level F1 scores.

Macro F1 gives equal importance to every intent
class regardless of its sample frequency.

### Coverage

Accepted predictions divided by all evaluated
examples.

### Accepted accuracy

Correct accepted predictions divided by all
accepted predictions.

### Correct-and-accepted share

Correct accepted predictions divided by the
total number of evaluated examples.

These measures must be reported separately.

---

## 15. Known Model Weaknesses

The final classifier has several limitations:

- Restricted synthetic dataset diversity.
- Limited generalization to unseen expressions.
- Potential ambiguity between similar financial
  intent classes.
- Sensitivity to speech-recognition errors.
- Limited code-mixed language evaluation.
- Dependence on supported language scripts.
- Incomplete real-world out-of-scope coverage.

The raw model's independent evaluation also
identified weak performance for some critical
classes, including payment-due and out-of-scope
classification.

Deterministic application rules supplement these
classes but do not remove the underlying model
limitations.

---

## 16. Bias and Fairness Considerations

The final base dataset is balanced by language
and intent class.

However, numerical balance does not establish
demographic or linguistic fairness.

The model has not been comprehensively evaluated
across:

- Regional accents.
- Dialects.
- Age groups.
- Literacy levels.
- Informal conversational styles.
- Real-world customer demographics.
- Extensive multilingual code-switching.

Additional representative evaluation is required
before any production use.

---

## 17. Application Safety

The intent classifier does not directly:

- Authenticate customers.
- Access protected records.
- Modify account balances.
- Execute payments.
- Approve loan applications.
- Register a complaint without the required
  business workflow confirmation.

The business service layer independently applies
verification and confirmation requirements.

---

## 18. Model Artifact Management

The deployed intent model artifacts are stored in:

models/v2.2/

Model development and inference are implemented
through components including:

- src/train_model_v22.py
- src/intent_classifier.py

Serialized model artifacts should be loaded only
from trusted sources.

External or unverified model files must not be
loaded into the application.

---

## 19. Software Regression Evaluation

| Parameter | Result |
|---|---:|
| Final regression suites | 7 |
| Passed test executions | 1,206 |
| Failed tests | 0 |
| Skipped tests | 0 |
| Software regression pass rate | 100% |

The software regression results validate the tested
application behavior and integration scenarios.

They do not establish 100% classifier accuracy
or production readiness.

---

## 20. Future Model Improvements

- Expand multilingual semantic training examples.
- Collect representative real-world customer queries.
- Improve payment-due intent discrimination.
- Improve independent out-of-scope detection.
- Evaluate multilingual transformer classifiers.
- Improve confidence calibration.
- Evaluate code-mixed financial expressions.
- Expand independent challenge datasets.
- Measure per-language and per-intent reliability.
- Evaluate robustness to speech recognition errors.
- Implement model drift monitoring.

---

## 21. Model Approval

| Evaluation category | Status |
|---|---|
| Model development | Completed |
| Nested validation | Completed |
| Held-out evaluation | Completed |
| Independent challenge evaluation | Completed |
| Confidence-aware inference | Implemented |
| Application integration | Passed |
| Prototype use | Approved |
| Production use | Not approved |

The model is suitable for controlled demonstrations
and educational AI/ML engineering applications.

It is not approved for independent production
financial decision-making.

**End of Model Card**
