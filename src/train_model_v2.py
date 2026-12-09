
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from sklearn.calibration import CalibratedClassifierCV

from sklearn.naive_bayes import (
    MultinomialNB,
    ComplementNB
)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models" / "v2"
REPORT_DIR = ROOT / "reports" / "v2"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
start = time.perf_counter()

df = pd.read_csv(
    ROOT / "data" /
    "financial_intents_augmented_v2.csv"
)

base = df[
    ~df["is_augmented"]
].copy().reset_index(drop=True)

base["stratum"] = (
    base["intent"] + "_" + base["language"]
)

# ==================================================
# 1. Split base sentences before selecting variants
# ==================================================

train_base, test_base = train_test_split(
    base,
    test_size=0.25,
    random_state=SEED,
    stratify=base["stratum"]
)

train_groups = set(train_base["group_id"])
test_groups = set(test_base["group_id"])

assert not train_groups.intersection(test_groups)

train_df = df[
    df["group_id"].isin(train_groups)
].copy().reset_index(drop=True)

# Only original sentences are used for final testing.
test_df = test_base.copy().reset_index(drop=True)

X_train = train_df["text"]
y_train = train_df["intent"]

X_test = test_df["text"]
y_test = test_df["intent"]

assert not set(X_train).intersection(set(X_test))

print("=" * 65)
print("FINVOICE AI - ADVANCED MODEL V2.0")
print("=" * 65)

print("Total generated samples:", len(df))
print("Training samples:", len(train_df))
print("Training groups:", len(train_groups))
print("Held-out base samples:", len(test_df))
print("Held-out groups:", len(test_groups))
print("[PASS] No group overlap")
print("[PASS] No exact text overlap")

# ==================================================
# 2. Group-aware cross-validation
# ==================================================

train_base = train_base.reset_index(drop=True)

cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=SEED
)

cv_splits = []

for tr, va in cv.split(
    train_base,
    train_base["stratum"]
):

    tr_groups = set(
        train_base.iloc[tr]["group_id"]
    )

    va_groups = set(
        train_base.iloc[va]["group_id"]
    )

    assert not tr_groups.intersection(va_groups)

    tr_idx = np.flatnonzero(
        train_df["group_id"].isin(tr_groups)
    )

    # Validate on original sentences only.
    va_idx = np.flatnonzero(
        train_df["group_id"].isin(va_groups)
        & ~train_df["is_augmented"]
    )

    cv_splits.append((tr_idx, va_idx))

print("[PASS] Group-aware CV configured")

# ==================================================
# 3. Advanced feature extraction
# ==================================================

def features():

    return FeatureUnion([

        ("word", TfidfVectorizer(
            analyzer="word",
            token_pattern=r"(?u)\S+",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1
        )),

        ("char", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            sublinear_tf=True,
            min_df=1
        ))

    ])

common_params = {

    "features__transformer_weights": [
        {"word": 1.0, "char": 1.0},
        {"word": 0.5, "char": 1.5}
    ],

    "features__char__ngram_range": [
        (2, 5),
        (3, 5)
    ]
}

# ==================================================
# 4. Candidate models
# ==================================================

candidates = {

    "Linear SVM": (
        LinearSVC(
            max_iter=5000,
            random_state=SEED
        ),
        {
            "classifier__C": [0.5, 1, 5, 10]
        }
    ),

    "Logistic Regression": (
        LogisticRegression(
            max_iter=2000,
            random_state=SEED
        ),
        {
            "classifier__C": [1, 10, 50]
        }
    ),

    "Multinomial NB": (
        MultinomialNB(),
        {
            "classifier__alpha": [0.01, 0.1, 0.5]
        }
    ),

    "Complement NB": (
        ComplementNB(),
        {
            "classifier__alpha": [0.01, 0.1, 0.5]
        }
    )
}

results = []
models = {}

# ==================================================
# 5. Hyperparameter optimization
# ==================================================

for name, (classifier, params) in candidates.items():

    print("\n" + "-" * 65)
    print("Training:", name)

    model_start = time.perf_counter()

    pipeline = Pipeline([
        ("features", features()),
        ("classifier", classifier)
    ])

    search = GridSearchCV(
        estimator=pipeline,
        param_grid={
            **common_params,
            **params
        },
        cv=cv_splits,
        scoring="f1_macro",
        n_jobs=2,
        refit=True,
        error_score="raise"
    )

    search.fit(X_train, y_train)

    models[name] = search.best_estimator_

    result = {
        "model": name,
        "cv_f1_macro": float(search.best_score_),
        "best_params": search.best_params_,
        "training_seconds": round(
            time.perf_counter() - model_start, 3
        )
    }

    results.append(result)

    print("Best parameters:", search.best_params_)

    print(
        f"Best CV F1: "
        f"{search.best_score_ * 100:.2f}%"
    )

comparison = pd.DataFrame(results).sort_values(
    "cv_f1_macro",
    ascending=False
).reset_index(drop=True)

best_name = comparison.iloc[0]["model"]
best_model = models[best_name]

print("\nMODEL COMPARISON")

print(comparison[
    ["model", "cv_f1_macro", "training_seconds"]
].to_string(index=False))

# ==================================================
# 6. Confidence calibration
# ==================================================

# Separate original groups for calibration
# and threshold selection.

fit_base, reserve_base = train_test_split(
    train_base,
    test_size=1/3,
    stratify=train_base["stratum"],
    random_state=SEED
)

cal_base, threshold_base = train_test_split(
    reserve_base,
    test_size=0.5,
    stratify=reserve_base["stratum"],
    random_state=SEED
)

fit_groups = set(fit_base["group_id"])
cal_groups = set(cal_base["group_id"])
threshold_groups = set(threshold_base["group_id"])

assert not fit_groups.intersection(cal_groups)
assert not fit_groups.intersection(threshold_groups)
assert not cal_groups.intersection(threshold_groups)

fit_df = train_df[
    train_df["group_id"].isin(fit_groups)
]

# Calibration split contains original sentences only.

calibration_df = pd.concat(
    [fit_df, cal_base],
    ignore_index=True
)

fit_idx = np.arange(len(fit_df))

cal_idx = np.arange(
    len(fit_df),
    len(calibration_df)
)

calibrated = CalibratedClassifierCV(
    estimator=clone(best_model),
    method="sigmoid",
    cv=[(fit_idx, cal_idx)],
    ensemble=True
)

calibrated.fit(
    calibration_df["text"],
    calibration_df["intent"]
)

# ==================================================
# 7. Select rejection threshold
# ==================================================

probs = calibrated.predict_proba(
    threshold_base["text"]
)

confidence = probs.max(axis=1)

predicted = calibrated.classes_[
    probs.argmax(axis=1)
]

truth = threshold_base["intent"].to_numpy()

threshold_results = []

for threshold in np.arange(0.15, 0.81, 0.05):

    accepted = confidence >= threshold

    coverage = float(accepted.mean())

    accepted_accuracy = (
        float((predicted[accepted]
               == truth[accepted]).mean())
        if accepted.any() else 0.0
    )

    threshold_results.append({
        "threshold": round(float(threshold), 2),
        "coverage": coverage,
        "accepted_accuracy": accepted_accuracy
    })

threshold_df = pd.DataFrame(threshold_results)

eligible = threshold_df[
    (threshold_df["coverage"] >= 0.50)
    & (threshold_df["accepted_accuracy"] >= 0.85)
]

if not eligible.empty:

    selected = eligible.sort_values(
        ["coverage", "accepted_accuracy"],
        ascending=False
    ).iloc[0]

    threshold_status = "target_met"

else:

    candidates_threshold = threshold_df[
        threshold_df["coverage"] >= 0.50
    ]

    if candidates_threshold.empty:
        selected = threshold_df.iloc[0]
    else:
        selected = candidates_threshold.sort_values(
            ["accepted_accuracy", "coverage"],
            ascending=False
        ).iloc[0]

    threshold_status = "target_not_met"

threshold = float(selected["threshold"])

print("\nCONFIDENCE CONFIGURATION")
print("Selected threshold:", threshold)
print("Threshold status:", threshold_status)

print(
    "Validation coverage:",
    round(float(selected["coverage"]) * 100, 2),
    "%"
)

# ==================================================
# 8. Held-out test evaluation
# ==================================================

# Evaluate both the raw tuned classifier and
# the calibrated deployment classifier.

raw_predictions = best_model.predict(X_test)

test_probs = calibrated.predict_proba(X_test)

predictions = calibrated.classes_[
    test_probs.argmax(axis=1)
]

test_confidence = test_probs.max(axis=1)

accepted = test_confidence >= threshold

final_predictions = np.where(
    accepted,
    predictions,
    "clarification_required"
)

metrics = {
    "accuracy": float(
        accuracy_score(y_test, predictions)
    ),
    "precision_macro": float(
        precision_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        )
    ),
    "recall_macro": float(
        recall_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        )
    ),
    "f1_macro": float(
        f1_score(
            y_test, predictions,
            average="macro",
            zero_division=0
        )
    ),
    "raw_model_accuracy": float(
        accuracy_score(y_test, raw_predictions)
    ),
    "raw_model_f1_macro": float(
        f1_score(
            y_test, raw_predictions,
            average="macro",
            zero_division=0
        )
    ),
    "coverage": float(accepted.mean()),
    "accepted_accuracy": (
        float(
            accuracy_score(
                y_test.to_numpy()[accepted],
                predictions[accepted]
            )
        ) if accepted.any() else None
    ),
    "correct_and_accepted_rate": float(
        (
            (predictions == y_test.to_numpy())
            & accepted
        ).mean()
    ),
    "fallback_count": int((~accepted).sum())
}

print("\n" + "=" * 65)
print("BEST MODEL:", best_name)
print("=" * 65)

for key, value in metrics.items():

    if value is None:
        print(key, ": N/A")

    elif key == "fallback_count":
        print(key, ":", value)

    else:
        print(f"{key}: {value * 100:.2f}%")

# ==================================================
# 9. Classification report
# ==================================================

report = classification_report(
    y_test,
    predictions,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

test_df["predicted_intent"] = predictions
test_df["confidence"] = test_confidence
test_df["final_prediction"] = final_predictions

test_df["correct"] = (
    test_df["intent"]
    == test_df["predicted_intent"]
)

language_accuracy = (
    test_df.groupby("language")["correct"]
    .mean()
    .to_dict()
)

print("\nLANGUAGE-WISE ACCURACY")

for language, score in language_accuracy.items():
    print(f"{language}: {score * 100:.2f}%")

# ==================================================
# 10. Save models and reports
# ==================================================

joblib.dump(
    best_model,
    MODEL_DIR / "raw_intent_model.joblib"
)

joblib.dump(
    calibrated,
    MODEL_DIR / "financial_intent_model.joblib"
)

config = {
    "version": "2.0",
    "best_model": best_name,
    "confidence_threshold": threshold,
    "threshold_status": threshold_status,
    "fallback_intent": "clarification_required"
}

(MODEL_DIR / "model_config.json").write_text(
    json.dumps(config, indent=4),
    encoding="utf-8"
)

comparison.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

threshold_df.to_csv(
    REPORT_DIR / "threshold_analysis.csv",
    index=False
)

test_df.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

(REPORT_DIR / "classification_report.txt").write_text(
    report,
    encoding="utf-8"
)

labels = sorted(df["intent"].unique())

pd.DataFrame(
    confusion_matrix(
        y_test, predictions, labels=labels
    ),
    index=labels,
    columns=labels
).to_csv(
    REPORT_DIR / "confusion_matrix.csv"
)

summary = {
    "version": "2.0",
    "best_model": best_name,
    "total_samples": len(df),
    "base_samples": len(base),
    "training_samples": len(train_df),
    "test_samples": len(test_df),
    "best_cv_f1": float(
        comparison.iloc[0]["cv_f1_macro"]
    ),
    "metrics": metrics,
    "language_accuracy": language_accuracy,
    "confidence_threshold": threshold,
    "threshold_status": threshold_status,
    "execution_seconds": round(
        time.perf_counter() - start, 3
    )
}

(REPORT_DIR / "model_metrics.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("ADVANCED MODEL TRAINING COMPLETED")
print("=" * 65)

print("Model directory:", MODEL_DIR)
print("Reports directory:", REPORT_DIR)
print("Execution time:", summary["execution_seconds"])
