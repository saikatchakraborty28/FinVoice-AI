
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

START = time.perf_counter()

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models/v2.2"
REPORT_DIR = ROOT / "reports/v2.2"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42


def confidence_features(model, texts):

    texts = list(texts)

    scores = model.decision_function(texts)
    sorted_scores = np.sort(scores, axis=1)

    return np.column_stack([
        sorted_scores[:, -1],
        sorted_scores[:, -1] - sorted_scores[:, -2],
        np.std(scores, axis=1),
        np.log1p([len(text) for text in texts])
    ])


def make_pipeline():

    return Pipeline([
        (
            "features",
            FeatureUnion([
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        token_pattern=r"(?u)\S+",
                        ngram_range=(1, 2),
                        sublinear_tf=True
                    )
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(2, 5),
                        sublinear_tf=True
                    )
                )
            ])
        ),
        (
            "classifier",
            LinearSVC(
                random_state=SEED,
                max_iter=10000
            )
        )
    ])


PARAM_GRID = {
    "classifier__C": [0.5, 1, 2, 5],
    "features__char__ngram_range": [
        (2, 5), (3, 5)
    ],
    "features__transformer_weights": [
        {"word": 1.0, "char": 1.0},
        {"word": 0.5, "char": 1.5}
    ]
}


def make_search(frame):

    strata = (
        frame["intent"] + "_" + frame["language"]
    )

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=SEED
    )

    splits = list(
        cv.split(frame, strata)
    )

    for fit_idx, val_idx in splits:

        fit_groups = set(
            frame.iloc[fit_idx]["group_id"]
        )

        val_groups = set(
            frame.iloc[val_idx]["group_id"]
        )

        assert fit_groups.isdisjoint(val_groups)

    return GridSearchCV(
        estimator=make_pipeline(),
        param_grid=PARAM_GRID,
        scoring="f1_macro",
        cv=splits,
        n_jobs=2,
        refit=True,
        error_score="raise"
    )


print("=" * 65)
print("FINVOICE AI - ADVANCED MODEL V2.2")
print("=" * 65)

# 1. Load semantic dataset

df = pd.read_csv(
    ROOT / "data/financial_intents_v22.csv"
)

assert len(df) == 900
assert df["group_id"].is_unique
assert not df["text"].duplicated().any()

development = df[
    df["split"] == "development"
].reset_index(drop=True)

legacy_test = df[
    df["split"] == "legacy_test"
].reset_index(drop=True)

assert len(development) == 810
assert len(legacy_test) == 90

assert set(
    development["group_id"]
).isdisjoint(
    set(legacy_test["group_id"])
)

assert set(
    development["text"]
).isdisjoint(
    set(legacy_test["text"])
)

print(f"Total base samples: {len(df)}")
print(f"Development samples: {len(development)}")
print(f"Legacy test samples: {len(legacy_test)}")
print("[PASS] Group and exact-text leakage checks")

# 2. Nested out-of-fold evaluation

strata = (
    development["intent"]
    + "_"
    + development["language"]
)

outer_cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=SEED
)

oof_features = []
oof_labels = []
oof_records = []

print("\nNESTED CROSS-VALIDATION")

for fold, (fit_idx, val_idx) in enumerate(
    outer_cv.split(development, strata),
    start=1
):

    fit_df = development.iloc[
        fit_idx
    ].reset_index(drop=True)

    val_df = development.iloc[
        val_idx
    ].reset_index(drop=True)

    assert set(
        fit_df["group_id"]
    ).isdisjoint(
        set(val_df["group_id"])
    )

    search = make_search(fit_df)

    search.fit(
        fit_df["text"],
        fit_df["intent"]
    )

    model = search.best_estimator_

    texts = val_df["text"].tolist()
    labels = val_df["intent"].to_numpy()

    predictions = model.predict(texts)

    correct = (
        predictions == labels
    ).astype(int)

    oof_features.append(
        confidence_features(model, texts)
    )

    oof_labels.append(correct)

    val_df["prediction"] = predictions
    val_df["correct"] = correct
    val_df["fold"] = fold

    oof_records.append(val_df)

    print(f"\nOuter fold: {fold}")

    print(
        f"Accuracy: "
        f"{accuracy_score(labels, predictions):.2%}"
    )

    print(
        f"Macro F1: "
        f"{f1_score(labels, predictions, average='macro', zero_division=0):.2%}"
    )

    print(f"Best parameters: {search.best_params_}")

X_oof = np.vstack(oof_features)
y_oof = np.concatenate(oof_labels)

oof_df = pd.concat(
    oof_records,
    ignore_index=True
)

assert len(oof_df) == len(development)
assert oof_df["group_id"].is_unique

print("\nOOF PERFORMANCE")

print(f"OOF samples: {len(oof_df)}")
print(f"OOF accuracy: {y_oof.mean():.2%}")

print(
    f"OOF macro F1: "
    f"{f1_score(oof_df['intent'], oof_df['prediction'], average='macro', zero_division=0):.2%}"
)

# 3. Train separate confidence estimator

X_fit, X_threshold, y_fit, y_threshold = (
    train_test_split(
        X_oof,
        y_oof,
        test_size=0.30,
        random_state=SEED,
        stratify=y_oof
    )
)

confidence_model = LogisticRegression(
    max_iter=2000,
    random_state=SEED
)

confidence_model.fit(
    X_fit,
    y_fit
)

validation_confidence = (
    confidence_model.predict_proba(
        X_threshold
    )[:, 1]
)

# 4. Optimize confidence threshold

threshold_results = []

for threshold in np.linspace(
    0.10, 0.99, 90
):

    accepted = (
        validation_confidence >= threshold
    )

    coverage = float(accepted.mean())

    accepted_accuracy = float(
        y_threshold[accepted].mean()
        if accepted.any()
        else 0
    )

    threshold_results.append({
        "threshold": float(threshold),
        "coverage": coverage,
        "accepted_accuracy": accepted_accuracy,
        "accepted_count": int(accepted.sum())
    })

threshold_df = pd.DataFrame(
    threshold_results
)

qualified = threshold_df[
    (threshold_df["coverage"] >= 0.70)
    & (threshold_df["accepted_accuracy"] >= 0.90)
]

if not qualified.empty:

    selected = qualified.sort_values(
        ["coverage", "accepted_accuracy"],
        ascending=False
    ).iloc[0]

    threshold_status = "target_met"

else:

    # Prefer reliable accepted predictions.
    # Do not silently claim the coverage target passed.

    reliable = threshold_df[
        (threshold_df["accepted_accuracy"] >= 0.90)
        & (threshold_df["accepted_count"] >= 20)
    ]

    if not reliable.empty:

        selected = reliable.sort_values(
            "coverage",
            ascending=False
        ).iloc[0]

    else:

        candidates = threshold_df[
            threshold_df["accepted_count"] >= 20
        ]

        if candidates.empty:
            candidates = threshold_df

        selected = candidates.sort_values(
            ["accepted_accuracy", "coverage"],
            ascending=False
        ).iloc[0]

    threshold_status = "target_not_met"

threshold = float(selected["threshold"])

print("\nCONFIDENCE CONFIGURATION")
print(f"Threshold: {threshold:.4f}")
print(f"Threshold status: {threshold_status}")

print(
    f"Validation coverage: "
    f"{selected['coverage']:.2%}"
)

print(
    f"Validation accepted accuracy: "
    f"{selected['accepted_accuracy']:.2%}"
)

# 5. Final hyperparameter search

print("\nFINAL CLASSIFIER OPTIMIZATION")

final_search = make_search(development)

final_search.fit(
    development["text"],
    development["intent"]
)

final_model = final_search.best_estimator_

print(
    f"Best parameters: "
    f"{final_search.best_params_}"
)

print(
    f"Best CV macro F1: "
    f"{final_search.best_score_:.2%}"
)

# 6. Historical held-out evaluation

X_test = legacy_test["text"].tolist()
y_test = legacy_test["intent"].to_numpy()

predictions = final_model.predict(X_test)

confidence = confidence_model.predict_proba(
    confidence_features(final_model, X_test)
)[:, 1]

accepted = confidence >= threshold
correct = predictions == y_test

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
    "nested_oof_accuracy": float(
        y_oof.mean()
    ),
    "nested_oof_f1": float(
        f1_score(
            oof_df["intent"],
            oof_df["prediction"],
            average="macro",
            zero_division=0
        )
    ),
    "coverage": float(accepted.mean()),
    "accepted_accuracy": float(
        correct[accepted].mean()
        if accepted.any()
        else 0
    ),
    "correct_and_accepted_rate": float(
        (correct & accepted).mean()
    ),
    "fallback_count": int(
        (~accepted).sum()
    )
}

print("\nLEGACY HELD-OUT PERFORMANCE")

for key, value in metrics.items():

    if key == "fallback_count":
        print(f"{key}: {value}")
    else:
        print(f"{key}: {value:.2%}")

legacy_test["prediction"] = predictions
legacy_test["confidence"] = confidence
legacy_test["accepted"] = accepted
legacy_test["correct"] = correct

print("\nLANGUAGE-WISE ACCURACY")

metrics["language_accuracy"] = {}

for language, group in legacy_test.groupby(
    "language"
):

    accuracy = float(
        group["correct"].mean()
    )

    metrics["language_accuracy"][
        language
    ] = accuracy

    print(f"{language}: {accuracy:.2%}")

report = classification_report(
    y_test,
    predictions,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

# 7. Save versioned model artifacts

joblib.dump(
    final_model,
    MODEL_DIR / "financial_intent_model.joblib"
)

joblib.dump(
    confidence_model,
    MODEL_DIR / "confidence_model.joblib"
)

config = {
    "version": "2.2",
    "algorithm": "Linear SVM",
    "training_samples": len(development),
    "confidence_method": "nested OOF correctness estimator",
    "confidence_threshold": threshold,
    "threshold_status": threshold_status,
    "fallback_intent": "clarification_required",
    "best_parameters": final_search.best_params_,
    "confidence_features": [
        "top_score",
        "decision_margin",
        "score_std",
        "log_text_length"
    ]
}

with open(
    MODEL_DIR / "model_config.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(config, file, indent=4)

with open(
    REPORT_DIR / "model_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(metrics, file, indent=4)

threshold_df.to_csv(
    REPORT_DIR / "threshold_analysis.csv",
    index=False
)

oof_df.to_csv(
    REPORT_DIR / "oof_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

legacy_test.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    final_search.cv_results_
).to_csv(
    REPORT_DIR / "hyperparameter_results.csv",
    index=False
)

labels = sorted(df["intent"].unique())

pd.DataFrame(
    confusion_matrix(
        y_test,
        predictions,
        labels=labels
    ),
    index=labels,
    columns=labels
).to_csv(
    REPORT_DIR / "confusion_matrix.csv"
)

(
    REPORT_DIR / "classification_report.txt"
).write_text(
    report,
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("ADVANCED MODEL V2.2 TRAINING COMPLETED")
print("=" * 65)

print(f"Models saved: {MODEL_DIR}")
print(f"Reports saved: {REPORT_DIR}")

print(
    f"Execution time: "
    f"{time.perf_counter() - START:.3f} seconds"
)
