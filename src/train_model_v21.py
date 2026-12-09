
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models/v2.1"
REPORT_DIR = ROOT / "reports/v2.1"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

print("=" * 65)
print("FINVOICE AI - ADVANCED MODEL V2.1")
print("=" * 65)

# 1. Load dataset
df = pd.read_csv(
    ROOT / "data/financial_intents_augmented_v2.csv"
)

base = df.loc[~df["is_augmented"]].copy()

base["stratum"] = (
    base["intent"] + "_" + base["language"]
)

# 2. Preserve group-aware split
train_base, test_base = train_test_split(
    base,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=base["stratum"]
)

train_base = train_base.reset_index(drop=True)
test_base = test_base.reset_index(drop=True)

train_groups = set(train_base["group_id"])
test_groups = set(test_base["group_id"])

assert train_groups.isdisjoint(test_groups)

train_df = df[
    df["group_id"].isin(train_groups)
].copy()

assert set(train_df["text"]).isdisjoint(
    set(test_base["text"])
)

print(f"Training groups: {len(train_groups)}")
print(f"Training samples: {len(train_df)}")
print(f"Held-out samples: {len(test_base)}")
print("[PASS] Group and exact-text leakage checks")

# 3. Load best previous architecture
previous_model = joblib.load(
    MODEL_DIR / "raw_baseline.joblib"
)

template = clone(previous_model)

# 4. Extract SVM confidence features
def confidence_features(model, texts):

    scores = model.decision_function(texts)

    sorted_scores = np.sort(scores, axis=1)

    top_score = sorted_scores[:, -1]

    second_score = sorted_scores[:, -2]

    margin = top_score - second_score

    score_std = np.std(scores, axis=1)

    text_length = np.array([
        np.log1p(len(str(text)))
        for text in texts
    ])

    return np.column_stack([
        top_score,
        margin,
        score_std,
        text_length
    ])


# 5. Generate out-of-fold predictions
cv = StratifiedKFold(
    n_splits=3,
    shuffle=True,
    random_state=RANDOM_STATE
)

oof_features = []
oof_correct = []
oof_records = []

print("\nGENERATING OUT-OF-FOLD PREDICTIONS")

for fold, (fit_idx, val_idx) in enumerate(
    cv.split(train_base, train_base["stratum"]),
    start=1
):

    fit_base = train_base.iloc[fit_idx]
    val_base = train_base.iloc[val_idx]

    fit_groups = set(fit_base["group_id"])
    val_groups = set(val_base["group_id"])

    assert fit_groups.isdisjoint(val_groups)

    fit_df = train_df[
        train_df["group_id"].isin(fit_groups)
    ]

    model = clone(template)

    model.fit(
        fit_df["text"],
        fit_df["intent"]
    )

    texts = val_base["text"].tolist()
    labels = val_base["intent"].to_numpy()

    predictions = model.predict(texts)

    features = confidence_features(
        model, texts
    )

    correct = (
        predictions == labels
    ).astype(int)

    oof_features.append(features)
    oof_correct.append(correct)

    records = val_base.copy()
    records["prediction"] = predictions
    records["correct"] = correct
    records["fold"] = fold

    oof_records.append(records)

    print(
        f"Fold {fold}: "
        f"Accuracy = {accuracy_score(labels, predictions):.2%}, "
        f"F1 = {f1_score(labels, predictions, average='macro', zero_division=0):.2%}"
    )

X_oof = np.vstack(oof_features)
y_oof = np.concatenate(oof_correct)

oof_df = pd.concat(
    oof_records,
    ignore_index=True
)

print(f"\nOOF samples: {len(X_oof)}")
print(f"OOF accuracy: {y_oof.mean():.2%}")

# 6. Separate confidence fitting and threshold selection
X_fit, X_threshold, y_fit, y_threshold = (
    train_test_split(
        X_oof,
        y_oof,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y_oof
    )
)

confidence_model = LogisticRegression(
    max_iter=2000,
    random_state=RANDOM_STATE
)

confidence_model.fit(X_fit, y_fit)

threshold_probabilities = (
    confidence_model.predict_proba(X_threshold)[:, 1]
)

# 7. Optimize rejection threshold
threshold_results = []

for threshold in np.arange(0.20, 0.96, 0.05):

    accepted = threshold_probabilities >= threshold

    coverage = accepted.mean()

    accepted_accuracy = (
        y_threshold[accepted].mean()
        if accepted.any()
        else 0.0
    )

    threshold_results.append({
        "threshold": round(float(threshold), 2),
        "coverage": float(coverage),
        "accepted_accuracy": float(accepted_accuracy),
        "accepted_count": int(accepted.sum())
    })

threshold_df = pd.DataFrame(threshold_results)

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

    candidates = threshold_df[
        threshold_df["coverage"] >= 0.50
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
print(f"Selected threshold: {threshold:.2f}")
print(f"Threshold status: {threshold_status}")
print(f"Validation coverage: {selected['coverage']:.2%}")
print(
    f"Validation accepted accuracy: "
    f"{selected['accepted_accuracy']:.2%}"
)

# 8. Fit final classifier using all training groups
final_model = clone(template)

final_model.fit(
    train_df["text"],
    train_df["intent"]
)

# 9. Held-out diagnostic evaluation
X_test = test_base["text"].tolist()
y_test = test_base["intent"].to_numpy()

predictions = final_model.predict(X_test)

test_features = confidence_features(
    final_model, X_test
)

confidence = confidence_model.predict_proba(
    test_features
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
    "coverage": float(accepted.mean()),
    "accepted_accuracy": float(
        correct[accepted].mean()
        if accepted.any() else 0
    ),
    "correct_and_accepted_rate": float(
        (correct & accepted).mean()
    ),
    "fallback_count": int((~accepted).sum())
}

print("\n" + "=" * 65)
print("V2.1 PERFORMANCE REPORT")
print("=" * 65)

for key, value in metrics.items():

    if key == "fallback_count":
        print(f"{key}: {value}")
    else:
        print(f"{key}: {value:.2%}")

# 10. Language-wise evaluation
test_base["prediction"] = predictions
test_base["confidence"] = confidence
test_base["accepted"] = accepted
test_base["correct"] = correct

print("\nLANGUAGE-WISE ACCURACY")

language_metrics = {}

for language, group in test_base.groupby("language"):

    accuracy = float(group["correct"].mean())

    language_metrics[language] = accuracy

    print(f"{language}: {accuracy:.2%}")

metrics["language_accuracy"] = language_metrics

# 11. Save model artifacts
joblib.dump(
    final_model,
    MODEL_DIR / "financial_intent_model.joblib"
)

joblib.dump(
    confidence_model,
    MODEL_DIR / "confidence_model.joblib"
)

config = {
    "version": "2.1",
    "algorithm": "Linear SVM",
    "confidence_method": "OOF correctness estimator",
    "confidence_threshold": threshold,
    "threshold_status": threshold_status,
    "fallback_intent": "clarification_required",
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

test_base.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("V2.1 CONFIDENCE TRAINING COMPLETED")
print("=" * 65)

print(f"Models saved: {MODEL_DIR}")
print(f"Reports saved: {REPORT_DIR}")
