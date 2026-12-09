
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

ROOT = Path(__file__).resolve().parents[1]

# Load all three models
models = {
    "V1.0 Baseline": joblib.load(
        ROOT / "models/v1/financial_intent_model.joblib"
    ),
    "V2.0 Raw SVM": joblib.load(
        ROOT / "models/v2/raw_intent_model.joblib"
    ),
    "V2.0 Calibrated": joblib.load(
        ROOT / "models/v2/financial_intent_model.joblib"
    )
}

# Load the same independent challenge dataset
df = pd.read_csv(
    ROOT / "reports/v2/challenge_test.csv"
)

X = df["text"].astype(str)
y = df["intent"]

results = []

print("=" * 65)
print("FINVOICE AI - MODEL DIAGNOSTIC TEST")
print("=" * 65)

print(f"Challenge samples: {len(df)}")

# Evaluate each model on identical questions
for name, model in models.items():

    predictions = model.predict(X)

    accuracy = accuracy_score(y, predictions)

    precision = precision_score(
        y, predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y, predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y, predictions,
        average="macro",
        zero_division=0
    )

    results.append({
        "model": name,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "macro_f1": f1
    })

    df[name + "_prediction"] = predictions
    df[name + "_correct"] = y == predictions

    print("\n" + "-" * 65)
    print(name)
    print("-" * 65)

    print(f"Accuracy:  {accuracy:.2%}")
    print(f"Precision: {precision:.2%}")
    print(f"Recall:    {recall:.2%}")
    print(f"Macro F1:  {f1:.2%}")

    print("\nLanguage-wise accuracy:")

    for language in sorted(df["language"].unique()):

        mask = df["language"] == language

        lang_accuracy = accuracy_score(
            y[mask],
            predictions[mask.to_numpy()]
        )

        print(f"{language}: {lang_accuracy:.2%}")

    if name == "V2.0 Raw SVM":

        print("\nRAW SVM CLASSIFICATION REPORT")

        print(classification_report(
            y,
            predictions,
            zero_division=0
        ))

        incorrect = df[
            ~df[name + "_correct"]
        ]

        print("\nRAW SVM INCORRECT PREDICTIONS")

        print(incorrect[[
            "text",
            "intent",
            name + "_prediction"
        ]].to_string(index=False))


# Final model comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "macro_f1",
    ascending=False
)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

best = results_df.iloc[0]

print(f"\nBest diagnostic model: {best['model']}")
print(f"Best accuracy: {best['accuracy']:.2%}")
print(f"Best macro F1: {best['macro_f1']:.2%}")

# Save diagnostic results
output_dir = ROOT / "reports/v2"

results_df.to_csv(
    output_dir / "diagnostic_comparison.csv",
    index=False
)

df.to_csv(
    output_dir / "diagnostic_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDIAGNOSTIC TEST COMPLETED")
print(f"Reports saved to: {output_dir}")
