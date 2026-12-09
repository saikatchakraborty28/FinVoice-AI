
import json
import re
import time
import unicodedata
from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)
from sklearn.naive_bayes import MultinomialNB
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

# ==================================================
# 1. Project configuration
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "financial_intents.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

start_time = time.perf_counter()

# ==================================================
# 2. Load dataset
# ==================================================

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["text", "intent", "language"])
df = df.drop_duplicates(subset=["text"])

def clean_text(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text

df["text"] = df["text"].apply(clean_text)

# Preserve intent and language distribution
strata = df["intent"] + "_" + df["language"]

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=strata
)

X_train = train_df["text"]
y_train = train_df["intent"]

X_test = test_df["text"]
y_test = test_df["intent"]

print("=" * 65)
print("FINVOICE AI - INTENT CLASSIFICATION")
print("=" * 65)

print("Total samples:", len(df))
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Intent classes:", df["intent"].nunique())
print("Languages:", df["language"].nunique())

# ==================================================
# 3. Feature extraction
# ==================================================

def create_features():
    return FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                analyzer="word",
                token_pattern=r"(?u)\S+",
                ngram_range=(1, 2),
                min_df=1,
                sublinear_tf=True
            )
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                min_df=1,
                sublinear_tf=True
            )
        )
    ])

# ==================================================
# 4. Candidate models
# ==================================================

candidates = {
    "Multinomial Naive Bayes": {
        "model": MultinomialNB(),
        "params": {
            "classifier__alpha": [0.01, 0.1, 0.5, 1.0]
        }
    },

    "Logistic Regression": {
        "model": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ),
        "params": {
            "classifier__C": [0.1, 1, 10, 50],
            "classifier__class_weight": [None, "balanced"]
        }
    },

    "Linear SVM": {
        "model": LinearSVC(
            max_iter=5000,
            random_state=RANDOM_STATE
        ),
        "params": {
            "classifier__C": [0.1, 0.5, 1, 2, 5, 10],
            "classifier__class_weight": [None, "balanced"]
        }
    }
}

# ==================================================
# 5. Stratified cross-validation
# ==================================================

cv = StratifiedKFold(
    n_splits=4,
    shuffle=True,
    random_state=RANDOM_STATE
)

train_strata = (
    train_df["intent"] + "_" + train_df["language"]
)

cv_splits = list(
    cv.split(X_train, train_strata)
)

results = []
trained_models = {}

# ==================================================
# 6. Model training and hyperparameter tuning
# ==================================================

for name, config in candidates.items():

    print("\n" + "-" * 65)
    print("Training:", name)

    pipeline = Pipeline([
        ("features", create_features()),
        ("classifier", config["model"])
    ])

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=config["params"],
        scoring="f1_macro",
        cv=cv_splits,
        n_jobs=2,
        refit=True,
        error_score="raise"
    )

    model_start = time.perf_counter()

    search.fit(X_train, y_train)

    training_time = time.perf_counter() - model_start

    trained_models[name] = search.best_estimator_

    results.append({
        "model": name,
        "cv_f1_macro": float(search.best_score_),
        "best_params": search.best_params_,
        "training_seconds": round(training_time, 3)
    })

    print("Best parameters:", search.best_params_)
    print(
        f"Best CV F1-score: "
        f"{search.best_score_ * 100:.2f}%"
    )
    print(f"Training time: {training_time:.2f}s")

# ==================================================
# 7. Select best model using CV only
# ==================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "cv_f1_macro",
    ascending=False
).reset_index(drop=True)

best_name = results_df.iloc[0]["model"]
best_model = trained_models[best_name]

print("\n" + "=" * 65)
print("MODEL COMPARISON")
print("=" * 65)

print(
    results_df[
        ["model", "cv_f1_macro", "training_seconds"]
    ].to_string(index=False)
)

# ==================================================
# 8. Held-out test evaluation
# ==================================================

predictions = best_model.predict(X_test)

metrics = {
    "accuracy": float(
        accuracy_score(y_test, predictions)
    ),
    "precision_macro": float(
        precision_score(
            y_test, predictions,
            average="macro", zero_division=0
        )
    ),
    "recall_macro": float(
        recall_score(
            y_test, predictions,
            average="macro", zero_division=0
        )
    ),
    "f1_macro": float(
        f1_score(
            y_test, predictions,
            average="macro", zero_division=0
        )
    )
}

print("\n" + "=" * 65)
print("BEST MODEL:", best_name)
print("=" * 65)

for metric, value in metrics.items():
    print(f"{metric}: {value * 100:.2f}%")

print("\nCLASSIFICATION REPORT")

report = classification_report(
    y_test,
    predictions,
    zero_division=0
)

print(report)

# ==================================================
# 9. Language-wise evaluation
# ==================================================

test_results = test_df.copy()
test_results["predicted_intent"] = predictions

test_results["correct"] = (
    test_results["intent"]
    == test_results["predicted_intent"]
)

language_accuracy = (
    test_results.groupby("language")["correct"]
    .mean()
    .to_dict()
)

print("\nLANGUAGE-WISE ACCURACY")

for language, accuracy in language_accuracy.items():
    print(f"{language}: {accuracy * 100:.2f}%")

# ==================================================
# 10. Save best model
# ==================================================

model_path = MODEL_DIR / "financial_intent_model.joblib"

joblib.dump(best_model, model_path)

# ==================================================
# 11. Save evaluation reports
# ==================================================

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

test_results.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

labels = sorted(df["intent"].unique())

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

pd.DataFrame(
    cm,
    index=labels,
    columns=labels
).to_csv(
    REPORT_DIR / "confusion_matrix.csv"
)

(REPORT_DIR / "classification_report.txt").write_text(
    report,
    encoding="utf-8"
)

summary = {
    "best_model": best_name,
    "total_samples": len(df),
    "training_samples": len(X_train),
    "testing_samples": len(X_test),
    "best_cv_f1": float(
        results_df.iloc[0]["cv_f1_macro"]
    ),
    "test_metrics": metrics,
    "language_accuracy": language_accuracy,
    "best_parameters": results_df.iloc[0]["best_params"],
    "total_training_seconds": round(
        time.perf_counter() - start_time, 3
    )
}

with open(
    REPORT_DIR / "model_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 65)
print("MODEL TRAINING COMPLETED")
print("=" * 65)

print("Saved model:", model_path)
print("Reports directory:", REPORT_DIR)
print(
    "Total execution time:",
    summary["total_training_seconds"],
    "seconds"
)
