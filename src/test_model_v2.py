
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models" / "v2"
REPORT_DIR = ROOT / "reports" / "v2"

model = joblib.load(
    MODEL_DIR / "financial_intent_model.joblib"
)

baseline = joblib.load(
    ROOT / "models" / "v1" /
    "financial_intent_model.joblib"
)

config = json.loads(
    (MODEL_DIR / "model_config.json")
    .read_text(encoding="utf-8")
)

threshold = config["confidence_threshold"]

# Independent challenge queries
# One query per intent per language

TEST_CASES = [

    ("greeting",
     "Hi is anyone available",
     "हाय कोई है",
     "হ্যালো কেউ আছেন"),

    ("goodbye",
     "That is all for today bye",
     "आज के लिए बस इतना ही",
     "আজ আর কিছু জানার নেই বিদায়"),

    ("personal_loan",
     "I need funds for my wedding without collateral",
     "शादी के खर्च के लिए बिना गिरवी पैसे चाहिए",
     "বিয়ের খরচের জন্য জামানত ছাড়া টাকা চাই"),

    ("gold_loan",
     "Can I use my gold bangles to borrow cash",
     "सोने की चूड़ियों पर पैसे मिलेंगे क्या",
     "সোনার চুড়ি রেখে টাকা ধার পাব কি"),

    ("loan_eligibility",
     "Will my low salary affect my chances of qualifying",
     "कम वेतन होने पर ऋण मिल पाएगा क्या",
     "কম বেতন হলে ঋণ পাওয়ার যোগ্য হব কি"),

    ("interest_rate",
     "What annual percentage rate would I pay",
     "मुझे साल में कितने प्रतिशत ब्याज देना होगा",
     "বছরে কত শতাংশ হারে সুদ দিতে হবে"),

    ("emi_calculation",
     "Work out the monthly repayment on 80000 rupees",
     "80000 रुपये की मासिक किस्त का हिसाब लगाएं",
     "80000 টাকার মাসিক কিস্তি হিসাব করে দিন"),

    ("emi_status",
     "Did yesterday's installment reach your account",
     "कल भेजी गई किस्त आपके खाते में पहुंची क्या",
     "গতকালের কিস্তি আপনাদের অ্যাকাউন্টে পৌঁছেছে কি"),

    ("payment_due",
     "How many days are left before my next installment",
     "अगली किस्त देने में कितने दिन बाकी हैं",
     "পরের কিস্তি দেওয়ার আর কত দিন বাকি"),

    ("loan_status",
     "Is my borrowing request awaiting approval",
     "क्या मेरा ऋण अनुरोध मंजूरी का इंतजार कर रहा है",
     "আমার ঋণের অনুরোধ কি অনুমোদনের অপেক্ষায় আছে"),

    ("loan_documents",
     "Should I bring my salary slips and identity card",
     "क्या वेतन पर्ची और पहचान पत्र लेकर आना होगा",
     "বেতনের স্লিপ আর পরিচয়পত্র নিয়ে আসতে হবে কি"),

    ("loan_foreclosure",
     "I want to pay off the entire remaining debt today",
     "आज ही पूरा बचा हुआ कर्ज चुकाना है",
     "আজই সম্পূর্ণ বাকি ঋণ শোধ করতে চাই"),

    ("complaint",
     "Your company deducted more money than agreed",
     "आपकी कंपनी ने तय रकम से ज्यादा पैसे काटे",
     "আপনাদের কোম্পানি নির্ধারিত টাকার চেয়ে বেশি কেটেছে"),

    ("human_agent",
     "Put me through to your branch manager",
     "मुझे शाखा प्रबंधक से बात कराइए",
     "আমাকে শাখা ব্যবস্থাপকের সঙ্গে কথা বলিয়ে দিন"),

    ("out_of_scope",
     "Explain how to cook biryani",
     "बिरयानी बनाने की विधि बताओ",
     "বিরিয়ানি রান্নার পদ্ধতি বলুন")
]

records = []

for intent, en, hi, bn in TEST_CASES:

    for language, text in zip(
        ["en", "hi", "bn"],
        [en, hi, bn]
    ):

        records.append({
            "text": text,
            "language": language,
            "intent": intent
        })

df = pd.DataFrame(records)

training = pd.read_csv(
    ROOT / "data" /
    "financial_intents_augmented_v2.csv"
)

assert not set(
    df["text"].str.lower().str.strip()
).intersection(
    training["text"].str.lower().str.strip()
)

# Evaluate both versions on the same dataset

v1_predictions = baseline.predict(df["text"])

probs = model.predict_proba(df["text"])

v2_predictions = model.classes_[
    probs.argmax(axis=1)
]

confidence = probs.max(axis=1)
accepted = confidence >= threshold

df["v1_prediction"] = v1_predictions
df["v2_prediction"] = v2_predictions
df["confidence"] = confidence

df["final_prediction"] = np.where(
    accepted,
    v2_predictions,
    "clarification_required"
)

df["correct"] = (
    df["intent"] == df["v2_prediction"]
)

v1_accuracy = accuracy_score(
    df["intent"], v1_predictions
)

v2_accuracy = accuracy_score(
    df["intent"], v2_predictions
)

v1_f1 = f1_score(
    df["intent"],
    v1_predictions,
    average="macro",
    zero_division=0
)

v2_f1 = f1_score(
    df["intent"],
    v2_predictions,
    average="macro",
    zero_division=0
)

print("=" * 65)
print("FINVOICE AI - INDEPENDENT CHALLENGE TEST")
print("=" * 65)

print("Challenge samples:", len(df))

print(f"V1 Accuracy: {v1_accuracy * 100:.2f}%")
print(f"V2 Accuracy: {v2_accuracy * 100:.2f}%")

print(f"V1 Macro F1: {v1_f1 * 100:.2f}%")
print(f"V2 Macro F1: {v2_f1 * 100:.2f}%")

print(
    f"Accuracy improvement: "
    f"{(v2_accuracy - v1_accuracy) * 100:+.2f} pp"
)

print(f"Coverage: {accepted.mean() * 100:.2f}%")
print("Fallback count:", int((~accepted).sum()))

if accepted.any():

    selective_accuracy = accuracy_score(
        df.loc[accepted, "intent"],
        v2_predictions[accepted]
    )

    print(
        f"Accepted accuracy: "
        f"{selective_accuracy * 100:.2f}%"
    )

print("\nLANGUAGE-WISE ACCURACY")

print(
    df.groupby("language")["correct"]
    .mean().mul(100)
)

print("\nCLASSIFICATION REPORT")

print(classification_report(
    df["intent"],
    v2_predictions,
    zero_division=0
))

print("\nINCORRECT PREDICTIONS")

print(df.loc[
    ~df["correct"],
    [
        "text",
        "intent",
        "v2_prediction",
        "confidence"
    ]
].to_string(index=False))

df.to_csv(
    REPORT_DIR / "challenge_test.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = {
    "samples": len(df),
    "v1_accuracy": float(v1_accuracy),
    "v2_accuracy": float(v2_accuracy),
    "v1_macro_f1": float(v1_f1),
    "v2_macro_f1": float(v2_f1),
    "accuracy_improvement_pp": float(
        (v2_accuracy - v1_accuracy) * 100
    ),
    "coverage": float(accepted.mean()),
    "fallback_count": int((~accepted).sum())
}

(REPORT_DIR / "challenge_metrics.json").write_text(
    json.dumps(summary, indent=4),
    encoding="utf-8"
)

print("\nCHALLENGE TEST COMPLETED")
