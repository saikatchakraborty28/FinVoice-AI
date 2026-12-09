
import json
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports/v2.2"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 15 intents x 3 languages x 2 questions = 90

CHALLENGE = {
    "greeting": [
        ("en", "Hello am I connected to the help centre"),
        ("en", "A pleasant morning to the person answering"),
        ("hi", "राम राम जी मेरी बात सुन रहे हैं"),
        ("hi", "प्रणाम क्या संपर्क हो गया है"),
        ("bn", "নমস্কার আমি কি ঠিক জায়গায় ফোন করেছি"),
        ("bn", "সুপ্রভাত আমার কথা শোনা যাচ্ছে তো")
    ],

    "goodbye": [
        ("en", "I have to attend a meeting now farewell"),
        ("en", "Let us conclude here and reconnect tomorrow"),
        ("hi", "अब अनुमति दीजिए फिर मिलेंगे"),
        ("hi", "आज की चर्चा यहीं समाप्त करते हैं"),
        ("bn", "এবার আসি আবার দেখা হবে"),
        ("bn", "আজকের আলোচনা এখানেই শেষ করি")
    ],

    "personal_loan": [
        ("en", "My car needs urgent repairs and I need unsecured funds"),
        ("en", "Can I obtain credit to cover relocation costs"),
        ("hi", "गाड़ी ठीक कराने के लिए बिना गिरवी पैसे चाहिए"),
        ("hi", "बच्चे की शादी के खर्च के लिए कर्ज लेना है"),
        ("bn", "গাড়ি সারানোর জন্য বন্ধক ছাড়া টাকা চাই"),
        ("bn", "সন্তানের বিয়ের খরচ মেটাতে ঋণ নিতে চাই")
    ],

    "gold_loan": [
        ("en", "Would my mother's gold anklets serve as security"),
        ("en", "I wish to raise money using my precious metal ornaments"),
        ("hi", "मां के सोने के आभूषणों के बदले रकम मिलेगी"),
        ("hi", "स्वर्ण हार को सुरक्षा में देकर धन चाहिए"),
        ("bn", "মায়ের সোনার অলংকারের বিনিময়ে টাকা পাব কি"),
        ("bn", "স্বর্ণের হার জামানত রেখে অর্থ চাই")
    ],

    "loan_eligibility": [
        ("en", "Would irregular freelance earnings disqualify me"),
        ("en", "Am I eligible if I already have two active loans"),
        ("hi", "अनियमित कमाई वाले व्यक्ति को पात्र माना जाएगा"),
        ("hi", "दो कर्ज पहले से होने पर नया ऋण मिल सकता है"),
        ("bn", "অনিয়মিত উপার্জন থাকলে কি ঋণের যোগ্য হব"),
        ("bn", "আগে থেকে দুটি ঋণ থাকলে নতুন ঋণ পাব কি")
    ],

    "interest_rate": [
        ("en", "What annual percentage would apply to my borrowing"),
        ("en", "Is the lending rate revised when market rates change"),
        ("hi", "मेरे कर्ज पर वार्षिक प्रतिशत कितना लगेगा"),
        ("hi", "बाजार की दर बदलने पर ऋण का ब्याज बदलेगा क्या"),
        ("bn", "আমার ঋণে বার্ষিক কত শতাংশ প্রযোজ্য হবে"),
        ("bn", "বাজারের হার বদলালে ঋণের সুদ পরিবর্তিত হবে কি")
    ],

    "emi_calculation": [
        ("en", "Work out the monthly repayment on ninety thousand for thirty months"),
        ("en", "How much per month for a two lakh borrowing at eleven percent"),
        ("hi", "नब्बे हजार की तीस महीने वाली किस्त निकालें"),
        ("hi", "ग्यारह प्रतिशत पर दो लाख की मासिक अदायगी कितनी बनेगी"),
        ("bn", "নব্বই হাজারের ত্রিশ মাসের কিস্তি বের করুন"),
        ("bn", "এগারো শতাংশে দুই লাখের মাসিক পরিশোধ কত হবে")
    ],

    "emi_status": [
        ("en", "My account was debited this morning has your ledger updated"),
        ("en", "Can you establish whether my last repayment reached you"),
        ("hi", "आज सुबह खाते से पैसे कटे क्या किस्त जमा दिख रही है"),
        ("hi", "पिछली अदायगी आपके पास पहुंची या नहीं जांचें"),
        ("bn", "আজ সকালে টাকা কেটেছে কিস্তি জমা দেখাচ্ছে কি"),
        ("bn", "শেষ পরিশোধ আপনাদের কাছে পৌঁছেছে কি না দেখুন")
    ],

    "payment_due": [
        ("en", "By which day must this month's obligation be settled"),
        ("en", "Am I late with any scheduled monthly repayment"),
        ("hi", "इस महीने की देनदारी किस दिन तक चुकानी है"),
        ("hi", "क्या निर्धारित मासिक किस्त चुकाने में देर हो गई है"),
        ("bn", "এই মাসের দেনা কোন দিনের মধ্যে মেটাতে হবে"),
        ("bn", "নির্ধারিত মাসিক কিস্তি দিতে কি দেরি হয়ে গেছে")
    ],

    "loan_status": [
        ("en", "Has the credit committee reached a decision on my request"),
        ("en", "Is disbursement pending after my approval"),
        ("hi", "ऋण समिति ने मेरे अनुरोध पर फैसला लिया क्या"),
        ("hi", "मंजूरी मिलने के बाद राशि जारी होना बाकी है क्या"),
        ("bn", "ঋণ কমিটি আমার অনুরোধে সিদ্ধান্ত নিয়েছে কি"),
        ("bn", "অনুমোদনের পরে টাকা ছাড়া এখনও বাকি আছে কি")
    ],

    "loan_documents": [
        ("en", "Would a driving licence suffice as proof of identity"),
        ("en", "Must I bring original salary certificates to the office"),
        ("hi", "पहचान प्रमाण के लिए ड्राइविंग लाइसेंस चलेगा"),
        ("hi", "कार्यालय में मूल वेतन प्रमाणपत्र लाना जरूरी है"),
        ("bn", "পরিচয়ের প্রমাণ হিসেবে ড্রাইভিং লাইসেন্স চলবে কি"),
        ("bn", "অফিসে আসল বেতনের শংসাপত্র আনতে হবে কি")
    ],

    "loan_foreclosure": [
        ("en", "I received a bonus and wish to extinguish my debt in full"),
        ("en", "Can the remaining credit contract be settled immediately"),
        ("hi", "बोनस मिला है इसलिए पूरा कर्ज एकमुश्त समाप्त करना है"),
        ("hi", "शेष ऋण अनुबंध का तुरंत निपटारा हो सकता है"),
        ("bn", "বোনাস পেয়েছি তাই পুরো ঋণ এককালীন মেটাতে চাই"),
        ("bn", "অবশিষ্ট ঋণ চুক্তি এখনই নিষ্পত্তি করা যাবে কি")
    ],

    "complaint": [
        ("en", "Your collection officer threatened me over the telephone"),
        ("en", "I was charged for a service I never requested"),
        ("hi", "आपके वसूली अधिकारी ने फोन पर धमकी दी"),
        ("hi", "जिस सेवा की मांग नहीं की उसका शुल्क लगाया गया"),
        ("bn", "আপনাদের আদায় কর্মকর্তা ফোনে হুমকি দিয়েছেন"),
        ("bn", "যে পরিষেবা চাইনি তার জন্য চার্জ নেওয়া হয়েছে")
    ],

    "human_agent": [
        ("en", "May I discuss this with an actual branch employee"),
        ("en", "I would rather have a live support specialist"),
        ("hi", "शाखा के किसी वास्तविक कर्मचारी से चर्चा कराइए"),
        ("hi", "मुझे सीधे सहायता विशेषज्ञ से बात करनी है"),
        ("bn", "শাখার কোনো প্রকৃত কর্মীর সঙ্গে আলোচনা করাতে পারবেন"),
        ("bn", "সরাসরি একজন সহায়তা বিশেষজ্ঞের সঙ্গে কথা বলতে চাই")
    ],

    "out_of_scope": [
        ("en", "Why does the moon appear larger near the horizon"),
        ("en", "How do I prepare chocolate cake without an oven"),
        ("hi", "क्षितिज के पास चांद बड़ा क्यों दिखाई देता है"),
        ("hi", "बिना ओवन के चॉकलेट केक कैसे बनाएं"),
        ("bn", "দিগন্তের কাছে চাঁদ বড় দেখায় কেন"),
        ("bn", "ওভেন ছাড়া চকোলেট কেক কীভাবে বানাব")
    ]
}


def normalize(text):

    return " ".join(
        unicodedata.normalize(
            "NFKC", str(text)
        ).lower().split()
    )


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


rows = []

for intent, examples in CHALLENGE.items():

    for language, text in examples:

        rows.append({
            "text": normalize(text),
            "intent": intent,
            "language": language
        })

df = pd.DataFrame(rows)

assert len(df) == 90
assert not df["text"].duplicated().any()

assert (
    df.groupby(
        ["intent", "language"]
    ).size() == 2
).all()

# Check exact-text overlap against all available
# training datasets and the previous challenge set.

sources = [
    ROOT / "data/financial_intents_v1.csv",
    ROOT / "data/financial_intents_v2.csv",
    ROOT / "data/financial_intents_augmented_v2.csv",
    ROOT / "data/financial_intents_v22.csv",
    ROOT / "reports/v2/challenge_test.csv"
]

challenge_texts = set(df["text"])

for path in sources:

    assert path.exists(), (
        f"Required source missing: {path}"
    )

    source_df = pd.read_csv(path)

    overlap = challenge_texts.intersection(
        set(source_df["text"].map(normalize))
    )

    assert not overlap, (
        f"Overlap in {path.name}: {overlap}"
    )

print("=" * 65)
print("FINVOICE AI - FRESH CHALLENGE V2.2")
print("=" * 65)

print(f"Challenge samples: {len(df)}")
print("[PASS] Exact-text overlap checks")

model_paths = {
    "V1.0": (
        ROOT / "models/v1/financial_intent_model.joblib"
    ),
    "V2.0 Raw": (
        ROOT / "models/v2/raw_intent_model.joblib"
    ),
    "V2.0 Calibrated": (
        ROOT / "models/v2/financial_intent_model.joblib"
    ),
    "V2.1": (
        ROOT / "models/v2.1/financial_intent_model.joblib"
    ),
    "V2.2": (
        ROOT / "models/v2.2/financial_intent_model.joblib"
    )
}

X = df["text"].tolist()
y = df["intent"].to_numpy()

results = []

for name, path in model_paths.items():

    model = joblib.load(path)

    predictions = model.predict(X)

    correct = predictions == y

    metrics = {
        "model": name,
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision_macro": float(
            precision_score(
                y, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y, predictions,
                average="macro",
                zero_division=0
            )
        ),
        "macro_f1": float(
            f1_score(
                y, predictions,
                average="macro",
                zero_division=0
            )
        )
    }

    df[name + "_prediction"] = predictions
    df[name + "_correct"] = correct

    print("\n" + "-" * 65)
    print(name)
    print("-" * 65)

    for key, value in metrics.items():

        if key != "model":
            print(f"{key}: {value:.2%}")

    print("\nLANGUAGE-WISE ACCURACY")

    for language in ["en", "hi", "bn"]:

        mask = (
            df["language"] == language
        ).to_numpy()

        accuracy = float(
            correct[mask].mean()
        )

        metrics[
            f"accuracy_{language}"
        ] = accuracy

        print(f"{language}: {accuracy:.2%}")

    # Evaluate separate confidence architecture

    if name in ["V2.1", "V2.2"]:

        version = (
            "v2.1" if name == "V2.1"
            else "v2.2"
        )

        model_dir = ROOT / "models" / version

        confidence_model = joblib.load(
            model_dir / "confidence_model.joblib"
        )

        config = json.loads(
            (
                model_dir / "model_config.json"
            ).read_text(encoding="utf-8")
        )

        confidence = (
            confidence_model.predict_proba(
                confidence_features(model, X)
            )[:, 1]
        )

        threshold = config[
            "confidence_threshold"
        ]

        accepted = confidence >= threshold

        metrics["coverage"] = float(
            accepted.mean()
        )

        metrics["accepted_accuracy"] = float(
            correct[accepted].mean()
            if accepted.any()
            else 0
        )

        metrics["fallback_count"] = int(
            (~accepted).sum()
        )

        metrics[
            "correct_and_accepted_rate"
        ] = float(
            (correct & accepted).mean()
        )

        # Measure unsafe routing of unrelated requests.
        oos_mask = y == "out_of_scope"

        false_routing = (
            oos_mask
            & accepted
            & (predictions != "out_of_scope")
        )

        metrics[
            "accepted_out_of_scope_misroutes"
        ] = int(false_routing.sum())

        df[name + "_confidence"] = confidence
        df[name + "_accepted"] = accepted

        print("\nCONFIDENCE PERFORMANCE")

        print(
            f"Coverage: "
            f"{metrics['coverage']:.2%}"
        )

        print(
            f"Accepted accuracy: "
            f"{metrics['accepted_accuracy']:.2%}"
        )

        print(
            f"Fallback count: "
            f"{metrics['fallback_count']}"
        )

        print(
            f"Correct and accepted rate: "
            f"{metrics['correct_and_accepted_rate']:.2%}"
        )

        print(
            "Accepted out-of-scope misroutes: "
            f"{metrics['accepted_out_of_scope_misroutes']}"
        )

    if name == "V2.2":

        report = classification_report(
            y,
            predictions,
            zero_division=0,
            output_dict=True
        )

        metrics["out_of_scope_f1"] = float(
            report["out_of_scope"]["f1-score"]
        )

        print("\nV2.2 CLASSIFICATION REPORT")

        print(
            classification_report(
                y,
                predictions,
                zero_division=0
            )
        )

        print("\nV2.2 INCORRECT PREDICTIONS")

        print(
            df.loc[
                ~correct,
                [
                    "text",
                    "intent",
                    "V2.2_prediction",
                    "V2.2_confidence",
                    "V2.2_accepted"
                ]
            ].to_string(index=False)
        )

    results.append(metrics)

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

v22 = next(
    item for item in results
    if item["model"] == "V2.2"
)

criteria = {
    "accuracy": 0.85,
    "precision_macro": 0.85,
    "recall_macro": 0.85,
    "macro_f1": 0.85,
    "accuracy_en": 0.80,
    "accuracy_hi": 0.80,
    "accuracy_bn": 0.80,
    "out_of_scope_f1": 0.80,
    "coverage": 0.70,
    "accepted_accuracy": 0.90
}

print("\nV2.2 ACCEPTANCE CRITERIA")

passed = 0

for metric, target in criteria.items():

    actual = v22[metric]

    status = (
        "PASS" if actual >= target
        else "FAIL"
    )

    passed += int(actual >= target)

    print(
        f"[{status}] {metric}: "
        f"{actual:.2%} / {target:.2%}"
    )

print(
    f"\nCriteria passed: "
    f"{passed}/{len(criteria)}"
)

df.to_csv(
    REPORT_DIR / "fresh_challenge_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

results_df.to_csv(
    REPORT_DIR / "fresh_model_comparison.csv",
    index=False
)

with open(
    REPORT_DIR / "fresh_challenge_metrics.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=4
    )

print("\nFRESH CHALLENGE TEST COMPLETED")
print(f"Reports saved: {REPORT_DIR}")
