
from pathlib import Path
import random
import unicodedata
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

SEED = 42
rng = random.Random(SEED)

TARGET_PER_INTENT_LANGUAGE = 50

df = pd.read_csv(
    DATA / "financial_intents_v2.csv"
)

def normalize(text):
    return " ".join(
        unicodedata.normalize("NFKC", str(text))
        .lower().split()
    )

df["text"] = df["text"].apply(normalize)

assert not df["text"].duplicated().any()
assert df["group_id"].is_unique
assert df["intent"].nunique() == 15
assert df["language"].nunique() == 3

# Conversational language variations

PREFIXES = {
    "en": [
        "please",
        "excuse me",
        "hello",
        "can you help me",
        "actually",
        "listen",
        "quick question",
        "customer support",
        "one question",
        "could you help"
    ],
    "hi": [
        "कृपया",
        "सुनिए",
        "जी",
        "नमस्ते",
        "एक सवाल है",
        "माफ कीजिए",
        "जरा बताइए",
        "मुझे मदद चाहिए",
        "प्लीज",
        "हेलो"
    ],
    "bn": [
        "দয়া করে",
        "শুনুন",
        "একটু বলুন",
        "নমস্কার",
        "একটা প্রশ্ন আছে",
        "মাফ করবেন",
        "একটু সাহায্য করুন",
        "প্লিজ",
        "হ্যালো",
        "আমাকে বলুন"
    ]
}

SUFFIXES = {
    "en": [
        "please",
        "if possible",
        "right now",
        "kindly",
        "thanks",
        "please help",
        "as soon as possible"
    ],
    "hi": [
        "कृपया",
        "जी",
        "अभी",
        "प्लीज",
        "धन्यवाद",
        "जल्दी बताइए",
        "अगर संभव हो"
    ],
    "bn": [
        "দয়া করে",
        "প্লিজ",
        "এখনই",
        "ধন্যবাদ",
        "একটু বলবেন",
        "যদি সম্ভব হয়",
        "তাড়াতাড়ি বলুন"
    ]
}

# Limited code-mixed vocabulary
# Replacements preserve the original intent.

REPLACEMENTS = {
    "en": {
        "installment": "emi",
        "representative": "agent",
        "jewellery": "jewelry",
        "annual": "yearly",
        "documents": "papers",
        "customer care": "customer support",
        "repayment": "payment"
    },
    "hi": {
        "ऋण": "loan",
        "लोन": "loan",
        "ईएमआई": "EMI",
        "ब्याज": "interest",
        "दस्तावेज": "documents",
        "भुगतान": "payment",
        "आवेदन": "application",
        "स्टेटस": "status"
    },
    "bn": {
        "ঋণ": "loan",
        "লোন": "loan",
        "ইএমআই": "EMI",
        "সুদ": "interest",
        "নথি": "documents",
        "পেমেন্ট": "payment",
        "আবেদন": "application",
        "স্ট্যাটাস": "status"
    }
}

# Avoid adding contradictory conversational cues
# to greeting and goodbye classes.

def make_variants(text, language, intent):

    variants = set()

    if intent in {"greeting", "goodbye"}:

        for suffix in SUFFIXES[language]:
            variants.add(f"{text} {suffix}")

        for mark in ["!", ".", "?"]:
            variants.add(f"{text}{mark}")

        for prefix in PREFIXES[language][:3]:
            variants.add(f"{prefix} {text}")

    else:

        for prefix in PREFIXES[language]:
            variants.add(f"{prefix} {text}")

        for suffix in SUFFIXES[language]:
            variants.add(f"{text} {suffix}")

        for old, new in REPLACEMENTS[language].items():

            if old in text:
                mixed = text.replace(old, new, 1)

                variants.add(mixed)

                variants.add(
                    f"{PREFIXES[language][0]} {mixed}"
                )

        # Common transcription punctuation variation

        variants.add(text.rstrip("?!.,"))
        variants.add(text.rstrip("?!.,") + "?")
        variants.add(text.rstrip("?!.,") + ".")

    variants = {
        normalize(v)
        for v in variants
        if normalize(v) != normalize(text)
    }

    return sorted(variants)


all_records = []
used_texts = set(df["text"])

for (intent, language), group in df.groupby(
    ["intent", "language"]
):

    originals = group.to_dict("records")

    records = []

    for row in originals:

        records.append({
            **row,
            "is_augmented": False
        })

    pools = []

    for row in originals:

        variants = make_variants(
            row["text"],
            language,
            intent
        )

        rng.shuffle(variants)

        pools.append({
            "original": row,
            "variants": variants
        })

    # Round-robin augmentation prevents one base
    # sentence from dominating the dataset.

    while len(records) < TARGET_PER_INTENT_LANGUAGE:

        added = False

        for pool in pools:

            while pool["variants"]:

                text = pool["variants"].pop()

                if text in used_texts:
                    continue

                used_texts.add(text)

                records.append({
                    **pool["original"],
                    "text": text,
                    "is_augmented": True
                })

                added = True
                break

            if len(records) >= TARGET_PER_INTENT_LANGUAGE:
                break

        if not added:
            raise RuntimeError(
                f"Insufficient variants: "
                f"{intent}/{language}"
            )

    all_records.extend(records)

result = pd.DataFrame(all_records)

result = result.sample(
    frac=1,
    random_state=SEED
).reset_index(drop=True)

# Quality checks

assert len(result) == 2250
assert result["text"].duplicated().sum() == 0
assert result.isnull().sum().sum() == 0

assert (
    result.groupby(["intent", "language"])
    .size() == 50
).all()

assert (
    result.groupby("group_id")["intent"]
    .nunique() == 1
).all()

output = DATA / "financial_intents_augmented_v2.csv"

result.to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)

print("=" * 60)
print("FINVOICE AI - ADVANCED DATASET V2.0")
print("=" * 60)

print("Total samples:", len(result))
print("Base samples:", (~result["is_augmented"]).sum())
print("Augmented samples:", result["is_augmented"].sum())
print("Unique groups:", result["group_id"].nunique())
print("Intent classes:", result["intent"].nunique())
print("Languages:", result["language"].nunique())
print("Duplicates:", result["text"].duplicated().sum())
print("Missing values:", result.isnull().sum().sum())

print("\nLanguage distribution:")
print(result["language"].value_counts())

print("\nIntent distribution:")
print(result["intent"].value_counts())

print("\n[PASS] Dataset quality checks")
print("Saved:", output)

