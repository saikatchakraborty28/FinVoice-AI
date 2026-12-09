
import re
import unicodedata
from collections import Counter


# =========================================================
# 1. LANGUAGE-SPECIFIC FINANCIAL VOCABULARY
# =========================================================

LANGUAGE_HOTWORDS = {
    "en": (
        "EMI, payment due, installment, repayment, "
        "personal loan, gold loan, interest rate, "
        "loan eligibility, outstanding balance, "
        "loan foreclosure, loan status, documents, "
        "customer account, complaint"
    ),

    "hi": (
        "ईएमआई, किस्त, भुगतान, ब्याज दर, ऋण, "
        "व्यक्तिगत ऋण, गोल्ड लोन, बकाया राशि, "
        "भुगतान की तारीख, लोन, दस्तावेज, शिकायत"
    ),

    "bn": (
        "ইএমআই, কিস্তি, পেমেন্ট, সুদের হার, "
        "ঋণ, ব্যক্তিগত ঋণ, গোল্ড লোন, "
        "বকেয়া, পরিশোধের তারিখ, "
        "লোন, নথিপত্র, অভিযোগ"
    )
}


# =========================================================
# 2. SCRIPT IDENTIFICATION
# =========================================================

def detect_script(character):

    if not character.isalpha():
        return None

    name = unicodedata.name(character, "")

    if "BENGALI" in name:
        return "bn"

    if "DEVANAGARI" in name:
        return "hi"

    if "LATIN" in name:
        return "en"

    return "other"


def analyze_scripts(text):

    counts = Counter()

    for character in text:

        script = detect_script(character)

        if script is not None:
            counts[script] += 1

    total = sum(counts.values())

    if total == 0:
        return {}

    return {
        script: round(count / total, 4)
        for script, count in counts.items()
    }


# =========================================================
# 3. REPETITION DETECTION
# =========================================================

def detect_repetition(text):

    text = unicodedata.normalize(
        "NFKC", text
    ).casefold()

    # Repeated characters.
    if re.search(r"(.)\1{5,}", text):
        return True

    # Repeated character sequences.
    if re.search(
        r"(.{1,8}?)\1{5,}",
        text
    ):
        return True

    words = text.split()

    # Repeated words.
    if len(words) >= 6:

        counts = Counter(words)

        highest_frequency = max(
            counts.values()
        )

        if highest_frequency / len(words) >= 0.65:
            return True

    return False


# =========================================================
# 4. TRANSCRIPTION VALIDATION
# =========================================================

def validate_transcription(text, language):

    if not isinstance(text, str):

        return {
            "passed": False,
            "reason": "invalid_text_type",
            "script_distribution": {}
        }

    text = text.strip()

    if not text:

        return {
            "passed": False,
            "reason": "empty_transcription",
            "script_distribution": {}
        }

    if language not in LANGUAGE_HOTWORDS:

        return {
            "passed": False,
            "reason": "unsupported_language",
            "script_distribution": {}
        }

    scripts = analyze_scripts(text)

    if not scripts:

        return {
            "passed": False,
            "reason": "no_valid_letters",
            "script_distribution": scripts
        }

    if "\ufffd" in text:

        return {
            "passed": False,
            "reason": "corrupted_unicode",
            "script_distribution": scripts
        }

    if detect_repetition(text):

        return {
            "passed": False,
            "reason": "repetitive_hallucination",
            "script_distribution": scripts
        }

    expected_script_ratio = scripts.get(
        language, 0.0
    )

    # English output should primarily use Latin script.
    if language == "en":

        script_valid = (
            expected_script_ratio >= 0.80
        )

    else:

        # Permit English financial terms within
        # Hindi and Bengali customer queries.
        script_valid = (
            expected_script_ratio >= 0.30
            and scripts.get(language, 0.0)
            + scripts.get("en", 0.0) >= 0.90
        )

    if not script_valid:

        return {
            "passed": False,
            "reason": "language_script_mismatch",
            "script_distribution": scripts
        }

    return {
        "passed": True,
        "reason": "transcription_safety_passed",
        "script_distribution": scripts
    }


# =========================================================
# 5. STANDALONE SAFETY TEST
# =========================================================

def main():

    test_cases = [
        (
            "When is my next EMI payment due?",
            "en",
            True
        ),
        (
            "मेरी अगली EMI कब देनी है?",
            "hi",
            True
        ),
        (
            "আমার পরবর্তী EMI কবে দিতে হবে?",
            "bn",
            True
        ),
        (
            "পেন্ন্ন্ন্ন্ন্ন্ন্ন্ন্ন্ন্ন্ন্ন",
            "en",
            False
        ),
        (
            "payment payment payment payment "
            "payment payment",
            "en",
            False
        ),
        (
            "আমার পরবর্তী কিস্তি কবে?",
            "en",
            False
        ),
        (
            "",
            "en",
            False
        ),
        (
            "???",
            "en",
            False
        ),
        (
            "EMI payment \ufffd",
            "en",
            False
        ),
        (
            "Bonjour",
            "fr",
            False
        )
    ]

    passed = 0

    print("=" * 65)
    print("FINVOICE AI - STT SAFETY TEST")
    print("=" * 65)

    for index, case in enumerate(
        test_cases, start=1
    ):

        text, language, expected = case

        result = validate_transcription(
            text, language
        )

        success = (
            result["passed"] == expected
        )

        if success:
            passed += 1

        status = "PASS" if success else "FAIL"

        print(f"\n[{status}] Test {index}")
        print(f"Text: {text}")
        print(f"Language: {language}")
        print(f"Expected: {expected}")
        print(f"Actual: {result['passed']}")
        print(f"Reason: {result['reason']}")

    print("\n" + "=" * 65)

    print(
        f"Safety tests passed: "
        f"{passed}/{len(test_cases)}"
    )

    print(
        f"Success rate: "
        f"{passed / len(test_cases) * 100:.2f}%"
    )

    if passed != len(test_cases):
        raise SystemExit(1)

    print("ALL STT SAFETY CHECKS PASSED")


if __name__ == "__main__":
    main()
