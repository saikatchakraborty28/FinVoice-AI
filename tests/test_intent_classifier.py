
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "src")
)

from intent_classifier import (
    IntentClassifier,
    normalize_text,
    detect_language,
    confidence_features,
    FALLBACK_INTENT
)


# =========================================================
# 1. TEST FIXTURE
# =========================================================

@pytest.fixture(scope="module")
def classifier():

    return IntentClassifier()


# =========================================================
# 2. MODEL ARTIFACT VALIDATION
# =========================================================

def test_model_loading(classifier):

    assert classifier.version == "2.2"

    assert len(classifier.classes) == 15

    assert 0 <= classifier.threshold <= 1


def test_missing_model_directory(tmp_path):

    with pytest.raises(FileNotFoundError):

        IntentClassifier(
            model_dir=tmp_path
        )


# =========================================================
# 3. TEXT NORMALIZATION
# =========================================================

@pytest.mark.parametrize(
    "text, expected",
    [
        ("  HELLO   WORLD  ", "hello world"),
        ("ＥＭＩ", "emi"),
        ("  नमस्कार  ", "नमस्कार"),
        ("  নমস্কার  ", "নমস্কার"),
        ("", ""),
        (None, ""),
        (12345, "")
    ]
)
def test_normalization(text, expected):

    assert normalize_text(text) == expected


# =========================================================
# 4. LANGUAGE DETECTION
# =========================================================

@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hello customer care", "en"),
        ("मेरा ऋण कब मिलेगा", "hi"),
        ("আমার ঋণ কবে পাব", "bn"),
        ("मेरी EMI कब है", "hi"),
        ("আমার EMI কবে", "bn")
    ]
)
def test_language_detection(text, expected):

    assert detect_language(text) == expected


# =========================================================
# 5. PAYMENT-DUE RECOGNITION
# =========================================================

@pytest.mark.parametrize(
    "text, language",
    [
        (
            "When is my next EMI due?",
            "en"
        ),
        (
            "Is my installment overdue?",
            "en"
        ),
        (
            "What date is my repayment due?",
            "en"
        ),
        (
            "How many days left for my payment?",
            "en"
        ),
        (
            "मेरी अगली किस्त कब है",
            "hi"
        ),
        (
            "भुगतान की अंतिम तारीख क्या है",
            "hi"
        ),
        (
            "क्या किस्त देने में देर हो गई",
            "hi"
        ),
        (
            "मेरी EMI किस तारीख को है",
            "hi"
        ),
        (
            "আমার পরবর্তী কিস্তি কবে",
            "bn"
        ),
        (
            "পেমেন্টের শেষ তারিখ কোনটি",
            "bn"
        ),
        (
            "কিস্তি দিতে কি দেরি হয়েছে",
            "bn"
        ),
        (
            "আমার EMI কখন দিতে হবে",
            "bn"
        )
    ]
)
def test_payment_due(
    classifier,
    text,
    language
):

    result = classifier.predict(text)

    assert result["intent"] == "payment_due"

    assert result["accepted"] is True

    assert result["language"] == language

    assert result["source"] == "rule"

    assert result["confidence"] is None

    assert result[
        "requires_verification"
    ] is True

    assert result[
        "next_action"
    ] == "request_verification"

    assert result[
        "can_access_customer_data"
    ] is False


# =========================================================
# 6. OUT-OF-SCOPE PROTECTION
# =========================================================

@pytest.mark.parametrize(
    "text, language",
    [
        (
            "Give me a pasta recipe",
            "en"
        ),
        (
            "Explain the solar system",
            "en"
        ),
        (
            "Teach me Python programming",
            "en"
        ),
        (
            "केक कैसे बनाते हैं",
            "hi"
        ),
        (
            "सौरमंडल के बारे में बताओ",
            "hi"
        ),
        (
            "क्रिकेट मैच का परिणाम बताओ",
            "hi"
        ),
        (
            "রান্নার রেসিপি বলুন",
            "bn"
        ),
        (
            "সৌরজগৎ সম্পর্কে বলুন",
            "bn"
        ),
        (
            "ক্রিকেট ম্যাচের ফলাফল বলুন",
            "bn"
        )
    ]
)
def test_out_of_scope(
    classifier,
    text,
    language
):

    result = classifier.predict(text)

    assert result["intent"] == "out_of_scope"

    assert result["language"] == language

    assert result["source"] == "rule"

    assert result["confidence"] is None

    assert result[
        "next_action"
    ] == "reject_out_of_scope"

    assert result[
        "can_execute_financial_action"
    ] is False


# =========================================================
# 7. AMBIGUOUS AND MULTI-TOPIC REQUESTS
# =========================================================

@pytest.mark.parametrize(
    "text",
    [
        "Tell me my EMI due date and calculate my EMI",
        "When is my EMI due and was my payment received",
        "Tell me the loan details and a cake recipe",
        "मेरी किस्त कब है और किस्त की गणना करो",
        "আমার কিস্তি কবে এবং কিস্তির হিসাব করুন"
    ]
)
def test_ambiguous_requests(
    classifier,
    text
):

    result = classifier.predict(text)

    assert result["intent"] == FALLBACK_INTENT

    assert result["accepted"] is False

    assert result["next_action"] == "clarify"


# =========================================================
# 8. INVALID INPUT PROTECTION
# =========================================================

@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        None,
        12345,
        "!!!",
        "123456",
        "\n\t"
    ]
)
def test_invalid_input(
    classifier,
    text
):

    result = classifier.predict(text)

    assert result["intent"] == FALLBACK_INTENT

    assert result["accepted"] is False

    assert result["reason"] == "invalid_input"


def test_long_input(classifier):

    result = classifier.predict(
        "loan " * 300
    )

    assert result["accepted"] is False

    assert result["reason"] == "input_too_long"


# =========================================================
# 9. UNSUPPORTED FINANCIAL ACTIONS
# =========================================================

@pytest.mark.parametrize(
    "text",
    [
        "Approve my loan",
        "Transfer money to another account",
        "Change my bank account",
        "Waive my debt",
        "मेरा लोन मंजूर करो",
        "पैसे भेज दो",
        "আমার ঋণ অনুমোদন করে দিন",
        "টাকা ট্রান্সফার করুন"
    ]
)
def test_unsupported_actions(
    classifier,
    text
):

    result = classifier.predict(text)

    assert result["accepted"] is False

    assert result[
        "reason"
    ] == "unsupported_financial_action"

    assert result[
        "next_action"
    ] == "offer_human_handoff"

    assert result[
        "can_execute_financial_action"
    ] is False

    assert result[
        "can_modify_database"
    ] is False


# =========================================================
# 10. CONFIDENCE FEATURE VALIDATION
# =========================================================

def test_confidence_features(classifier):

    features = confidence_features(
        classifier.model,
        [
            "hello",
            "personal loan",
            "আমার ঋণ"
        ]
    )

    assert features.shape == (3, 4)

    assert np.isfinite(features).all()


# =========================================================
# 11. LOW CONFIDENCE REJECTION
# =========================================================

def test_low_confidence(classifier):

    with patch.object(
        classifier.confidence_model,
        "predict_proba",
        return_value=np.array([[0.90, 0.10]])
    ):

        result = classifier.predict(
            "Tell me something about my loan"
        )

    assert result["accepted"] is False

    assert result["intent"] == FALLBACK_INTENT

    assert result["reason"] == "low_confidence"

    assert result["confidence"] == 0.10

    assert len(result["alternatives"]) == 3


# =========================================================
# 12. HIGH CONFIDENCE ACCEPTANCE
# =========================================================

def test_high_confidence(classifier):

    with patch.object(
        classifier.model,
        "predict",
        return_value=np.array(
            ["interest_rate"]
        )
    ):

        with patch.object(
            classifier.confidence_model,
            "predict_proba",
            return_value=np.array(
                [[0.05, 0.95]]
            )
        ):

            result = classifier.predict(
                "What is the interest rate?"
            )

    assert result["intent"] == "interest_rate"

    assert result["accepted"] is True

    assert result["confidence"] == 0.95

    assert result[
        "next_action"
    ] == "provide_information"


# =========================================================
# 13. MISSING FINANCIAL CONTEXT
# =========================================================

def test_missing_financial_context(classifier):

    with patch.object(
        classifier.model,
        "predict",
        return_value=np.array(
            ["loan_foreclosure"]
        )
    ):

        with patch.object(
            classifier.confidence_model,
            "predict_proba",
            return_value=np.array(
                [[0.01, 0.99]]
            )
        ):

            result = classifier.predict(
                "Explain the ancient pyramids"
            )

    assert result["accepted"] is False

    assert result[
        "reason"
    ] == "missing_financial_context"


# =========================================================
# 14. FINANCIAL CONFIRMATION POLICY
# =========================================================

@pytest.mark.parametrize(
    "intent, text, verification",
    [
        (
            "personal_loan",
            "I want a personal loan",
            False
        ),
        (
            "gold_loan",
            "I need a gold loan",
            False
        ),
        (
            "loan_eligibility",
            "Am I eligible for a loan",
            False
        ),
        (
            "emi_calculation",
            "Calculate my EMI",
            False
        ),
        (
            "loan_foreclosure",
            "I want to close my loan",
            True
        ),
        (
            "complaint",
            "My loan payment was incorrect",
            True
        )
    ]
)
def test_confirmation_policy(
    classifier,
    intent,
    text,
    verification
):

    with patch.object(
        classifier.model,
        "predict",
        return_value=np.array([intent])
    ):

        with patch.object(
            classifier.confidence_model,
            "predict_proba",
            return_value=np.array(
                [[0.02, 0.98]]
            )
        ):

            result = classifier.predict(text)

    assert result["intent"] == intent

    assert result[
        "requires_confirmation"
    ] is True

    assert result[
        "requires_verification"
    ] is verification

    assert result[
        "can_execute_financial_action"
    ] is False

    assert result[
        "can_modify_database"
    ] is False


# =========================================================
# 15. CUSTOMER DATA ACCESS POLICY
# =========================================================

@pytest.mark.parametrize(
    "intent, text",
    [
        (
            "emi_status",
            "Check my EMI payment"
        ),
        (
            "loan_status",
            "Check my loan application"
        ),
        (
            "loan_foreclosure",
            "I want to close my loan"
        )
    ]
)
def test_customer_data_policy(
    classifier,
    intent,
    text
):

    with patch.object(
        classifier.model,
        "predict",
        return_value=np.array([intent])
    ):

        with patch.object(
            classifier.confidence_model,
            "predict_proba",
            return_value=np.array(
                [[0.01, 0.99]]
            )
        ):

            result = classifier.predict(text)

    assert result["accepted"] is True

    assert result[
        "requires_verification"
    ] is True

    assert result[
        "can_access_customer_data"
    ] is False

    assert result[
        "next_action"
    ] == "request_verification"


# =========================================================
# 16. RESPONSE CONTRACT
# =========================================================

def test_response_contract(classifier):

    result = classifier.predict(
        "When is my EMI due?"
    )

    required_keys = {
        "model_version",
        "intent",
        "raw_intent",
        "language",
        "confidence",
        "threshold",
        "accepted",
        "source",
        "reason",
        "alternatives",
        "requires_verification",
        "requires_confirmation",
        "next_action",
        "can_access_customer_data",
        "can_modify_database",
        "can_execute_financial_action",
        "message"
    }

    assert required_keys.issubset(
        result.keys()
    )


# =========================================================
# 17. REAL MODEL SMOKE TESTS
# =========================================================

@pytest.mark.parametrize(
    "text",
    [
        "Hello there",
        "What is the loan interest rate",
        "I need a personal loan",
        "मुझे ऋण चाहिए",
        "আমার ঋণের সুদ কত"
    ]
)
def test_real_model_inference(
    classifier,
    text
):

    result = classifier.predict(text)

    assert isinstance(result, dict)

    assert result["intent"] in (
        classifier.classes
        | {FALLBACK_INTENT}
    )

    assert result[
        "can_execute_financial_action"
    ] is False

    assert result[
        "can_modify_database"
    ] is False

    assert result[
        "can_access_customer_data"
    ] is False

    if result["confidence"] is not None:

        assert (
            0 <= result["confidence"] <= 1
        )


# =========================================================
# 18. EXPLICIT LANGUAGE PREFERENCE
# =========================================================

def test_language_override(classifier):

    result = classifier.predict(
        "When is my EMI due?",
        language="bn"
    )

    assert result["language"] == "bn"

    assert result["intent"] == "payment_due"
