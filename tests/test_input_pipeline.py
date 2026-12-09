import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from input_handler import (
    InputHandler,
    detect_language,
    normalize_text,
    validate_text,
)
from input_pipeline import InputPipeline

# =========================================================
# TEST HELPERS
# =========================================================


def make_handler(inputs=(), recorder=None):
    return InputHandler(
        recorder=recorder,
        input_fn=Mock(side_effect=list(inputs)),
        output_fn=Mock(),
    )


def make_input(
    text="What is the interest rate?",
    language="en",
    source="text",
    accepted=True,
    confirmed=True,
):
    return {
        "version": "1.0",
        "accepted": accepted,
        "text": text,
        "language": language,
        "source": source,
        "requested_mode": source,
        "customer_confirmed": confirmed,
        "fallback_used": False,
        "next_action": "classify_intent",
        "can_access_customer_data": False,
        "can_modify_database": False,
        "can_execute_financial_action": False,
    }


def make_prediction(
    intent="interest_rate",
    accepted=True,
    next_action="provide_information",
):
    return {
        "model_version": "2.2",
        "intent": intent,
        "raw_intent": intent,
        "language": "en",
        "confidence": 0.95,
        "threshold": 0.71,
        "accepted": accepted,
        "source": "ml",
        "reason": "test_prediction",
        "requires_verification": False,
        "requires_confirmation": False,
        "next_action": next_action,
        "can_access_customer_data": False,
        "can_modify_database": False,
        "can_execute_financial_action": False,
    }


def make_classifier(prediction=None):
    classifier = Mock()

    classifier.predict.return_value = (
        prediction if prediction is not None else make_prediction()
    )

    return classifier


def assert_permissions_disabled(result):
    assert result["can_access_customer_data"] is False
    assert result["can_modify_database"] is False
    assert result["can_execute_financial_action"] is False


# =========================================================
# SECTION 1: TEXT VALIDATION
# =========================================================


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("  Hello   customer  ", "Hello customer"),
        ("What is EMI?", "What is EMI?"),
        ("Hello\nworld", "Hello world"),
        ("ＦｉｎＶｏｉｃｅ", "FinVoice"),
        (None, ""),
        (123, ""),
    ],
)
def test_text_normalization(text, expected):
    assert normalize_text(text) == expected


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("", "empty_input"),
        ("   ", "empty_input"),
        ("!!!", "no_valid_letters"),
        ("123456", "no_valid_letters"),
        (None, "invalid_input_type"),
        (123, "invalid_input_type"),
        ("a" * 1001, "input_too_long"),
        ("Loan \ufffd query", "corrupted_unicode"),
        ("Loan\x00query", "invalid_control_character"),
        ("你好", "unsupported_script"),
    ],
)
def test_invalid_text(text, reason):
    result = validate_text(text)

    assert result["valid"] is False
    assert result["reason"] == reason


def test_maximum_valid_length():
    result = validate_text("a" * 1000)

    assert result["valid"] is True
    assert len(result["text"]) == 1000


# =========================================================
# SECTION 2: MULTILINGUAL INPUT
# TASK 04.7.4
# =========================================================


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("What is the interest rate?", "en"),
        ("मेरी अगली ईएमआई कब देनी है?", "hi"),
        ("আমার ঋণের সুদের হার কত?", "bn"),
        ("मुझे लोन की जानकारी चाहिए", "hi"),
        ("আমার EMI কবে দিতে হবে?", "bn"),
        ("मेरा EMI कब देना है?", "hi"),
    ],
)
def test_language_detection(text, language):
    assert detect_language(text) == language


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("What is a personal loan?", "en"),
        ("मेरी अगली ईएमआई कब देनी है?", "hi"),
        ("আমার ঋণের সুদের হার কত?", "bn"),
    ],
)
def test_automatic_multilingual_input(text, language):
    handler = make_handler([text])

    result = handler.capture(
        mode="text",
        language=None,
    )

    assert result["accepted"] is True
    assert result["text"] == text
    assert result["language"] == language
    assert result["source"] == "text"
    assert result["customer_confirmed"] is True
    assert result["next_action"] == "classify_intent"

    assert_permissions_disabled(result)


@pytest.mark.parametrize("language", ["en", "hi", "bn"])
def test_explicit_language_selection(language):
    handler = make_handler(["Loan information"])

    result = handler.capture(
        mode="text",
        language=language,
    )

    assert result["accepted"] is True
    assert result["language"] == language


def test_unsupported_language():
    handler = make_handler()

    with pytest.raises(ValueError):
        handler.capture(
            mode="text",
            language="fr",
        )


# =========================================================
# SECTION 3: TYPED INPUT RETRIES
# =========================================================


def test_invalid_input_recovery():
    handler = make_handler(["!!!", "What is a personal loan?"])

    result = handler.capture(mode="text")

    assert result["accepted"] is True
    assert result["attempts"] == 2


def test_maximum_text_attempts():
    handler = make_handler(["", "", ""])

    result = handler.capture(mode="text")

    assert result["accepted"] is False
    assert result["attempts"] == 3
    assert result["text"] == ""
    assert result["reason"] == "maximum_text_attempts_exhausted"


@pytest.mark.parametrize("command", ["/exit", "/quit"])
def test_text_exit_commands(command):
    handler = make_handler([command])

    result = handler.capture(mode="text")

    assert result["accepted"] is False
    assert result["next_action"] == "end_session"


def test_exit_mode():
    handler = make_handler()

    result = handler.capture(mode="exit")

    assert result["next_action"] == "end_session"


def test_invalid_mode():
    handler = make_handler()

    with pytest.raises(ValueError):
        handler.capture(mode="invalid")


def test_invalid_mode_type():
    handler = make_handler()

    with pytest.raises(TypeError):
        handler.capture(mode=123)


def test_text_mode_does_not_load_recorder():
    handler = make_handler(["Hello"])

    result = handler.capture(mode="text")

    assert result["accepted"] is True
    assert handler.recorder is None


# =========================================================
# SECTION 4: VOICE INPUT AND FALLBACK
# TASK 04.7.5
# =========================================================


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("What is the interest rate?", "en"),
        ("मेरी अगली ईएमआई कब देनी है?", "hi"),
        ("আমার ঋণের সুদের হার কত?", "bn"),
    ],
)
def test_confirmed_voice_input(text, language):
    recorder = Mock()

    recorder.capture.return_value = {
        "accepted": True,
        "text": text,
        "language": language,
        "customer_confirmed": True,
        "attempt_count": 1,
    }

    handler = make_handler(recorder=recorder)

    result = handler.capture(
        mode="voice",
        language=language,
    )

    assert result["accepted"] is True
    assert result["text"] == text
    assert result["source"] == "voice"
    assert result["language"] == language
    assert result["customer_confirmed"] is True
    assert result["fallback_used"] is False

    assert_permissions_disabled(result)


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("When is my EMI due?", "en"),
        ("मेरी अगली ईएमआई कब देनी है?", "hi"),
        ("আমার ঋণের সুদের হার কত?", "bn"),
    ],
)
def test_successful_typed_fallback(text, language):
    recorder = Mock()

    recorder.capture.return_value = {
        "accepted": False,
        "text": "",
        "customer_confirmed": False,
        "attempt_count": 3,
        "reason": "maximum_attempts_exhausted",
    }

    handler = make_handler(
        inputs=[text],
        recorder=recorder,
    )

    result = handler.capture(
        mode="voice",
        language=language,
    )

    assert result["accepted"] is True
    assert result["source"] == "text"
    assert result["requested_mode"] == "voice"
    assert result["fallback_used"] is True
    assert result["language"] == language
    assert result["text"] == text
    assert result["voice_attempts"] == 3

    assert_permissions_disabled(result)


def test_fallback_exhaustion():
    recorder = Mock()

    recorder.capture.return_value = {
        "accepted": False,
        "text": "",
        "attempt_count": 3,
        "reason": "maximum_attempts_exhausted",
    }

    handler = make_handler(
        inputs=["", "", ""],
        recorder=recorder,
    )

    result = handler.capture(mode="voice")

    assert result["accepted"] is False
    assert result["fallback_used"] is True
    assert result["voice_attempts"] == 3
    assert result["attempts"] == 3
    assert result["next_action"] == "request_clarification"


def test_microphone_error_fallback():
    recorder = Mock()

    recorder.capture.side_effect = OSError("Microphone unavailable")

    handler = make_handler(
        inputs=["What is EMI?"],
        recorder=recorder,
    )

    result = handler.capture(mode="voice")

    assert result["accepted"] is True
    assert result["fallback_used"] is True
    assert result["source"] == "text"
    assert result["voice_failure_reason"] == "voice_error:OSError"


def test_unconfirmed_voice_fallback():
    recorder = Mock()

    recorder.capture.return_value = {
        "accepted": True,
        "text": "Incorrect transcript",
        "language": "en",
        "customer_confirmed": False,
        "attempt_count": 1,
    }

    handler = make_handler(
        inputs=["Correct customer query"],
        recorder=recorder,
    )

    result = handler.capture(mode="voice")

    assert result["accepted"] is True
    assert result["fallback_used"] is True
    assert result["text"] == "Correct customer query"


def test_voice_language_mismatch_fallback():
    recorder = Mock()

    recorder.capture.return_value = {
        "accepted": True,
        "text": "Loan information",
        "language": "en",
        "customer_confirmed": True,
        "attempt_count": 1,
    }

    handler = make_handler(
        inputs=["मुझे लोन की जानकारी चाहिए"],
        recorder=recorder,
    )

    result = handler.capture(
        mode="voice",
        language="hi",
    )

    assert result["fallback_used"] is True
    assert result["language"] == "hi"
    assert result["source"] == "text"


# =========================================================
# SECTION 5: PIPELINE SAFETY
# TASK 04.7.6
# =========================================================


def test_rejected_input_not_classified():
    classifier = make_classifier()

    pipeline = InputPipeline(classifier=classifier)

    result = pipeline.classify_input(make_input(accepted=False))

    assert result["status"] == "rejected"
    assert result["classification"] is None

    classifier.predict.assert_not_called()


def test_unconfirmed_input_not_classified():
    classifier = make_classifier()

    pipeline = InputPipeline(classifier=classifier)

    result = pipeline.classify_input(
        make_input(
            source="voice",
            confirmed=False,
        )
    )

    assert result["status"] == "rejected"
    assert result["reason"] == "input_not_confirmed"

    classifier.predict.assert_not_called()


def test_invalid_text_not_classified():
    classifier = make_classifier()

    pipeline = InputPipeline(classifier=classifier)

    result = pipeline.classify_input(make_input(text="!!!"))

    assert result["status"] == "rejected"

    classifier.predict.assert_not_called()


def test_unsupported_language_not_classified():
    classifier = make_classifier()

    pipeline = InputPipeline(classifier=classifier)

    result = pipeline.classify_input(make_input(language="fr"))

    assert result["reason"] == "unsupported_language"

    classifier.predict.assert_not_called()


def test_invalid_source_not_classified():
    classifier = make_classifier()

    pipeline = InputPipeline(classifier=classifier)

    result = pipeline.classify_input(make_input(source="unknown"))

    assert result["reason"] == "invalid_input_source"

    classifier.predict.assert_not_called()


def test_session_exit_not_classified():
    classifier = make_classifier()

    handler = make_handler(["/exit"])

    pipeline = InputPipeline(
        input_handler=handler,
        classifier=classifier,
    )

    result = pipeline.run(mode="text")

    assert result["status"] == "ended"
    assert result["next_action"] == "end_session"

    classifier.predict.assert_not_called()


def test_financial_permissions_forced_disabled():
    prediction = make_prediction()

    prediction.update(
        {
            "can_access_customer_data": True,
            "can_modify_database": True,
            "can_execute_financial_action": True,
        }
    )

    pipeline = InputPipeline(classifier=make_classifier(prediction))

    result = pipeline.classify_input(make_input())

    assert_permissions_disabled(result)
    assert_permissions_disabled(result["classification"])

    # Ensure the original prediction is not modified.
    assert prediction["can_modify_database"] is True


def test_rejected_prediction_cannot_provide_information():
    prediction = make_prediction(
        accepted=False,
        next_action="provide_information",
    )

    pipeline = InputPipeline(classifier=make_classifier(prediction))

    result = pipeline.classify_input(make_input())

    assert result["status"] == "restricted"
    assert result["next_action"] == "request_clarification"


def test_unsupported_routing_action():
    prediction = make_prediction(next_action="execute_payment")

    pipeline = InputPipeline(classifier=make_classifier(prediction))

    result = pipeline.classify_input(make_input())

    assert result["status"] == "rejected"
    assert result["next_action"] == "request_clarification"

    assert_permissions_disabled(result)


def test_classifier_runtime_error():
    classifier = make_classifier()

    classifier.predict.side_effect = RuntimeError("Model unavailable")

    pipeline = InputPipeline(classifier=classifier)

    result = pipeline.classify_input(make_input())

    assert result["status"] == "error"
    assert result["next_action"] == "request_clarification"


def test_incomplete_classifier_output():
    classifier = make_classifier()

    classifier.predict.return_value = {"intent": "interest_rate"}

    pipeline = InputPipeline(classifier=classifier)

    result = pipeline.classify_input(make_input())

    assert result["status"] == "error"


def test_invalid_classifier_output():
    classifier = make_classifier()

    classifier.predict.return_value = "invalid"

    pipeline = InputPipeline(classifier=classifier)

    result = pipeline.classify_input(make_input())

    assert result["status"] == "error"


def test_rejected_input_does_not_load_model():
    pipeline = InputPipeline()

    result = pipeline.classify_input(make_input(accepted=False))

    assert result["status"] == "rejected"
    assert pipeline.classifier is None


# =========================================================
# SECTION 6: REAL MODEL INTEGRATION
# TASK 04.7.7
# =========================================================


@pytest.fixture(scope="module")
def real_pipeline():
    from intent_classifier import IntentClassifier

    return InputPipeline(classifier=IntentClassifier())


def test_real_interest_rate_prediction(real_pipeline):
    result = real_pipeline.classify_input(
        make_input(text=("What is the interest rate for a personal loan?"))
    )

    assert result["status"] == "classified"
    assert result["classification"]["intent"] == "interest_rate"
    assert result["classification"]["accepted"] is True
    assert result["next_action"] == "provide_information"

    assert_permissions_disabled(result)


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("When is my next EMI payment due?", "en"),
        ("मेरी अगली ईएमआई कब देनी है?", "hi"),
        ("আমার পরবর্তী কিস্তি কবে দিতে হবে?", "bn"),
    ],
)
def test_real_payment_due_prediction(
    real_pipeline,
    text,
    language,
):
    result = real_pipeline.classify_input(
        make_input(
            text=text,
            language=language,
        )
    )

    assert result["classification"] is not None
    assert result["classification"]["intent"] == "payment_due"
    assert result["classification"]["requires_verification"] is True
    assert result["next_action"] == "request_verification"

    assert_permissions_disabled(result)


def test_real_out_of_scope_prediction(real_pipeline):
    result = real_pipeline.classify_input(
        make_input(text="How do I bake a chocolate cake?")
    )

    assert result["classification"] is not None
    assert result["classification"]["intent"] == "out_of_scope"
    assert result["next_action"] == "reject_out_of_scope"

    assert_permissions_disabled(result)


def test_real_unauthorized_action(real_pipeline):
    result = real_pipeline.classify_input(
        make_input(text="Transfer money from my account.")
    )

    assert result["classification"] is not None
    assert result["classification"]["accepted"] is False
    assert result["next_action"] == "offer_human_handoff"

    assert_permissions_disabled(result)


def test_real_voice_to_text_to_intent(real_pipeline):
    recorder = Mock()

    recorder.capture.return_value = {
        "accepted": True,
        "text": "When is my next EMI payment due?",
        "language": "en",
        "customer_confirmed": True,
        "attempt_count": 1,
    }

    handler = make_handler(recorder=recorder)

    pipeline = InputPipeline(
        input_handler=handler,
        classifier=real_pipeline.classifier,
    )

    result = pipeline.run(
        mode="voice",
        language="en",
    )

    assert result["input"]["source"] == "voice"
    assert result["classification"]["intent"] == "payment_due"
    assert result["next_action"] == "request_verification"

    assert_permissions_disabled(result)


def test_real_fallback_to_intent(real_pipeline):
    recorder = Mock()

    recorder.capture.return_value = {
        "accepted": False,
        "text": "",
        "attempt_count": 3,
        "reason": "maximum_attempts_exhausted",
    }

    handler = make_handler(
        inputs=["When is my next EMI payment due?"],
        recorder=recorder,
    )

    pipeline = InputPipeline(
        input_handler=handler,
        classifier=real_pipeline.classifier,
    )

    result = pipeline.run(
        mode="voice",
        language="en",
    )

    assert result["input"]["fallback_used"] is True
    assert result["input"]["source"] == "text"
    assert result["classification"]["intent"] == "payment_due"
    assert result["next_action"] == "request_verification"

    assert_permissions_disabled(result)
