import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from speech_to_text_v131 import (
    SpeechToTextV131,
)
from stt_candidate_selector import (
    calculate_agreement,
    select_candidate,
)

# =========================================================
# 1. TEST CANDIDATE FACTORY
# =========================================================


def candidate(
    text,
    accepted=True,
    mode="prompt_free",
):

    return {
        "text": text,
        "accepted": accepted,
        "mode": mode,
        "reason": ("passed" if accepted else "rejected"),
        "safety": {
            "passed": accepted,
            "issues": ([] if accepted else ["test_rejection"]),
        },
        "processing_time": 0.1,
        "duration_after_vad": 2.0,
        "segment_count": 1,
        "segments": [],
    }


# =========================================================
# 2. MULTILINGUAL AGREEMENT
# =========================================================


@pytest.mark.parametrize(
    ("text_a", "text_b"),
    [
        (
            "When is my next EMI payment due?",
            "when is my next emi payment due",
        ),
        (
            "मेरी अगली ईएमआई कब देनी है?",
            "मेरी अगली ईएमआई कब देनी है",
        ),
        (
            "আমার ঋণের সুদের হার কত?",
            "আমার ঋণের সুদের হার কত",
        ),
    ],
)
def test_multilingual_agreement(
    text_a,
    text_b,
):

    result = select_candidate(
        candidate(text_a),
        candidate(text_b),
    )

    assert result["accepted"] is True

    assert result["next_action"] == "classify_intent"


# =========================================================
# 3. OBSERVED TRANSCRIPTION FAILURE
# =========================================================


def test_observed_emi_disagreement():

    result = select_candidate(
        candidate("When is my next EMI command you?"),
        candidate("When is my next EMI payment due?"),
    )

    assert result["accepted"] is False

    assert result["selected_candidate"] is None

    assert result["reason"] == ("transcription_disagreement")


def test_financial_amount_disagreement():

    result = select_candidate(
        candidate("My loan amount is 50000"),
        candidate("My loan amount is 150000"),
    )

    assert result["accepted"] is False


def test_negation_disagreement():

    result = select_candidate(
        candidate("My EMI is paid"),
        candidate("My EMI is not paid"),
    )

    assert result["accepted"] is False


# =========================================================
# 4. SAFETY AND FALLBACK DECISIONS
# =========================================================


@pytest.mark.parametrize(
    ("safe_a", "safe_b", "reason"),
    [
        (
            False,
            True,
            "primary_candidate_rejected",
        ),
        (
            True,
            False,
            "secondary_candidate_rejected",
        ),
        (
            False,
            False,
            "all_candidates_rejected",
        ),
    ],
)
def test_unsafe_candidate_decisions(
    safe_a,
    safe_b,
    reason,
):

    result = select_candidate(
        candidate("Loan status", safe_a),
        candidate("Loan status", safe_b),
    )

    assert result["accepted"] is False

    assert result["reason"] == reason

    assert result["selected_candidate"] is None


def test_empty_candidate():

    result = select_candidate(
        candidate(""),
        candidate(""),
    )

    assert result["accepted"] is False


def test_unsafe_agreement():

    result = select_candidate(
        candidate("payment " * 10, False),
        candidate("payment " * 10, False),
    )

    assert result["accepted"] is False


def test_similarity_bounds():

    result = calculate_agreement(
        "loan payment due",
        "loan payment status",
    )

    assert 0 <= result["word_similarity"] <= 1

    assert 0 <= result["character_similarity"] <= 1


# =========================================================
# 5. ENGINE INTEGRATION WITHOUT MODEL LOADING
# =========================================================


@pytest.mark.parametrize(
    ("safe_a", "safe_b", "text_a", "text_b", "expected"),
    [
        (
            True,
            True,
            "Loan status",
            "Loan status",
            True,
        ),
        (
            True,
            True,
            "EMI command you",
            "EMI payment due",
            False,
        ),
        (
            False,
            True,
            "Invalid output",
            "Loan status",
            False,
        ),
        (
            True,
            False,
            "Loan status",
            "Invalid output",
            False,
        ),
        (
            False,
            False,
            "Invalid A",
            "Invalid B",
            False,
        ),
    ],
)
def test_engine_decision(
    monkeypatch,
    safe_a,
    safe_b,
    text_a,
    text_b,
    expected,
):

    engine = SpeechToTextV131.__new__(SpeechToTextV131)

    engine.model_load_time = 0.0

    monkeypatch.setattr(
        engine,
        "validate_audio",
        lambda path: (None, {"duration": 5.0}),
    )

    monkeypatch.setattr(
        engine,
        "normalize_audio",
        lambda audio: audio,
    )

    responses = iter(
        [
            candidate(
                text_a,
                safe_a,
                "prompt_free",
            ),
            candidate(
                text_b,
                safe_b,
                "hotwords_only",
            ),
        ]
    )

    monkeypatch.setattr(
        engine,
        "decode_candidate",
        lambda *args, **kwargs: next(responses),
    )

    result = engine.transcribe(
        "mock.wav",
        language="en",
    )

    assert result["accepted"] is expected

    assert result["decoding_attempt_count"] == 2

    assert result["dual_pass_used"] is True

    if expected:
        assert result["text"] == text_a

        assert result["next_action"] == ("classify_intent")

    else:
        assert result["text"] == ""

        assert result["next_action"] == ("request_clarification")
