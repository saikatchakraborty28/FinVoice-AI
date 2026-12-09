import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from stt_safety_v13 import (
    validate_transcription_v13,
)

# =========================================================
# 1. TEST UTILITIES
# =========================================================


def make_segment(
    logprob=-0.40,
    no_speech=0.05,
    compression=1.10,
    start=0.0,
    end=2.5,
):

    return {
        "start": start,
        "end": end,
        "avg_logprob": logprob,
        "no_speech_probability": no_speech,
        "compression_ratio": compression,
    }


def evaluate(
    text,
    language="en",
    segments=None,
    duration=2.5,
    initial_prompt=None,
    hotwords=None,
):

    if segments is None:
        segments = [make_segment()]

    return validate_transcription_v13(
        text=text,
        language=language,
        segments=segments,
        duration_after_vad=duration,
        initial_prompt=initial_prompt,
        hotwords=hotwords,
    )


# =========================================================
# 2. VALID MULTILINGUAL TRANSCRIPTIONS
# =========================================================


@pytest.mark.parametrize(
    ("text", "language"),
    [
        (
            "When is my next EMI payment due?",
            "en",
        ),
        (
            "What is the interest rate for a personal loan?",
            "en",
        ),
        (
            "I want to check my outstanding loan balance.",
            "en",
        ),
        (
            "मेरी अगली ईएमआई कब देनी है?",
            "hi",
        ),
        (
            "गोल्ड लोन के लिए कौन से दस्तावेज चाहिए?",
            "hi",
        ),
        (
            "আমার ঋণের সুদের হার কত?",
            "bn",
        ),
        (
            "আমার পরবর্তী কিস্তি কবে দিতে হবে?",
            "bn",
        ),
    ],
)
def test_valid_multilingual_transcriptions(
    text,
    language,
):

    result = evaluate(text, language)

    assert result["passed"] is True

    assert result["next_action"] == ("classify_intent")


# =========================================================
# 3. OBSERVED PROMPT-COPY FAILURE
# =========================================================


def test_observed_english_prompt_hallucination():

    text = "EMI, payment due, installment, repayment, personal loan, interest rate,"

    result = evaluate(
        text,
        segments=[
            make_segment(
                logprob=-0.5136,
                no_speech=0.2215,
                compression=1.0441,
            )
        ],
        duration=2.128,
        initial_prompt=(
            "Financial customer service. "
            "EMI, payment due, installment, repayment, "
            "personal loan, gold loan, interest rate."
        ),
    )

    assert result["passed"] is False

    assert "keyword_list_hallucination" in result["issues"]


def test_contiguous_prompt_copy():

    result = evaluate(
        "EMI payment due installment repayment",
        initial_prompt=("EMI payment due installment repayment"),
    )

    assert result["passed"] is False

    assert "prompt_copy_hallucination" in result["issues"]


def test_high_overlap_short_query():

    result = evaluate("Personal loan")

    assert result["passed"] is True


# =========================================================
# 4. REPETITIVE HALLUCINATION
# =========================================================


def test_observed_hindi_hallucination():

    result = evaluate(
        "भुगतान, " * 19,
        language="hi",
        segments=[
            make_segment(
                logprob=-0.2065,
                no_speech=0.0033,
                compression=10.8286,
            )
        ],
        duration=3.872,
    )

    assert result["passed"] is False

    assert "repetitive_hallucination" in result["issues"]

    assert "segment_1_high_compression" in result["issues"]


def test_repeated_english_words():

    result = evaluate("payment " * 12)

    assert result["passed"] is False


# =========================================================
# 5. SEGMENT QUALITY CHECKS
# =========================================================


@pytest.mark.parametrize(
    ("segment", "expected_issue"),
    [
        (
            make_segment(logprob=-1.25),
            "segment_1_low_logprob",
        ),
        (
            make_segment(no_speech=0.85),
            "segment_1_high_no_speech",
        ),
        (
            make_segment(compression=4.55),
            "segment_1_high_compression",
        ),
        (
            make_segment(logprob=float("nan")),
            "segment_1_invalid_logprob",
        ),
        (
            make_segment(no_speech=float("inf")),
            "segment_1_invalid_no_speech",
        ),
        (
            make_segment(compression=None),
            "segment_1_invalid_compression",
        ),
        (
            make_segment(start=3.0, end=2.0),
            "segment_1_invalid_timestamps",
        ),
    ],
)
def test_segment_quality(
    segment,
    expected_issue,
):

    result = evaluate(
        "When is my next EMI payment due?",
        segments=[segment],
    )

    assert result["passed"] is False

    assert expected_issue in result["issues"]


def test_missing_segments():

    result = evaluate(
        "What is my loan status?",
        segments=[],
    )

    assert result["passed"] is False

    assert "no_valid_segments" in result["issues"]


# =========================================================
# 6. INVALID AND INCOMPLETE TRANSCRIPTIONS
# =========================================================


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("", "en"),
        ("???", "en"),
        ("প্য্য্য্য্য্য্য্য�", "bn"),
        ("আমার ঋণের সুদের হার কত?", "en"),
        ("What is the rate of in place for...", "en"),
        ("So, what is the rate of interest for a-", "en"),
    ],
)
def test_invalid_transcriptions(
    text,
    language,
):

    result = evaluate(text, language)

    assert result["passed"] is False

    assert result["next_action"] == ("request_clarification")


@pytest.mark.parametrize(
    "duration",
    [
        0.0,
        0.10,
        -1.0,
        float("nan"),
        None,
    ],
)
def test_invalid_speech_duration(duration):

    result = evaluate(
        "Hello",
        duration=duration,
    )

    assert result["passed"] is False


# =========================================================
# 7. SAFETY BOUNDARY TESTS
# =========================================================


def test_valid_segment_threshold_boundary():

    result = evaluate(
        "What is my loan status?",
        segments=[
            make_segment(
                logprob=-1.0,
                no_speech=0.59,
                compression=2.4,
            )
        ],
        duration=0.30,
    )

    assert result["passed"] is True


def test_no_speech_threshold_boundary():

    result = evaluate(
        "What is my loan status?",
        segments=[make_segment(no_speech=0.60)],
    )

    assert result["passed"] is False


def test_multiple_segments_one_invalid():

    result = evaluate(
        "I want to check my loan status.",
        segments=[
            make_segment(),
            make_segment(
                start=2.5,
                end=4.5,
                compression=5.0,
            ),
        ],
    )

    assert result["passed"] is False

    assert "segment_2_high_compression" in result["issues"]


def test_safety_version():

    result = evaluate("Hello")

    assert result["safety_version"] == "1.3"
