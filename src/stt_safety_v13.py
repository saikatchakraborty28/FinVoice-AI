import math
import re
import unicodedata
from difflib import SequenceMatcher

from stt_safety import (
    LANGUAGE_HOTWORDS,
    validate_transcription,
)

# =========================================================
# 1. SAFETY CONFIGURATION
# =========================================================

VERSION = "1.3"

MAX_COMPRESSION_RATIO = 2.4

MIN_AVG_LOGPROB = -1.0

MAX_NO_SPEECH_PROBABILITY = 0.60

MIN_PROMPT_COPY_WORDS = 5

MIN_VOCABULARY_OVERLAP = 0.85

MIN_SPEECH_DURATION = 0.30

MIN_KEYWORD_LIST_ITEMS = 4


# =========================================================
# 2. TEXT NORMALIZATION
# =========================================================


def normalize_text(text):

    text = unicodedata.normalize("NFKC", text).casefold()

    text = "".join(
        " " if unicodedata.category(char).startswith("P") else char for char in text
    )

    return " ".join(text.split())


# =========================================================
# 3. NUMERICAL VALIDATION
# =========================================================


def is_valid_number(value):

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


# =========================================================
# 4. PROMPT-COPY DETECTION
# =========================================================


def analyze_prompt_copy(
    text,
    language,
    initial_prompt=None,
    hotwords=None,
):

    normalized_text = normalize_text(text)

    predicted_words = normalized_text.split()

    vocabulary_sources = [
        initial_prompt or "",
        hotwords or "",
        LANGUAGE_HOTWORDS.get(language, ""),
    ]

    vocabulary_words = set()

    longest_matching_sequence = 0

    for source in vocabulary_sources:
        source_words = normalize_text(source).split()

        vocabulary_words.update(source_words)

        if not source_words:
            continue

        matcher = SequenceMatcher(
            None,
            predicted_words,
            source_words,
            autojunk=False,
        )

        match = matcher.find_longest_match(
            0,
            len(predicted_words),
            0,
            len(source_words),
        )

        longest_matching_sequence = max(
            longest_matching_sequence,
            match.size,
        )

    matching_words = sum(word in vocabulary_words for word in predicted_words)

    overlap = matching_words / len(predicted_words) if predicted_words else 0.0

    sequence_ratio = (
        longest_matching_sequence / len(predicted_words) if predicted_words else 0.0
    )

    prompt_copy_detected = (
        len(predicted_words) >= MIN_PROMPT_COPY_WORDS
        and longest_matching_sequence >= MIN_PROMPT_COPY_WORDS
        and overlap >= MIN_VOCABULARY_OVERLAP
        and sequence_ratio >= 0.70
    )

    return {
        "word_count": len(predicted_words),
        "vocabulary_overlap": round(overlap, 4),
        "longest_matching_sequence": (longest_matching_sequence),
        "sequence_ratio": round(sequence_ratio, 4),
        "prompt_copy_detected": (prompt_copy_detected),
    }


# =========================================================
# 5. KEYWORD-LIST HALLUCINATION DETECTION
# =========================================================


def analyze_keyword_list(text, language):

    vocabulary = LANGUAGE_HOTWORDS.get(language, "")

    known_phrases = {
        normalize_text(phrase)
        for phrase in re.split(r"[,;،।]+", vocabulary)
        if normalize_text(phrase)
    }

    items = [
        normalize_text(item)
        for item in re.split(r"[,;،।]+", text)
        if normalize_text(item)
    ]

    matched_items = [item for item in items if item in known_phrases]

    match_ratio = len(matched_items) / len(items) if items else 0.0

    keyword_list_detected = len(items) >= MIN_KEYWORD_LIST_ITEMS and match_ratio >= 0.75

    return {
        "total_items": len(items),
        "matched_items": matched_items,
        "match_ratio": round(match_ratio, 4),
        "keyword_list_detected": (keyword_list_detected),
    }


# =========================================================
# 6. SEGMENT-LEVEL QUALITY ANALYSIS
# =========================================================


def analyze_segments(segments):

    issues = []

    warnings = []

    logprobs = []

    no_speech_values = []

    compression_values = []

    if not segments:
        return {
            "passed": False,
            "issues": ["no_valid_segments"],
            "warnings": [],
            "segment_count": 0,
            "average_logprob": None,
            "minimum_logprob": None,
            "maximum_no_speech_probability": None,
            "maximum_compression_ratio": None,
        }

    for index, segment in enumerate(segments, start=1):
        logprob = segment.get("avg_logprob")

        no_speech = segment.get(
            "no_speech_probability",
            segment.get("no_speech_prob"),
        )

        compression = segment.get("compression_ratio")

        if is_valid_number(logprob):
            logprobs.append(logprob)

            if logprob < MIN_AVG_LOGPROB:
                issues.append(f"segment_{index}_low_logprob")

        else:
            issues.append(f"segment_{index}_invalid_logprob")

        if is_valid_number(no_speech) and 0 <= no_speech <= 1:
            no_speech_values.append(no_speech)

            if no_speech >= MAX_NO_SPEECH_PROBABILITY:
                issues.append(f"segment_{index}_high_no_speech")

        else:
            issues.append(f"segment_{index}_invalid_no_speech")

        if is_valid_number(compression) and compression > 0:
            compression_values.append(compression)

            if compression > MAX_COMPRESSION_RATIO:
                issues.append(f"segment_{index}_high_compression")

        else:
            issues.append(f"segment_{index}_invalid_compression")

        start = segment.get("start")

        end = segment.get("end")

        if (
            not is_valid_number(start)
            or not is_valid_number(end)
            or start < 0
            or end <= start
        ):
            issues.append(f"segment_{index}_invalid_timestamps")

    return {
        "passed": not issues,
        "issues": issues,
        "warnings": warnings,
        "segment_count": len(segments),
        "average_logprob": (
            round(sum(logprobs) / len(logprobs), 4) if logprobs else None
        ),
        "minimum_logprob": (min(logprobs) if logprobs else None),
        "maximum_no_speech_probability": (
            max(no_speech_values) if no_speech_values else None
        ),
        "maximum_compression_ratio": (
            max(compression_values) if compression_values else None
        ),
    }


# =========================================================
# 7. ENHANCED TRANSCRIPTION VALIDATION
# =========================================================


def validate_transcription_v13(
    text,
    language,
    segments,
    duration_after_vad,
    initial_prompt=None,
    hotwords=None,
):

    issues = []

    warnings = []

    # Existing V1.2 safety checks.

    baseline = validate_transcription(
        text,
        language,
    )

    if not baseline["passed"]:
        issues.append(baseline["reason"])

    safe_text = text if isinstance(text, str) else ""

    # Prompt-copy analysis.

    prompt_analysis = analyze_prompt_copy(
        safe_text,
        language,
        initial_prompt,
        hotwords,
    )

    if prompt_analysis["prompt_copy_detected"]:
        issues.append("prompt_copy_hallucination")

    elif prompt_analysis["vocabulary_overlap"] >= MIN_VOCABULARY_OVERLAP:
        warnings.append("high_financial_vocabulary_overlap")

    # Keyword-list analysis.

    keyword_analysis = analyze_keyword_list(
        safe_text,
        language,
    )

    if keyword_analysis["keyword_list_detected"]:
        issues.append("keyword_list_hallucination")

    # Segment-level analysis.

    segment_analysis = analyze_segments(segments)

    issues.extend(segment_analysis["issues"])

    warnings.extend(segment_analysis["warnings"])

    # Speech duration validation.

    if not is_valid_number(duration_after_vad):
        issues.append("invalid_speech_duration")

    elif duration_after_vad < MIN_SPEECH_DURATION:
        issues.append("insufficient_speech_duration")

    # Explicit truncation indicators.

    if safe_text.rstrip().endswith(("...", "…", "-")):
        issues.append("possible_incomplete_transcription")

    # Remove duplicate rejection reasons.

    issues = list(dict.fromkeys(issues))

    warnings = list(dict.fromkeys(warnings))

    accepted = not issues

    return {
        "safety_version": VERSION,
        "passed": accepted,
        "reason": ("enhanced_transcription_safety_passed" if accepted else issues[0]),
        "issues": issues,
        "warnings": warnings,
        "next_action": ("classify_intent" if accepted else "request_clarification"),
        "baseline_safety": baseline,
        "prompt_analysis": prompt_analysis,
        "keyword_analysis": keyword_analysis,
        "segment_analysis": segment_analysis,
        "duration_after_vad": (
            duration_after_vad if is_valid_number(duration_after_vad) else None
        ),
    }
