import time
from pathlib import Path

from speech_to_text_v13 import (
    SpeechToTextV13,
    safe_number,
)
from stt_candidate_selector import select_candidate

# =========================================================
# 1. CONFIGURATION
# =========================================================

VERSION = "1.3.1"

ROOT = Path(__file__).resolve().parents[1]

AUDIO_DIR = ROOT / "audio"

SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
}

LANGUAGE_CONFIDENCE_THRESHOLD = 0.50

MAX_DECODING_ATTEMPTS = 2


# =========================================================
# 2. DUAL-PASS STT ENGINE
# =========================================================


class SpeechToTextV131(SpeechToTextV13):
    def transcribe(
        self,
        audio_path,
        language=None,
    ):

        started = time.perf_counter()

        if language is not None and language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language: {language}")

        audio, metadata = self.validate_audio(audio_path)

        audio = self.normalize_audio(audio)

        automatic = language is None

        language_probability = None

        preliminary_text = ""

        detection_time = 0.0

        attempts = []

        decision = None

        rejection_reason = None

        # ================================================
        # 3. AUTOMATIC LANGUAGE DETECTION
        # ================================================

        if automatic:
            detection_started = time.perf_counter()

            detection = self.detect_language(audio)

            language = detection["language"]

            language_probability = safe_number(detection["language_probability"])

            preliminary_text = detection["preliminary_text"]

            detection_time = round(
                time.perf_counter() - detection_started,
                4,
            )

            if language not in SUPPORTED_LANGUAGES:
                rejection_reason = "unsupported_detected_language"

            elif (
                language_probability is None
                or not 0 <= language_probability <= 1
                or language_probability < LANGUAGE_CONFIDENCE_THRESHOLD
            ):
                rejection_reason = "low_language_confidence"

            elif not preliminary_text.strip():
                rejection_reason = "empty_preliminary_transcription"

        # ================================================
        # 4. INDEPENDENT DECODING PASSES
        # ================================================

        if rejection_reason is None:
            candidate_a = self.decode_candidate(
                audio,
                language,
                mode="prompt_free",
            )

            attempts.append(candidate_a)

            candidate_b = self.decode_candidate(
                audio,
                language,
                mode="hotwords_only",
            )

            attempts.append(candidate_b)

            # ============================================
            # 5. CANDIDATE COMPARISON
            # ============================================

            decision = select_candidate(
                candidate_a,
                candidate_b,
            )

            if not decision["accepted"]:
                rejection_reason = decision["reason"]

        # ================================================
        # 6. FINAL ACCEPTANCE DECISION
        # ================================================

        accepted = decision is not None and decision["accepted"] is True

        selected = decision["selected_candidate"] if accepted else None

        suggestion = (
            decision["unconfirmed_suggestion"] if decision is not None else None
        )

        processing_time = time.perf_counter() - started

        duration = metadata["duration"]

        rtf = processing_time / duration

        # Only accepted text may be passed downstream.

        return {
            "version": VERSION,
            "model": "faster-whisper-base",
            "device": "cpu",
            "compute_type": "int8",
            "beam_size": 5,
            "text": (selected["text"] if accepted else ""),
            "diagnostic_text": (attempts[0]["text"] if attempts else ""),
            "unconfirmed_suggestion": (suggestion["text"] if suggestion else None),
            "preliminary_text": preliminary_text,
            "language": language,
            "language_name": SUPPORTED_LANGUAGES.get(
                language,
                "Unknown",
            ),
            "language_detection_mode": ("automatic" if automatic else "specified"),
            "language_probability": (language_probability),
            "language_probability_measured": automatic,
            "accepted": accepted,
            "reason": (decision["reason"] if accepted else rejection_reason),
            "next_action": ("classify_intent" if accepted else "request_clarification"),
            "selected_mode": (selected["mode"] if accepted else None),
            "dual_pass_used": len(attempts) == 2,
            "fallback_used": (len(attempts) == 2 and not attempts[0]["accepted"]),
            "decoding_attempt_count": len(attempts),
            "max_decoding_attempts": (MAX_DECODING_ATTEMPTS),
            "candidate_comparison": decision,
            "safety": (
                selected["safety"]
                if accepted
                else {
                    "passed": False,
                    "reason": rejection_reason,
                }
            ),
            "audio": metadata,
            "duration_after_vad": (
                selected["duration_after_vad"] if accepted else None
            ),
            "model_load_time": self.model_load_time,
            "language_detection_time": detection_time,
            "decoding_time": round(
                sum(item["processing_time"] for item in attempts),
                4,
            ),
            "processing_time": round(
                processing_time,
                4,
            ),
            "real_time_factor": round(rtf, 4),
            "faster_than_real_time": rtf < 1.0,
            "segment_count": (selected["segment_count"] if accepted else 0),
            "segments": (selected["segments"] if accepted else []),
            "attempts": attempts,
        }


# =========================================================
# 7. DISPLAY RESULTS
# =========================================================


def display_result(result):

    for index, attempt in enumerate(
        result["attempts"],
        start=1,
    ):
        print(f"\nCANDIDATE {index}")

        print(f"Mode: {attempt['mode']}")

        print(f"Text: {attempt['text']}")

        print(f"Accepted: {attempt['accepted']}")

        print(f"Issues: {attempt['safety']['issues']}")

    comparison = result["candidate_comparison"]

    if comparison is not None:
        print("\nCANDIDATE COMPARISON")

        for key, value in comparison["agreement"].items():
            print(f"{key}: {value}")

    print("\nFINAL RESULT")

    for key in [
        "version",
        "text",
        "language",
        "accepted",
        "reason",
        "selected_mode",
        "dual_pass_used",
        "fallback_used",
        "decoding_attempt_count",
        "processing_time",
        "real_time_factor",
        "next_action",
        "unconfirmed_suggestion",
    ]:
        print(f"{key}: {result[key]}")


# =========================================================
# 8. SMOKE TEST
# =========================================================


def main():

    print("=" * 70)

    print("FINVOICE AI - STT ENGINE V1.3.1")

    print("=" * 70)

    engine = SpeechToTextV131()

    print("[PASS] Model initialized")

    test_cases = [
        ("customer_input.wav", None),
        ("customer_input.wav", "en"),
        ("multilingual_STT-001.wav", "en"),
        ("multilingual_STT-002.wav", "en"),
        ("multilingual_STT-003.wav", "hi"),
    ]

    for filename, language in test_cases:
        audio_path = AUDIO_DIR / filename

        if not audio_path.is_file():
            print(f"[SKIP] Missing: {filename}")

            continue

        mode = language or "automatic"

        print("\n" + "=" * 70)

        print(f"Audio: {filename}")

        print(f"Language mode: {mode}")

        try:
            result = engine.transcribe(
                audio_path,
                language=language,
            )

        except (OSError, RuntimeError, ValueError) as error:
            print(f"[ERROR] {error}")

            continue

        display_result(result)

        report_path = engine.save_report(
            result,
            filename=(f"stt_v131_{audio_path.stem}_{mode}.json"),
        )

        print(f"\nReport saved: {report_path}")

    print("\nSTT V1.3.1 SMOKE TEST FINISHED")


if __name__ == "__main__":
    main()
