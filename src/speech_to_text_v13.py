
import json
import math
import time
from pathlib import Path

from speech_to_text_v12 import SpeechToText as BaseSpeechToText
from stt_safety import LANGUAGE_HOTWORDS
from stt_safety_v13 import validate_transcription_v13

# =========================================================
# 1. CONFIGURATION
# =========================================================

VERSION = "1.3"

ROOT = Path(__file__).resolve().parents[1]

AUDIO_DIR = ROOT / "audio"

REPORT_DIR = ROOT / "reports" / "stt"

SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
}

BEAM_SIZE = 5

LANGUAGE_CONFIDENCE_THRESHOLD = 0.50

MAX_DECODING_ATTEMPTS = 2


# =========================================================
# 2. NUMERICAL SAFETY
# =========================================================


def safe_number(value):

    if value is None:
        return None

    value = float(value)

    return value if math.isfinite(value) else None


# =========================================================
# 3. STT V1.3 ENGINE
# =========================================================


class SpeechToTextV13(BaseSpeechToText):

    def decode_candidate(
        self,
        audio,
        language,
        mode="prompt_free",
    ):

        if mode not in {
            "prompt_free",
            "hotwords_only",
        }:

            raise ValueError(
                f"Unsupported decoding mode: {mode}"
            )

        hotwords = (
            LANGUAGE_HOTWORDS.get(language)
            if mode == "hotwords_only"
            else None
        )

        started = time.perf_counter()

        segments, info = self.model.transcribe(
            audio,
            language=language,
            task="transcribe",
            beam_size=BEAM_SIZE,
            temperature=0.0,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 500,
            },
            condition_on_previous_text=False,
            initial_prompt=None,
            hotwords=hotwords,
            word_timestamps=False,
        )

        segment_results = []

        for segment in segments:

            text = segment.text.strip()

            if not text:
                continue

            segment_results.append(
                {
                    "start": safe_number(
                        segment.start
                    ),
                    "end": safe_number(
                        segment.end
                    ),
                    "text": text,
                    "avg_logprob": safe_number(
                        segment.avg_logprob
                    ),
                    "no_speech_probability": (
                        safe_number(
                            segment.no_speech_prob
                        )
                    ),
                    "compression_ratio": safe_number(
                        segment.compression_ratio
                    ),
                }
            )

        transcription = " ".join(
            segment["text"]
            for segment in segment_results
        )

        duration_after_vad = safe_number(
            info.duration_after_vad
        )

        safety = validate_transcription_v13(
            text=transcription,
            language=language,
            segments=segment_results,
            duration_after_vad=duration_after_vad,
            initial_prompt=None,
            hotwords=hotwords,
        )

        return {
            "mode": mode,
            "text": transcription,
            "language": language,
            "accepted": safety["passed"],
            "reason": safety["reason"],
            "safety": safety,
            "segments": segment_results,
            "segment_count": len(segment_results),
            "duration_after_vad": duration_after_vad,
            "processing_time": round(
                time.perf_counter() - started,
                4,
            ),
        }

    # =====================================================
    # 4. SAFE TRANSCRIPTION PIPELINE
    # =====================================================

    def transcribe(
        self,
        audio_path,
        language=None,
    ):

        started = time.perf_counter()

        if (
            language is not None
            and language not in SUPPORTED_LANGUAGES
        ):

            raise ValueError(
                f"Unsupported language: {language}"
            )

        audio, metadata = self.validate_audio(
            audio_path
        )

        audio = self.normalize_audio(audio)

        attempts = []

        preliminary_text = ""

        language_probability = None

        language_detection_time = 0.0

        detection_measured = language is None

        selected = None

        rejection_reason = None

        # Automatic language detection.

        if language is None:

            detection_started = (
                time.perf_counter()
            )

            detection = self.detect_language(audio)

            language = detection["language"]

            language_probability = safe_number(
                detection["language_probability"]
            )

            preliminary_text = detection[
                "preliminary_text"
            ]

            language_detection_time = round(
                time.perf_counter()
                - detection_started,
                4,
            )

            if language not in SUPPORTED_LANGUAGES:

                rejection_reason = (
                    "unsupported_detected_language"
                )

            elif (
                language_probability is None
                or language_probability
                < LANGUAGE_CONFIDENCE_THRESHOLD
            ):

                rejection_reason = (
                    "low_language_confidence"
                )

            elif not preliminary_text.strip():

                rejection_reason = (
                    "empty_preliminary_transcription"
                )

        # Primary prompt-free decoding.

        if rejection_reason is None:

            primary = self.decode_candidate(
                audio,
                language,
                mode="prompt_free",
            )

            attempts.append(primary)

            if primary["accepted"]:

                selected = primary

            else:

                # Controlled fallback: hotwords only.

                fallback = self.decode_candidate(
                    audio,
                    language,
                    mode="hotwords_only",
                )

                attempts.append(fallback)

                if fallback["accepted"]:

                    selected = fallback

                else:

                    rejection_reason = (
                        "all_decoding_attempts_rejected"
                    )

        accepted = selected is not None

        diagnostic_candidate = (
            selected
            if accepted
            else attempts[-1]
            if attempts
            else None
        )

        processing_time = (
            time.perf_counter() - started
        )

        duration = metadata["duration"]

        rtf = processing_time / duration

        # Rejected output is never exposed as
        # the accepted downstream transcription.

        return {
            "version": VERSION,
            "model": "faster-whisper-base",
            "device": "cpu",
            "compute_type": "int8",
            "beam_size": BEAM_SIZE,
            "text": (
                selected["text"]
                if accepted
                else ""
            ),
            "diagnostic_text": (
                diagnostic_candidate["text"]
                if diagnostic_candidate
                else ""
            ),
            "preliminary_text": preliminary_text,
            "language": language,
            "language_name": SUPPORTED_LANGUAGES.get(
                language,
                "Unknown",
            ),
            "language_detection_mode": (
                "automatic"
                if detection_measured
                else "specified"
            ),
            "language_probability": (
                language_probability
            ),
            "language_probability_measured": (
                detection_measured
            ),
            "accepted": accepted,
            "reason": (
                "transcription_safety_passed"
                if accepted
                else rejection_reason
            ),
            "next_action": (
                "classify_intent"
                if accepted
                else "request_clarification"
            ),
            "selected_mode": (
                selected["mode"]
                if accepted
                else None
            ),
            "fallback_used": len(attempts) > 1,
            "decoding_attempt_count": len(attempts),
            "max_decoding_attempts": (
                MAX_DECODING_ATTEMPTS
            ),
            "safety": (
                diagnostic_candidate["safety"]
                if diagnostic_candidate
                else {
                    "passed": False,
                    "reason": rejection_reason,
                }
            ),
            "audio": metadata,
            "duration_after_vad": (
                diagnostic_candidate[
                    "duration_after_vad"
                ]
                if diagnostic_candidate
                else None
            ),
            "model_load_time": self.model_load_time,
            "language_detection_time": (
                language_detection_time
            ),
            "decoding_time": round(
                sum(
                    attempt["processing_time"]
                    for attempt in attempts
                ),
                4,
            ),
            "processing_time": round(
                processing_time, 4
            ),
            "real_time_factor": round(rtf, 4),
            "faster_than_real_time": rtf < 1.0,
            "segment_count": (
                diagnostic_candidate["segment_count"]
                if diagnostic_candidate
                else 0
            ),
            "segments": (
                diagnostic_candidate["segments"]
                if diagnostic_candidate
                else []
            ),
            "attempts": attempts,
        }

    # =====================================================
    # 5. REPORT GENERATION
    # =====================================================

    @staticmethod
    def save_report(
        result,
        filename="transcription_report_v13.json",
    ):

        if (
            Path(filename).name != filename
            or not filename.endswith(".json")
        ):

            raise ValueError(
                "Invalid report filename."
            )

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        report_path = REPORT_DIR / filename

        with report_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=4,
                allow_nan=False,
            )

        return report_path


# =========================================================
# 6. ENGINE SMOKE TEST
# =========================================================


def main():

    print("=" * 70)

    print("FINVOICE AI - STT ENGINE V1.3")

    print("=" * 70)

    print("\nLoading existing Faster-Whisper model...")

    engine = SpeechToTextV13()

    print("[PASS] Model initialized")

    audio_path = (
        AUDIO_DIR / "customer_input.wav"
    )

    if not audio_path.is_file():

        raise FileNotFoundError(audio_path)

    print(f"\nAudio: {audio_path.name}")

    for language in (None, "en"):

        mode = (
            "automatic"
            if language is None
            else "specified_english"
        )

        print("\n" + "=" * 70)

        print(f"TEST MODE: {mode}")

        result = engine.transcribe(
            audio_path,
            language=language,
        )

        for index, attempt in enumerate(
            result["attempts"],
            start=1,
        ):

            print(f"\nAttempt {index}")

            print(
                f"Mode: {attempt['mode']}"
            )

            print(
                f"Text: {attempt['text']}"
            )

            print(
                f"Accepted: {attempt['accepted']}"
            )

            print(
                f"Reason: {attempt['reason']}"
            )

            print(
                f"Issues: "
                f"{attempt['safety']['issues']}"
            )

        print("\nFINAL RESULT")

        for key in [
            "version",
            "text",
            "language",
            "accepted",
            "reason",
            "selected_mode",
            "fallback_used",
            "decoding_attempt_count",
            "processing_time",
            "real_time_factor",
            "next_action",
        ]:

            print(f"{key}: {result[key]}")

        report_path = engine.save_report(
            result,
            filename=f"stt_v13_{mode}.json",
        )

        print(f"\nReport saved: {report_path}")

    print("\nSTT V1.3 SMOKE TEST COMPLETED")


if __name__ == "__main__":

    main()
