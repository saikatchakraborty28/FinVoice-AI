import json
import math
import time
import unicodedata
from pathlib import Path

from speech_to_text import FINANCIAL_PROMPTS, SpeechToText
from stt_safety import LANGUAGE_HOTWORDS, validate_transcription

# =========================================================
# 1. CONFIGURATION
# =========================================================

VERSION = "1.0"

ROOT = Path(__file__).resolve().parents[1]

AUDIO_DIR = ROOT / "audio"

REPORT_DIR = ROOT / "reports" / "stt"

BEAM_SIZE = 5

TEST_CASES = [
    {
        "id": "CONTROL-001",
        "filename": "customer_input.wav",
        "language": "en",
        "reference": "When is my next EMI payment due?",
    },
    {
        "id": "STT-001",
        "filename": "multilingual_STT-001.wav",
        "language": "en",
        "reference": ("What is the interest rate for a personal loan?"),
    },
    {
        "id": "STT-002",
        "filename": "multilingual_STT-002.wav",
        "language": "en",
        "reference": ("I want to check my outstanding loan balance."),
    },
    {
        "id": "STT-003",
        "filename": "multilingual_STT-003.wav",
        "language": "hi",
        "reference": "मेरी अगली ईएमआई कब देनी है?",
    },
]

CONFIGURATIONS = [
    {
        "id": "A",
        "name": "Prompt-free",
        "use_prompt": False,
        "use_hotwords": False,
    },
    {
        "id": "B",
        "name": "Prompt only",
        "use_prompt": True,
        "use_hotwords": False,
    },
    {
        "id": "C",
        "name": "Hotwords only",
        "use_prompt": False,
        "use_hotwords": True,
    },
    {
        "id": "D",
        "name": "V1.2 configuration",
        "use_prompt": True,
        "use_hotwords": True,
    },
]

# =========================================================
# 2. TEXT NORMALIZATION
# =========================================================


def normalize(text):

    text = unicodedata.normalize("NFKC", text).casefold()

    text = "".join(
        " " if unicodedata.category(char).startswith("P") else char for char in text
    )

    return " ".join(text.split())


# =========================================================
# 3. WORD ERROR RATE
# =========================================================


def calculate_wer(reference, prediction):

    reference_words = normalize(reference).split()

    predicted_words = normalize(prediction).split()

    previous = list(range(len(predicted_words) + 1))

    for i, ref_word in enumerate(reference_words, start=1):
        current = [i]

        for j, pred_word in enumerate(predicted_words, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + int(ref_word != pred_word),
                )
            )

        previous = current

    errors = previous[-1]

    return {
        "word_errors": errors,
        "reference_words": len(reference_words),
        "wer_percentage": (
            round(
                errors / len(reference_words) * 100,
                2,
            )
            if reference_words
            else None
        ),
    }


# =========================================================
# 4. NUMERICAL SAFETY
# =========================================================


def safe_number(value):

    if value is None:
        return None

    value = float(value)

    if not math.isfinite(value):
        return None

    return round(value, 4)


# =========================================================
# 5. VOCABULARY OVERLAP DIAGNOSTIC
# =========================================================


def vocabulary_overlap(text, language):

    vocabulary = (
        FINANCIAL_PROMPTS.get(language, "") + " " + LANGUAGE_HOTWORDS.get(language, "")
    )

    vocabulary_words = set(normalize(vocabulary).split())

    predicted_words = normalize(text).split()

    if not predicted_words:
        return 0.0

    matching_words = sum(word in vocabulary_words for word in predicted_words)

    return round(
        matching_words / len(predicted_words),
        4,
    )


# =========================================================
# 6. EXPERIMENTAL DECODING
# =========================================================


def run_experiment(
    engine,
    audio,
    metadata,
    test,
    config,
    verified_reference,
):

    language = test["language"]

    prompt = FINANCIAL_PROMPTS.get(language) if config["use_prompt"] else None

    hotwords = LANGUAGE_HOTWORDS.get(language) if config["use_hotwords"] else None

    start_time = time.perf_counter()

    segments, info = engine.model.transcribe(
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
        initial_prompt=prompt,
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
                "start": safe_number(segment.start),
                "end": safe_number(segment.end),
                "text": text,
                "avg_logprob": safe_number(segment.avg_logprob),
                "no_speech_probability": safe_number(segment.no_speech_prob),
                "compression_ratio": safe_number(segment.compression_ratio),
            }
        )

    processing_time = time.perf_counter() - start_time

    transcription = " ".join(segment["text"] for segment in segment_results)

    safety = validate_transcription(
        transcription,
        language,
    )

    logprobs = [
        segment["avg_logprob"]
        for segment in segment_results
        if segment["avg_logprob"] is not None
    ]

    no_speech_values = [
        segment["no_speech_probability"]
        for segment in segment_results
        if segment["no_speech_probability"] is not None
    ]

    compression_values = [
        segment["compression_ratio"]
        for segment in segment_results
        if segment["compression_ratio"] is not None
    ]

    metrics = (
        calculate_wer(
            test["reference"],
            transcription,
        )
        if verified_reference
        else {
            "word_errors": None,
            "reference_words": None,
            "wer_percentage": None,
        }
    )

    return {
        "test_id": test["id"],
        "configuration": config["id"],
        "configuration_name": config["name"],
        "language": language,
        "reference": test["reference"],
        "reference_verified": verified_reference,
        "transcription": transcription,
        "prompt_enabled": config["use_prompt"],
        "hotwords_enabled": config["use_hotwords"],
        "wer_percentage": metrics["wer_percentage"],
        "word_errors": metrics["word_errors"],
        "reference_words": metrics["reference_words"],
        "vocabulary_overlap": vocabulary_overlap(
            transcription,
            language,
        ),
        "safety_passed": safety["passed"],
        "safety_reason": safety["reason"],
        "average_logprob": (
            safe_number(sum(logprobs) / len(logprobs)) if logprobs else None
        ),
        "maximum_no_speech_probability": (
            max(no_speech_values) if no_speech_values else None
        ),
        "maximum_compression_ratio": (
            max(compression_values) if compression_values else None
        ),
        "duration_after_vad": safe_number(info.duration_after_vad),
        "audio_duration": metadata["duration"],
        "processing_time": round(processing_time, 4),
        "real_time_factor": round(
            processing_time / metadata["duration"],
            4,
        ),
        "segments": segment_results,
    }


# =========================================================
# 7. DISPLAY RESULT
# =========================================================


def display_result(result):

    print("\n" + "-" * 70)

    print(f"Configuration: {result['configuration']} - {result['configuration_name']}")

    print(f"Transcription: {result['transcription']}")

    print(f"Reference verified: {result['reference_verified']}")

    print(f"WER: {result['wer_percentage']}")

    print(f"Vocabulary overlap: {result['vocabulary_overlap']:.2%}")

    print(f"Average log probability: {result['average_logprob']}")

    print(f"Maximum no-speech probability: {result['maximum_no_speech_probability']}")

    print(f"Maximum compression ratio: {result['maximum_compression_ratio']}")

    print(f"Speech duration after VAD: {result['duration_after_vad']}")

    print(f"Safety passed: {result['safety_passed']}")

    print(f"Safety reason: {result['safety_reason']}")

    print(f"Processing time: {result['processing_time']}s")

    print(f"RTF: {result['real_time_factor']}")


# =========================================================
# 8. AGGREGATE CONFIGURATION METRICS
# =========================================================


def summarize(results):

    summary = {}

    for config in CONFIGURATIONS:
        subset = [row for row in results if row["configuration"] == config["id"]]

        if not subset:
            continue

        verified = [row for row in subset if row["reference_verified"]]

        total_words = sum(row["reference_words"] for row in verified)

        total_errors = sum(row["word_errors"] for row in verified)

        summary[config["id"]] = {
            "name": config["name"],
            "total_tests": len(subset),
            "verified_reference_tests": len(verified),
            "verified_wer_percentage": (
                round(
                    total_errors / total_words * 100,
                    2,
                )
                if total_words
                else None
            ),
            "safety_passed": sum(row["safety_passed"] for row in subset),
            "safety_rejected": sum(not row["safety_passed"] for row in subset),
            "average_vocabulary_overlap": round(
                sum(row["vocabulary_overlap"] for row in subset) / len(subset),
                4,
            ),
            "average_processing_time": round(
                sum(row["processing_time"] for row in subset) / len(subset),
                4,
            ),
            "average_rtf": round(
                sum(row["real_time_factor"] for row in subset) / len(subset),
                4,
            ),
        }

    return summary


# =========================================================
# 9. MAIN EXPERIMENT
# =========================================================


def main():

    print("=" * 70)

    print("FINVOICE AI - STT PROMPT DIAGNOSTICS")

    print(f"Diagnostic version: {VERSION}")

    print("=" * 70)

    print("\nLoading existing STT model...")

    engine = SpeechToText()

    print("[PASS] Model initialized")

    results = []

    skipped = []

    for test in TEST_CASES:
        audio_path = AUDIO_DIR / test["filename"]

        print("\n" + "=" * 70)

        print(f"Test ID: {test['id']}")

        print(f"Audio: {audio_path.name}")

        print(f"Reference: {test['reference']}")

        if not audio_path.is_file():
            print("[SKIP] Audio file not found")

            skipped.append(test["id"])

            continue

        while True:
            answer = (
                input(
                    "\nWas this exact sentence spoken in the saved recording? (y/n/u): "
                )
                .strip()
                .lower()
            )

            if answer in {"y", "n", "u"}:
                break

            print("Enter y for yes, n for no, or u for uncertain.")

        verified_reference = answer == "y"

        if not verified_reference:
            print("[INFO] Stress-test recording. WER will not be calculated.")

        audio, metadata = engine.validate_audio(audio_path)

        audio = engine.normalize_audio(audio)

        for config in CONFIGURATIONS:
            result = run_experiment(
                engine,
                audio,
                metadata,
                test,
                config,
                verified_reference,
            )

            results.append(result)

            display_result(result)

    summary = summarize(results)

    report = {
        "diagnostic_version": VERSION,
        "engine_version": "1.2",
        "completed_experiments": len(results),
        "skipped_recordings": skipped,
        "summary": summary,
        "individual_results": results,
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = REPORT_DIR / "stt_prompt_diagnostics.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        )

    print("\n" + "=" * 70)

    print("FINAL PROMPT DIAGNOSTIC SUMMARY")

    print("=" * 70)

    for config_id, metrics in summary.items():
        print(f"\nCONFIGURATION {config_id}")

        for key, value in metrics.items():
            print(f"{key}: {value}")

    print(f"\nCompleted experiments: {len(results)}")

    print(f"Skipped recordings: {skipped}")

    print(f"\nReport saved: {report_path}")

    print("\nSTT PROMPT DIAGNOSTICS COMPLETED")


if __name__ == "__main__":
    main()
