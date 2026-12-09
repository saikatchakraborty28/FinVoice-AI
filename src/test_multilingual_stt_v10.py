import csv
import json
import unicodedata
from pathlib import Path

import sounddevice as sd

from audio_recorder import AudioRecorder
from speech_to_text import SpeechToText

# =========================================================
# 1. CONFIGURATION
# =========================================================

VERSION = "1.0"

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports" / "stt"

RECORDING_DURATION = 8

TEST_CASES = [
    {
        "id": "STT-001",
        "language": "en",
        "reference": ("What is the interest rate for a personal loan?"),
        "keywords": [
            ["interest rate"],
            ["personal loan"],
        ],
    },
    {
        "id": "STT-002",
        "language": "en",
        "reference": ("I want to check my outstanding loan balance."),
        "keywords": [
            ["outstanding"],
            ["loan balance"],
        ],
    },
    {
        "id": "STT-003",
        "language": "hi",
        "reference": "मेरी अगली ईएमआई कब देनी है?",
        "keywords": [
            ["ईएमआई", "ई एम आई", "emi"],
            ["कब"],
        ],
    },
    {
        "id": "STT-004",
        "language": "hi",
        "reference": ("गोल्ड लोन के लिए कौन से दस्तावेज चाहिए?"),
        "keywords": [
            ["गोल्ड लोन", "gold loan"],
            ["दस्तावेज", "दस्तावेज़", "documents"],
        ],
    },
    {
        "id": "STT-005",
        "language": "bn",
        "reference": "আমার ঋণের সুদের হার কত?",
        "keywords": [
            ["ঋণ", "লোন", "loan"],
            ["সুদের হার", "interest rate"],
        ],
    },
    {
        "id": "STT-006",
        "language": "bn",
        "reference": ("আমার পরবর্তী কিস্তি কবে দিতে হবে?"),
        "keywords": [
            ["কিস্তি", "ইএমআই", "emi"],
            ["কবে"],
        ],
    },
]

LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
}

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
# 3. EDIT DISTANCE
# =========================================================


def edit_distance(reference, prediction):

    previous = list(range(len(prediction) + 1))

    for i, ref_item in enumerate(reference, start=1):
        current = [i]

        for j, pred_item in enumerate(prediction, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + int(ref_item != pred_item),
                )
            )

        previous = current

    return previous[-1]


# =========================================================
# 4. KEYWORD RECOGNITION
# =========================================================


def evaluate_keywords(prediction, keywords):

    normalized = normalize(prediction)

    recognized = []

    missing = []

    for alternatives in keywords:
        matched = any(normalize(keyword) in normalized for keyword in alternatives)

        if matched:
            recognized.append(alternatives[0])

        else:
            missing.append(alternatives[0])

    return {
        "recognized": recognized,
        "missing": missing,
        "recognized_count": len(recognized),
        "total_keywords": len(keywords),
    }


# =========================================================
# 5. EVALUATE INDIVIDUAL TRANSCRIPTION
# =========================================================


def evaluate_result(test, result, mode):

    reference = normalize(test["reference"])

    prediction = normalize(result["text"])

    reference_words = reference.split()

    predicted_words = prediction.split()

    word_errors = edit_distance(
        reference_words,
        predicted_words,
    )

    character_errors = edit_distance(
        list(reference),
        list(prediction),
    )

    wer = word_errors / len(reference_words)

    cer = character_errors / len(reference)

    keyword_result = evaluate_keywords(
        result["text"],
        test["keywords"],
    )

    return {
        "test_id": test["id"],
        "mode": mode,
        "expected_language": test["language"],
        "detected_language": result["language"],
        "language_match": (result["language"] == test["language"]),
        "reference": test["reference"],
        "transcription": result["text"],
        "reference_words": len(reference_words),
        "word_errors": word_errors,
        "reference_characters": len(reference),
        "character_errors": character_errors,
        "wer_percentage": round(wer * 100, 2),
        "cer_percentage": round(cer * 100, 2),
        "word_accuracy_percentage": round((1 - wer) * 100, 2),
        "exact_match": reference == prediction,
        "accepted": result["accepted"],
        "safety_passed": result["safety"]["passed"],
        "reason": result["reason"],
        "processing_time": result["processing_time"],
        "real_time_factor": result["real_time_factor"],
        "faster_than_real_time": (result["faster_than_real_time"]),
        "recognized_keywords": (keyword_result["recognized"]),
        "missing_keywords": (keyword_result["missing"]),
        "recognized_keyword_count": (keyword_result["recognized_count"]),
        "total_keywords": (keyword_result["total_keywords"]),
    }


# =========================================================
# 6. AGGREGATE PERFORMANCE METRICS
# =========================================================


def summarize(results):

    if not results:
        return {}

    total = len(results)

    total_words = sum(row["reference_words"] for row in results)

    total_word_errors = sum(row["word_errors"] for row in results)

    total_characters = sum(row["reference_characters"] for row in results)

    total_character_errors = sum(row["character_errors"] for row in results)

    total_keywords = sum(row["total_keywords"] for row in results)

    recognized_keywords = sum(row["recognized_keyword_count"] for row in results)

    wer = total_word_errors / total_words

    accepted = sum(row["accepted"] for row in results)

    exact_matches = sum(row["exact_match"] for row in results)

    accepted_exact = sum(row["accepted"] and row["exact_match"] for row in results)

    return {
        "total_tests": total,
        "total_reference_words": total_words,
        "total_word_errors": total_word_errors,
        "word_error_rate": round(wer * 100, 2),
        "word_accuracy": round((1 - wer) * 100, 2),
        "character_error_rate": round(
            total_character_errors / total_characters * 100,
            2,
        ),
        "keyword_recognition_rate": round(
            recognized_keywords / total_keywords * 100,
            2,
        ),
        "language_match_rate": round(
            sum(row["language_match"] for row in results) / total * 100,
            2,
        ),
        "exact_match_rate": round(exact_matches / total * 100, 2),
        "accepted_transcriptions": accepted,
        "rejected_transcriptions": total - accepted,
        "acceptance_rate": round(accepted / total * 100, 2),
        "accepted_exact_match_rate": (
            round(
                accepted_exact / accepted * 100,
                2,
            )
            if accepted
            else None
        ),
        "average_processing_time": round(
            sum(row["processing_time"] for row in results) / total,
            4,
        ),
        "average_real_time_factor": round(
            sum(row["real_time_factor"] for row in results) / total,
            4,
        ),
        "faster_than_real_time_rate": round(
            sum(row["faster_than_real_time"] for row in results) / total * 100,
            2,
        ),
    }


# =========================================================
# 7. DISPLAY INDIVIDUAL RESULT
# =========================================================


def display_result(result):

    print("\n" + "-" * 65)

    print(f"Mode: {result['mode']}")

    print(f"Reference: {result['reference']}")

    print(f"Transcription: {result['transcription']}")

    print(f"Detected language: {result['detected_language']}")

    print(f"Word accuracy: {result['word_accuracy_percentage']:.2f}%")

    print(f"WER: {result['wer_percentage']:.2f}%")

    print(f"CER: {result['cer_percentage']:.2f}%")

    print(f"Processing time: {result['processing_time']:.4f}s")

    print(f"RTF: {result['real_time_factor']:.4f}")

    print(f"Recognized keywords: {result['recognized_keywords']}")

    print(f"Missing keywords: {result['missing_keywords']}")

    print(f"Accepted: {result['accepted']}")

    print(f"Reason: {result['reason']}")


# =========================================================
# 8. REPORT GENERATION
# =========================================================


def save_reports(results, failures):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    automatic = [row for row in results if row["mode"] == "automatic"]

    specified = [row for row in results if row["mode"] == "specified"]

    report = {
        "test_version": VERSION,
        "stt_version": "1.2",
        "planned_recordings": len(TEST_CASES),
        "planned_inference_tests": (len(TEST_CASES) * 2),
        "completed_inference_tests": len(results),
        "failed_operations": failures,
        "automatic_mode": summarize(automatic),
        "specified_mode": summarize(specified),
        "language_metrics": {},
        "individual_results": results,
    }

    for language in LANGUAGES:
        report["language_metrics"][language] = {}

        for mode in ("automatic", "specified"):
            subset = [
                row
                for row in results
                if row["expected_language"] == language and row["mode"] == mode
            ]

            report["language_metrics"][language][mode] = summarize(subset)

    json_path = REPORT_DIR / "multilingual_stt_metrics.json"

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        )

    csv_path = REPORT_DIR / "multilingual_stt_results.csv"

    if results:
        with open(
            csv_path,
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=list(results[0]),
            )

            writer.writeheader()

            writer.writerows(results)

    print(f"\nJSON report: {json_path}")

    if results:
        print(f"CSV report: {csv_path}")

    return report


# =========================================================
# 9. MAIN LIVE TESTING PIPELINE
# =========================================================


def main():

    print("=" * 65)

    print("FINVOICE AI - MULTILINGUAL STT TEST")

    print(f"Testing framework version: {VERSION}")

    print("=" * 65)

    print("\nInitializing microphone...")

    recorder = AudioRecorder()

    print("\nLoading STT engine...")

    engine = SpeechToText()

    results = []

    failures = []

    for index, test in enumerate(TEST_CASES, start=1):
        print("\n" + "=" * 65)

        print(f"RECORDING {index}/{len(TEST_CASES)}")

        print(f"Test ID: {test['id']}")

        print(f"Language: {LANGUAGES[test['language']]}")

        print("\nSpeak this exact sentence:")

        print(test["reference"])

        input("\nPress Enter when ready...")

        while True:
            try:
                recording = recorder.record(duration=RECORDING_DURATION)

                filename = f"multilingual_{test['id']}.wav"

                audio_path = recorder.save(
                    recording,
                    filename=filename,
                )

            except (sd.PortAudioError, OSError, RuntimeError, ValueError) as error:
                print(f"\nRecording failed: {error}")

                retry = input("Retry recording? (y/n): ").strip().lower()

                if retry == "y":
                    continue

                failures.append(
                    {
                        "test_id": test["id"],
                        "stage": "recording",
                        "error": str(error),
                    }
                )

                audio_path = None

                break

            confirmation = (
                input("\nDid you speak the exact sentence? (y/n): ").strip().lower()
            )

            if confirmation == "y":
                break

            print("Recording will be repeated.")

        if audio_path is None:
            continue

        for mode, language in [
            ("automatic", None),
            ("specified", test["language"]),
        ]:
            try:
                print(f"\nTesting {mode} mode...")

                result = engine.transcribe(
                    audio_path,
                    language=language,
                )

                if result.get("version") != "1.2":
                    raise RuntimeError("Expected STT version 1.2.")

                evaluation = evaluate_result(
                    test,
                    result,
                    mode,
                )

                results.append(evaluation)

                display_result(evaluation)

            except (OSError, RuntimeError, ValueError) as error:
                failures.append(
                    {
                        "test_id": test["id"],
                        "stage": mode,
                        "error": str(error),
                    }
                )

                print(f"[FAIL] {mode}: {error}")

    # -----------------------------------------------------
    # Final summary
    # -----------------------------------------------------

    report = save_reports(
        results,
        failures,
    )

    print("\n" + "=" * 65)

    print("FINAL MULTILINGUAL STT SUMMARY")

    print("=" * 65)

    for mode in (
        "automatic_mode",
        "specified_mode",
    ):
        print(f"\n{mode.upper()}")

        for key, value in report[mode].items():
            print(f"{key}: {value}")

    print("\nLANGUAGE-WISE PERFORMANCE")

    for language, metrics in report["language_metrics"].items():
        print(f"\n{LANGUAGES[language]}")

        for mode, values in metrics.items():
            print(f"Mode: {mode}")

            if not values:
                print("No completed tests.")

                continue

            print(f"Word accuracy: {values['word_accuracy']:.2f}%")

            print(f"WER: {values['word_error_rate']:.2f}%")

            print(f"Keyword recognition: {values['keyword_recognition_rate']:.2f}%")

            print(f"Average RTF: {values['average_real_time_factor']:.4f}")

    print("\n" + "=" * 65)

    print(f"Completed tests: {len(results)}/12")

    print(f"Failed operations: {len(failures)}")

    if len(results) == 12 and not failures:
        print("MULTILINGUAL TEST EXECUTION COMPLETED")

    else:
        print("MULTILINGUAL TEST EXECUTION INCOMPLETE")


if __name__ == "__main__":
    main()
