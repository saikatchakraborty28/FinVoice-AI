import json
import unicodedata
from pathlib import Path

from speech_to_text import SpeechToText

# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

AUDIO_PATH = ROOT / "audio" / "customer_input.wav"

REPORT_DIR = ROOT / "reports" / "stt"

REFERENCE = "When is my next EMI payment due?"


# =========================================================
# 2. MULTILINGUAL TEXT NORMALIZATION
# =========================================================


def normalize(text):

    text = unicodedata.normalize("NFKC", text).casefold()

    text = "".join(
        " " if unicodedata.category(char).startswith("P") else char for char in text
    )

    return text.split()


# =========================================================
# 3. WORD ERROR RATE CALCULATION
# =========================================================


def word_error_rate(reference, prediction):

    ref = normalize(reference)

    pred = normalize(prediction)

    if not ref:
        raise ValueError("Empty reference.")

    previous = list(range(len(pred) + 1))

    for i, ref_word in enumerate(ref, start=1):
        current = [i]

        for j, pred_word in enumerate(pred, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + int(ref_word != pred_word),
                )
            )

        previous = current

    return previous[-1] / len(ref)


# =========================================================
# 4. PERFORMANCE METRICS
# =========================================================


def summarize(version, result):

    wer = word_error_rate(REFERENCE, result["text"])

    return {
        "version": version,
        "transcription": result["text"],
        "language": result["language"],
        "accepted": result["accepted"],
        "wer_percentage": round(wer * 100, 2),
        "word_accuracy_percentage": round((1 - wer) * 100, 2),
        "processing_time": result["processing_time"],
        "real_time_factor": result["real_time_factor"],
        "safety": result.get("safety"),
        "reason": result.get("reason"),
    }


# =========================================================
# 5. MAIN COMPARISON PIPELINE
# =========================================================


def main():

    print("=" * 75)

    print("FINVOICE AI - FINAL STT VERSION COMPARISON")

    print("=" * 75)

    print(f"\nReference: {REFERENCE}")

    confirmation = (
        input("Is this the original spoken sentence? (y/n): ").strip().lower()
    )

    if confirmation != "y":
        print("Comparison cancelled.")

        return

    # -----------------------------------------------------
    # Validate required files
    # -----------------------------------------------------

    previous_report = REPORT_DIR / "stt_version_comparison_v11.json"

    if not AUDIO_PATH.is_file():
        raise FileNotFoundError(f"Original audio file missing: {AUDIO_PATH}")

    if not previous_report.is_file():
        raise FileNotFoundError(
            f"Previous comparison report missing: {previous_report}"
        )

    # -----------------------------------------------------
    # Load previous performance results
    # -----------------------------------------------------

    with open(previous_report, encoding="utf-8") as file:
        historical = json.load(file)

    if historical.get("reference") != REFERENCE:
        raise ValueError(
            "Historical report reference does not match the current reference."
        )

    results = list(historical["results"])

    print("\n[PASS] Previous comparison report loaded")

    print("[PASS] Original audio file found")

    # -----------------------------------------------------
    # Initialize STT V1.2
    # -----------------------------------------------------

    print("\nLoading STT V1.2 engine...")

    engine = SpeechToText()

    print("[PASS] STT engine initialized")

    # -----------------------------------------------------
    # Test V1.2 automatic mode
    # -----------------------------------------------------

    print("\nTesting V1.2 automatic mode...")

    auto_result = engine.transcribe(AUDIO_PATH, language=None)

    if auto_result.get("version") != "1.2":
        raise RuntimeError(
            "Expected STT V1.2. Update src/speech_to_text.py before continuing."
        )

    # -----------------------------------------------------
    # Test V1.2 specified English mode
    # -----------------------------------------------------

    print("\nTesting V1.2 English mode...")

    english_result = engine.transcribe(AUDIO_PATH, language="en")

    # -----------------------------------------------------
    # Add new performance results
    # -----------------------------------------------------

    results.append(summarize("V1.2 Automatic", auto_result))

    results.append(summarize("V1.2 English", english_result))

    # -----------------------------------------------------
    # Display detailed results
    # -----------------------------------------------------

    for result in results:
        print("\n" + "-" * 75)

        for key, value in result.items():
            print(f"{key}: {value}")

    # -----------------------------------------------------
    # Display comparison summary
    # -----------------------------------------------------

    print("\n" + "=" * 75)

    print("FINAL STT COMPARISON SUMMARY")

    print("=" * 75)

    print(f"{'Version':<23}{'WER':>10}{'Accuracy':>12}{'RTF':>10}{'Accepted':>12}")

    for result in results:
        print(
            f"{result['version']:<23}"
            f"{result['wer_percentage']:>9.2f}%"
            f"{result['word_accuracy_percentage']:>11.2f}%"
            f"{result['real_time_factor']:>10.4f}"
            f"{result['accepted']:>12}"
        )

    # -----------------------------------------------------
    # Save final comparison report
    # -----------------------------------------------------

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "stt_version_comparison_v12.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            {"reference": REFERENCE, "results": results},
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        )

    print(f"\nReport saved to: {report_path}")

    print("\nFINAL STT COMPARISON COMPLETED")


# =========================================================
# 6. ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()
