
import json
import re
import unicodedata
from pathlib import Path

from speech_to_text import SpeechToText


ROOT = Path(__file__).resolve().parents[1]

AUDIO_PATH = ROOT / "audio" / "customer_input.wav"

REPORT_DIR = ROOT / "reports" / "stt"

BASELINE_PATH = (
    REPORT_DIR / "transcription_report_v1.json"
)

REFERENCE = "When is my next EMI payment due?"


def normalize(text):

    text = unicodedata.normalize("NFKC", text)

    text = text.lower()

    text = re.sub(
        r"[^\w\s]",
        "",
        text
    )

    return text.split()


def word_error_rate(reference, prediction):

    ref = normalize(reference)

    pred = normalize(prediction)

    if not ref:
        raise ValueError("Reference cannot be empty.")

    rows = len(ref) + 1

    cols = len(pred) + 1

    dp = [
        [0] * cols
        for _ in range(rows)
    ]

    for i in range(rows):
        dp[i][0] = i

    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):

        for j in range(1, cols):

            cost = int(
                ref[i - 1] != pred[j - 1]
            )

            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost
            )

    errors = dp[-1][-1]

    return errors / len(ref)


def summarize(version, result):

    wer = word_error_rate(
        REFERENCE,
        result["text"]
    )

    return {
        "version": version,
        "transcription": result["text"],
        "language": result["language"],
        "language_probability": result[
            "language_probability"
        ],
        "processing_time": result[
            "processing_time"
        ],
        "real_time_factor": result[
            "real_time_factor"
        ],
        "accepted": result["accepted"],
        "wer_percentage": round(
            wer * 100, 2
        ),
        "word_accuracy_percentage": round(
            (1 - wer) * 100, 2
        )
    }


def main():

    print("=" * 65)
    print("FINVOICE AI - STT VERSION COMPARISON")
    print("=" * 65)

    print(f"\nReference: {REFERENCE}")

    confirmation = input(
        "Did you speak this exact sentence? (y/n): "
    ).strip().lower()

    if confirmation != "y":

        print(
            "Update REFERENCE with the exact spoken "
            "sentence before calculating WER."
        )

        return

    with open(
        BASELINE_PATH,
        encoding="utf-8"
    ) as file:

        baseline = json.load(file)

    engine = SpeechToText()

    print("\nTesting optimized automatic detection...")

    optimized_auto = engine.transcribe(
        AUDIO_PATH,
        language=None
    )

    print("\nTesting optimized English mode...")

    optimized_english = engine.transcribe(
        AUDIO_PATH,
        language="en"
    )

    results = [
        summarize(
            "V1.0 Baseline",
            baseline
        ),
        summarize(
            "V1.1 Automatic",
            optimized_auto
        ),
        summarize(
            "V1.1 English",
            optimized_english
        )
    ]

    for result in results:

        print("\n" + "-" * 65)

        for key, value in result.items():

            print(f"{key}: {value}")

    report_path = (
        REPORT_DIR / "stt_version_comparison.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "reference": REFERENCE,
                "results": results
            },
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\n" + "=" * 65)
    print("STT COMPARISON SUMMARY")
    print("=" * 65)

    print(
        f"{'Version':<23}"
        f"{'WER':>10}"
        f"{'Accuracy':>12}"
        f"{'RTF':>10}"
    )

    for result in results:

        print(
            f"{result['version']:<23}"
            f"{result['wer_percentage']:>9.2f}%"
            f"{result['word_accuracy_percentage']:>11.2f}%"
            f"{result['real_time_factor']:>10.4f}"
        )

    print(f"\nReport saved to: {report_path}")

    print("\nSTT COMPARISON COMPLETED")


if __name__ == "__main__":

    main()
