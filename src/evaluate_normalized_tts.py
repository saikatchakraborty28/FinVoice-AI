import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from normalized_tts import (
    PUBLIC_DEMO_SAMPLES,
    NormalizedTextToSpeech,
)

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports" / "tts"

UNIT_REPORT = REPORT_DIR / "tts_regression_report.xml"

FINAL_REPORT = REPORT_DIR / "tts_final_report.json"

EXPECTED_UNIT_TESTS = 82
EXPECTED_LIVE_CHECKS = 18

PRIVATE_DEMO_SAMPLES = {
    "en": "Demo customer C1001. Loan amount is ₹85,000.",
    "hi": "डेमो ग्राहक C1001। ऋण की राशि ₹85,000 है।",
    "bn": "ডেমো গ্রাহক C1001। ঋণের পরিমাণ ₹85,000।",
}


def read_unit_report():
    if not UNIT_REPORT.is_file():
        raise FileNotFoundError("Run the automated regression tests first.")

    root = ET.parse(UNIT_REPORT).getroot()

    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")

    total = sum(int(suite.get("tests", 0)) for suite in suites)

    failed = sum(int(suite.get("failures", 0)) for suite in suites)

    errors = sum(int(suite.get("errors", 0)) for suite in suites)

    skipped = sum(int(suite.get("skipped", 0)) for suite in suites)

    passed = total - failed - errors - skipped

    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "approved": (total == EXPECTED_UNIT_TESTS and passed == EXPECTED_UNIT_TESTS),
    }


def add_result(results, name, passed):
    passed = bool(passed)

    results.append(
        {
            "test": name,
            "passed": passed,
        }
    )

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")


def evaluate_sample(
    tts,
    language,
    text,
    sample_type,
    expected_engine,
    results,
):
    print("\n" + "=" * 65)

    print(f"LANGUAGE: {language} | TYPE: {sample_type}")

    print("=" * 65)

    print(f"Original: {text}")

    started = time.perf_counter()
    prefix = f"{sample_type} - {language}"
    confirmed = None

    if sample_type == "public":
        print("Normalized:", tts.prepare_speech(text, language))
        result = tts.speak(text, language)
        success = result.get("status") == "success" and result.get("played") is True
        add_result(results, f"{prefix}: Audio generation and playback", success)
        add_result(
            results,
            f"{prefix}: Correct engine selection",
            result.get("engine") == expected_engine,
        )
        confirmed = False
        if success:
            confirmed = input(
                "Was the voice natural, and were the financial values "
                "pronounced correctly? (y/n): "
            ).strip().lower() == "y"
        add_result(results, f"{prefix}: Human listening validation", confirmed)
    else:
        # Prevent real network requests or playback even if the policy regresses.
        with (
            patch.object(tts, "synthesize_neural", side_effect=RuntimeError) as neural,
            patch.object(tts, "play", return_value=False) as playback,
        ):
            result = tts.speak(text, language)
        add_result(
            results,
            f"{prefix}: Text-only fallback",
            result.get("status") == "text_fallback"
            and result.get("reason") == "private_or_unapproved_text",
        )
        add_result(
            results,
            f"{prefix}: No speech engine or playback",
            result.get("engine") is None
            and result.get("played") is False
            and not playback.called,
        )
        add_result(
            results,
            f"{prefix}: Private text never sent to neural service",
            not neural.called,
        )

    elapsed = time.perf_counter() - started
    print(f"Engine: {result.get('engine')}")
    print(f"Status: {result.get('status')}")
    print(f"Time including playback: {elapsed:.2f}s")
    return {
        "language": language,
        "sample_type": sample_type,
        "engine": result.get("engine"),
        "expected_engine": expected_engine,
        "status": result.get("status"),
        "human_confirmed": confirmed,
        "execution_time_seconds": round(elapsed, 4),
    }


def main():
    started = time.perf_counter()

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 65)
    print("FINVOICE AI - FINAL TTS EVALUATION")
    print("=" * 65)

    print("Synthetic demonstration data only.")

    unit_summary = read_unit_report()

    print("\nAUTOMATED REGRESSION RESULTS")

    for key, value in unit_summary.items():
        print(f"{key}: {value}")

    if not unit_summary["approved"]:
        raise RuntimeError("Automated regression has not passed.")

    tts = NormalizedTextToSpeech(
        allow_online=True,
        public_texts=PUBLIC_DEMO_SAMPLES.values(),
    )

    results = []
    live_samples = []

    print("\nPHASE 1 - HUMAN-LIKE NEURAL VOICES")

    for language, text in PUBLIC_DEMO_SAMPLES.items():
        sample = evaluate_sample(
            tts,
            language,
            text,
            "public",
            "edge-neural",
            results,
        )

        live_samples.append(sample)

    print("\nPHASE 2 - PRIVATE RESPONSE PROTECTION")

    for language, text in PRIVATE_DEMO_SAMPLES.items():
        sample = evaluate_sample(
            tts,
            language,
            text,
            "private",
            None,
            results,
        )

        live_samples.append(sample)

    live_total = len(results)

    live_passed = sum(result["passed"] for result in results)

    live_failed = live_total - live_passed

    total = unit_summary["total"] + live_total

    passed = unit_summary["passed"] + live_passed

    failed = unit_summary["failed"] + unit_summary["errors"] + live_failed

    approved = (
        unit_summary["approved"]
        and live_total == EXPECTED_LIVE_CHECKS
        and live_passed == EXPECTED_LIVE_CHECKS
    )

    report = {
        "project": "FinVoice AI",
        "task": "07.7",
        "component": "Final Integrated TTS",
        "version": "1.2",
        "configuration": {
            "languages": ["en", "hi", "bn"],
            "primary_engine": "edge-neural",
            "offline_engine": None,
            "fallback_mode": "text_only",
            "private_text_only": True,
            "financial_normalization": True,
            "original_text_allowlist": True,
            "synthetic_data_only": True,
            "model_retraining": False,
        },
        "automated_regression": unit_summary,
        "live_evaluation": {
            "total_checks": live_total,
            "passed": live_passed,
            "failed": live_failed,
        },
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "skipped": unit_summary["skipped"],
            "success_rate": round(
                passed / max(total, 1) * 100,
                2,
            ),
            "execution_time_seconds": round(
                time.perf_counter() - started,
                4,
            ),
            "approved": approved,
        },
        "live_samples": live_samples,
        "results": results,
    }

    with FINAL_REPORT.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 65)

    print("FINAL TTS EVALUATION SUMMARY")

    print("=" * 65)

    for key, value in report["summary"].items():
        print(f"{key}: {value}")

    print(f"\nReport saved: {FINAL_REPORT}")

    if approved:
        print("\nTEXT-TO-SPEECH SUBSYSTEM APPROVED")
    else:
        print("\nTEXT-TO-SPEECH SUBSYSTEM NEEDS REVIEW")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
