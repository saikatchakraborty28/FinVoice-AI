import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from text_to_speech import TextToSpeech

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "tts" / "tts_service_report.json"
DEMO_DIR = ROOT / "audio" / "tts_runtime"
SAMPLES = {
    "en": ("Welcome to FinVoice AI. How may I assist you today?"),
    "hi": ("नमस्कार। फिनवॉइस एआई में आपका स्वागत है। मैं आपकी क्या सहायता कर सकती हूँ?"),
    "bn": ("নমস্কার। ফিনভয়েস এআইতে আপনাকে স্বাগতম। আমি আপনাকে কীভাবে সাহায্য করতে পারি?"),
}


def check(results, name, condition):
    passed = bool(condition)
    results.append(
        {
            "test": name,
            "passed": passed,
        }
    )
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}")


def test_neural_voices(service, directory, results):
    for language, text in SAMPLES.items():
        result = service.synthesize(
            text,
            language,
            directory,
        )
        check(
            results,
            f"Neural synthesis: {language}",
            result["status"] == "success" and result["engine"] == "edge-neural",
        )
        check(
            results,
            f"Valid audio duration: {language}",
            result.get("duration_seconds", 0) > 0,
        )
        played = False
        if result["status"] == "success":
            print(f"Playing {language} voice...")
            played = service.play(result["path"])
        check(
            results,
            f"Audio playback: {language}",
            played,
        )


def test_privacy(service, directory, results):
    private_text = (
        "Your synthetic outstanding loan balance is eighty-five thousand rupees."
    )
    existing_files = set(Path(directory).iterdir())
    with patch.object(service, "synthesize_neural") as neural:
        result = service.synthesize(private_text, "en", directory)
        check(results, "Private response not sent to cloud", not neural.called)
        check(
            results,
            "Private response remains text-only",
            result["status"] == "text_fallback"
            and result["engine"] is None
            and result["reason"] == "private_or_unapproved_text"
            and set(Path(directory).iterdir()) == existing_files,
        )


def test_fallback(service, directory, results):
    existing_files = set(Path(directory).iterdir())
    with patch.object(service, "synthesize_neural", side_effect=TimeoutError):
        result = service.synthesize(SAMPLES["en"], "en", directory)
        check(
            results,
            "Neural timeout returns text-only fallback",
            result["status"] == "text_fallback"
            and result["engine"] is None
            and result["fallback_used"] is True
            and result["reason"] == "speech_synthesis_failed"
            and set(Path(directory).iterdir()) == existing_files,
        )

    offline = TextToSpeech(allow_online=False, public_texts=SAMPLES.values())
    with patch.object(offline, "synthesize_neural") as neural:
        result = offline.synthesize(SAMPLES["en"], "en", directory)
        check(
            results,
            "Offline mode returns text without synthesizing",
            result["status"] == "text_fallback"
            and result["engine"] is None
            and result["reason"] == "online_speech_disabled"
            and not neural.called
            and set(Path(directory).iterdir()) == existing_files,
        )


def test_invalid_inputs(service, directory, results):
    cases = [
        ("", "en"),
        ("   ", "hi"),
        (None, "en"),
        ("Hello", "fr"),
        ("x" * 601, "en"),
    ]
    for index, (text, language) in enumerate(
        cases,
        start=1,
    ):
        result = service.synthesize(
            text,
            language,
            directory,
        )
        check(
            results,
            f"Invalid input rejected: {index}",
            result["status"] == "rejected",
        )


def main():
    print("=" * 65)
    print("FINVOICE AI - NEURAL TTS SERVICE EVALUATION")
    print("=" * 65)
    started = time.perf_counter()
    results = []
    DEMO_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    service = TextToSpeech(
        allow_online=True,
        public_texts=SAMPLES.values(),
    )
    with tempfile.TemporaryDirectory(
        dir=DEMO_DIR,
    ) as directory:
        test_neural_voices(
            service,
            directory,
            results,
        )
        test_privacy(
            service,
            directory,
            results,
        )
        test_fallback(
            service,
            directory,
            results,
        )
        test_invalid_inputs(
            service,
            directory,
            results,
        )
    total = len(results)
    passed = sum(item["passed"] for item in results)
    report = {
        "project": "FinVoice AI",
        "task": "07.3-07.4",
        "component": "Neural TTS and Audio Playback",
        "version": "1.1",
        "configuration": {
            "primary_engine": "edge-neural",
            "fallback_engine": None,
            "fallback_mode": "text_only",
            "private_text_only": True,
            "languages": ["en", "hi", "bn"],
            "online_text_allowlist": True,
        },
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "success_rate": round(
                passed / total * 100,
                2,
            ),
            "execution_time_seconds": round(
                time.perf_counter() - started,
                6,
            ),
            "approved": passed == total,
        },
        "results": results,
    }
    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    REPORT_PATH.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )
    print("\n" + "=" * 65)
    print("FINAL NEURAL TTS SUMMARY")
    print("=" * 65)
    for key, value in report["summary"].items():
        print(f"{key}: {value}")
    print(f"\nReport saved: {REPORT_PATH}")
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
