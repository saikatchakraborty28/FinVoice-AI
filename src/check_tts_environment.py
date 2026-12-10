import json
import tempfile
import time
from importlib.metadata import version as version_of
from pathlib import Path

from text_to_speech import VOICES, TextToSpeech

ROOT = Path(__file__).resolve().parents[1]
AUDIO_DIR = ROOT / "audio" / "tts_demo"
REPORT_DIR = ROOT / "reports" / "tts"

PUBLIC_SAMPLES = {
    "en": "Welcome to FinVoice AI. How can I assist you today?",
    "hi": "फिनवॉइस एआई में आपका स्वागत है। मैं आपकी कैसे सहायता कर सकता हूँ?",
    "bn": "ফিনভয়েস এআইতে আপনাকে স্বাগতম। আমি আপনাকে কীভাবে সাহায্য করতে পারি?",
}


def test_language(service, language, text):
    print(f"\nTEST LANGUAGE: {language}")
    output = AUDIO_DIR / f"demo_{language}.mp3"
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=AUDIO_DIR, prefix="tts_") as directory:
        result = service.synthesize(text, language, directory)
        passed = (
            result.get("status") == "success"
            and result.get("engine") == "edge-neural"
            and result.get("duration_seconds", 0) > 0
            and result.get("sample_rate", 0) > 0
        )
        if passed:
            Path(result["path"]).replace(output)

    elapsed = time.perf_counter() - started
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] Neural synthesis: {VOICES[language]}")
    if passed:
        print(f"Audio saved: {output}")
        print(f"Duration: {result['duration_seconds']} seconds")
    else:
        print(f"Reason: {result.get('reason', 'invalid_neural_audio')}")
    print(f"Synthesis time: {elapsed:.3f} seconds")
    return {
        "language": language,
        "voice": VOICES[language],
        "engine": result.get("engine"),
        "status": result.get("status"),
        "reason": result.get("reason"),
        "sample_rate": result.get("sample_rate"),
        "duration_seconds": result.get("duration_seconds", 0),
        "file": str(output.relative_to(ROOT)) if passed else None,
        "file_size_bytes": output.stat().st_size if passed else 0,
        "nonempty_audio": passed,
        "synthesis_time_seconds": round(elapsed, 4),
        "passed": passed,
    }


def main():
    print("=" * 65)
    print("FINVOICE AI - TTS ENVIRONMENT VALIDATION")
    print("=" * 65)
    version = version_of("edge-tts")
    print("[PASS] Neural TTS package located")
    print(f"Engine version: {version}")
    AUDIO_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    service = TextToSpeech(
        allow_online=True,
        public_texts=PUBLIC_SAMPLES.values(),
    )
    results = []
    for language, text in PUBLIC_SAMPLES.items():
        try:
            result = test_language(
                service,
                language,
                text,
            )
        except (OSError, ValueError, RuntimeError) as error:
            result = {
                "language": language,
                "passed": False,
                "error": str(error),
            }
            print(f"[FAIL] {language}: {error}")
        results.append(result)
    total = len(results)
    passed = sum(item["passed"] for item in results)
    report = {
        "project": "FinVoice AI",
        "task": "07.1-07.2",
        "version": "1.1",
        "engine": "edge-neural",
        "engine_version": version,
        "configuration": {
            "offline_synthesis": False,
            "private_text_only": True,
            "fallback_engine": None,
            "audio_format": "mp3",
            "languages": list(PUBLIC_SAMPLES),
            "cloud_api_required": True,
        },
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "success_rate": round(
                passed / total * 100,
                2,
            ),
            "approved": passed == total,
        },
        "results": results,
    }
    report_path = REPORT_DIR / "tts_environment_report.json"
    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("\n" + "=" * 65)
    print("FINAL TTS ENVIRONMENT SUMMARY")
    print("=" * 65)
    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {total - passed}")
    print(f"Success rate: {passed / total * 100:.2f}%")
    print(f"Approved: {passed == total}")
    print(f"Report saved: {report_path}")
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
