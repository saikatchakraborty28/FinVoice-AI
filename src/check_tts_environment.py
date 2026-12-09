import json
import os
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIO_DIR = ROOT / "audio" / "tts_demo"
REPORT_DIR = ROOT / "reports" / "tts"
VOICE_CONFIG = {
    "en": {
        "voice": "en",
        "speed": 150,
        "text": ("Welcome to FinVoice AI. How can I assist you today?"),
    },
    "hi": {
        "voice": "hi",
        "speed": 140,
        "text": ("फिनवॉइस एआई में आपका स्वागत है। मैं आपकी कैसे सहायता कर सकता हूँ?"),
    },
    "bn": {
        "voice": "bn",
        "speed": 140,
        "text": ("ফিনভয়েস এআইতে আপনাকে স্বাগতম। আমি আপনাকে কীভাবে সাহায্য করতে পারি?"),
    },
}


def find_espeak():
    configured = os.environ.get("FINVOICE_ESPEAK_PATH")
    if configured and Path(configured).is_file():
        return Path(configured)
    executable = shutil.which("espeak-ng")
    if executable:
        return Path(executable)
    for variable in ("ProgramFiles", "ProgramFiles(x86)"):
        directory = os.environ.get(variable)
        if not directory:
            continue
        candidate = Path(directory) / "eSpeak NG" / "espeak-ng.exe"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("eSpeak NG not found. Configure FINVOICE_ESPEAK_PATH.")


def run_engine(executable, arguments):
    return subprocess.run(
        [str(executable), *arguments],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=True,
    )


def validate_wav(path):
    with wave.open(str(path), "rb") as audio:
        channels = audio.getnchannels()
        sample_rate = audio.getframerate()
        frames = audio.getnframes()
        sample_width = audio.getsampwidth()
        payload = audio.readframes(frames)
    duration = frames / sample_rate if sample_rate > 0 else 0
    passed = (
        channels >= 1
        and sample_rate > 0
        and frames > 0
        and sample_width == 2
        and duration > 0
        and any(payload)
    )
    return {
        "channels": channels,
        "sample_rate": sample_rate,
        "sample_width": sample_width,
        "duration_seconds": round(duration, 3),
        "file_size_bytes": path.stat().st_size,
        "nonempty_audio": bool(payload),
        "passed": passed,
    }


def test_language(executable, language, config):
    print(f"\nTEST LANGUAGE: {language}")
    output = AUDIO_DIR / f"demo_{language}.wav"
    output.unlink(missing_ok=True)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(
        dir=AUDIO_DIR,
        prefix="tts_",
    ) as directory:
        input_file = Path(directory) / "input.txt"
        input_file.write_text(
            config["text"],
            encoding="utf-8",
        )
        run_engine(
            executable,
            [
                "-v",
                config["voice"],
                "-s",
                str(config["speed"]),
                "-b",
                "1",
                "-f",
                str(input_file),
                "-w",
                str(output),
            ],
        )
    elapsed = time.perf_counter() - started
    result = validate_wav(output)
    result.update(
        {
            "language": language,
            "voice": config["voice"],
            "speed": config["speed"],
            "file": str(output.relative_to(ROOT)),
            "synthesis_time_seconds": round(elapsed, 4),
        }
    )
    status = "PASS" if result["passed"] else "FAIL"
    print(f"[{status}] Speech synthesis completed")
    print(f"Voice: {config['voice']}")
    print(f"Duration: {result['duration_seconds']} seconds")
    print(f"Sample rate: {result['sample_rate']} Hz")
    print(f"Synthesis time: {elapsed:.3f} seconds")
    print(f"Audio saved: {output}")
    return result


def main():
    print("=" * 65)
    print("FINVOICE AI - TTS ENVIRONMENT VALIDATION")
    print("=" * 65)
    executable = find_espeak()
    version_result = run_engine(
        executable,
        ["--version"],
    )
    version = version_result.stdout.strip() or version_result.stderr.strip()
    print("[PASS] eSpeak NG located")
    print(f"Executable: {executable}")
    print(f"Engine version: {version}")
    AUDIO_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    results = []
    for language, config in VOICE_CONFIG.items():
        try:
            result = test_language(
                executable,
                language,
                config,
            )
        except (
            OSError,
            ValueError,
            EOFError,
            wave.Error,
            subprocess.SubprocessError,
        ) as error:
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
        "version": "1.0",
        "engine": "eSpeak NG",
        "engine_version": version,
        "configuration": {
            "offline_synthesis": True,
            "audio_format": "wav",
            "languages": list(VOICE_CONFIG),
            "cloud_api_required": False,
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
