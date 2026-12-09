import json
import time
from pathlib import Path

from audio_recorder import AudioRecorder
from speech_to_text_v131 import SpeechToTextV131

VERSION = "1.0"

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "stt"

MAX_RECORDING_ATTEMPTS = 3
RECORDING_DURATION = 8

MESSAGES = {
    "en": {
        "retry": "Please repeat your complete question clearly.",
        "confirm": "Is this exactly what you said?",
        "failed": "Unable to verify your speech. Please type your question.",
    },
    "hi": {
        "retry": "कृपया अपना पूरा प्रश्न स्पष्ट रूप से दोहराएं।",
        "confirm": "क्या आपने यही कहा था?",
        "failed": "कृपया अपना प्रश्न लिखकर बताएं।",
    },
    "bn": {
        "retry": "অনুগ্রহ করে আপনার সম্পূর্ণ প্রশ্নটি স্পষ্টভাবে বলুন।",
        "confirm": "আপনি কি ঠিক এটাই বলেছেন?",
        "failed": "অনুগ্রহ করে আপনার প্রশ্নটি লিখুন।",
    },
}


class ControlledRecorder:
    def __init__(self, recorder=None, engine=None):

        self.recorder = recorder if recorder is not None else AudioRecorder()

        self.engine = engine if engine is not None else SpeechToTextV131()

    def capture(self, language=None):

        if language not in (None, "en", "hi", "bn"):
            raise ValueError("Unsupported language")

        started = time.perf_counter()

        attempts = []

        messages = MESSAGES[language or "en"]

        for attempt in range(1, MAX_RECORDING_ATTEMPTS + 1):
            print("\n" + "=" * 60)

            print(f"RECORDING ATTEMPT {attempt}/{MAX_RECORDING_ATTEMPTS}")

            print("=" * 60)

            record = {
                "attempt": attempt,
                "status": None,
                "reason": None,
            }

            try:
                recording = self.recorder.record(duration=RECORDING_DURATION)

                audio_path = self.recorder.save(
                    recording,
                    filename=f"controlled_attempt_{attempt}.wav",
                )

                record["audio_path"] = str(audio_path)

                record["audio_quality"] = recording["quality"]

                result = self.engine.transcribe(
                    audio_path,
                    language=language,
                )

                record["stt_result"] = result

            except (ValueError, RuntimeError, OSError) as error:
                record["status"] = "recording_or_stt_failed"

                record["reason"] = str(error)

                attempts.append(record)

                print(f"[REJECTED] {error}")

                if attempt < MAX_RECORDING_ATTEMPTS:
                    print(messages["retry"])

                continue

            # Never accept rejected STT output.

            if not result["accepted"]:
                record["status"] = "transcription_rejected"

                record["reason"] = result["reason"]

                attempts.append(record)

                print(f"[REJECTED] {result['reason']}")

                if attempt < MAX_RECORDING_ATTEMPTS:
                    print(messages["retry"])

                continue

            text = result["text"].strip()

            if not text:
                record["status"] = "empty_transcription"

                attempts.append(record)

                continue

            # Customer confirmation protects against
            # shared errors and incomplete transcriptions.

            detected_language = result.get("language", "en")

            messages = MESSAGES.get(
                detected_language,
                MESSAGES["en"],
            )

            print("\nRECOGNIZED TEXT:")

            print(text)

            answer = input(f"\n{messages['confirm']} (y/n): ").strip().lower()

            if answer != "y":
                record["status"] = "customer_rejected"

                record["reason"] = "customer_confirmation_failed"

                attempts.append(record)

                if attempt < MAX_RECORDING_ATTEMPTS:
                    print(messages["retry"])

                continue

            record["status"] = "confirmed"

            attempts.append(record)

            return {
                "version": VERSION,
                "accepted": True,
                "text": text,
                "language": detected_language,
                "customer_confirmed": True,
                "attempt_count": len(attempts),
                "max_attempts": MAX_RECORDING_ATTEMPTS,
                "next_action": "classify_intent",
                "reason": "customer_confirmed_transcription",
                "total_time": round(time.perf_counter() - started, 4),
                "attempts": attempts,
            }

        # All attempts exhausted.
        # No unverified text reaches the classifier.

        print("\n" + messages["failed"])

        return {
            "version": VERSION,
            "accepted": False,
            "text": "",
            "language": language,
            "customer_confirmed": False,
            "attempt_count": len(attempts),
            "max_attempts": MAX_RECORDING_ATTEMPTS,
            "next_action": "request_text_input",
            "reason": "maximum_attempts_exhausted",
            "total_time": round(time.perf_counter() - started, 4),
            "attempts": attempts,
        }


def save_report(result):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = REPORT_DIR / "controlled_recording_report.json"

    with path.open("w", encoding="utf-8") as file:
        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        )

    return path


def main():

    print("=" * 65)
    print("FINVOICE AI - CONTROLLED RECORDING V1.0")
    print("=" * 65)

    language = input("Language (auto/en/hi/bn): ").strip().lower()

    if language == "auto":
        language = None

    elif language not in ("en", "hi", "bn"):
        raise ValueError("Invalid language selection")

    controller = ControlledRecorder()

    result = controller.capture(language)

    print("\n" + "=" * 65)
    print("FINAL RECORDING RESULT")
    print("=" * 65)

    for key, value in result.items():
        if key != "attempts":
            print(f"{key}: {value}")

    path = save_report(result)

    print(f"\nReport saved: {path}")


if __name__ == "__main__":
    main()
