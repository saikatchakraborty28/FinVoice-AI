import json
import time
import unicodedata
from collections.abc import Callable

VERSION = "1.0"

MAX_INPUT_LENGTH = 1000
MAX_TEXT_ATTEMPTS = 3

SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
}

EXIT_COMMANDS = {
    "/exit",
    "/quit",
}

MESSAGES = {
    "en": {
        "prompt": "Enter your financial query: ",
        "invalid": "Invalid input. Please try again.",
        "fallback": "Voice input failed. Please type your query.",
    },
    "hi": {
        "prompt": "अपना वित्तीय प्रश्न लिखें: ",
        "invalid": "अमान्य इनपुट। कृपया पुनः प्रयास करें।",
        "fallback": "कृपया अपना प्रश्न लिखें।",
    },
    "bn": {
        "prompt": "আপনার আর্থিক প্রশ্ন লিখুন: ",
        "invalid": "অবৈধ ইনপুট। আবার চেষ্টা করুন।",
        "fallback": "অনুগ্রহ করে আপনার প্রশ্ন লিখুন।",
    },
}


def normalize_text(text):

    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text)

    return " ".join(text.split())


def detect_language(text):

    hindi_count = 0
    bengali_count = 0
    english_count = 0

    for character in text:
        if not character.isalpha():
            continue

        name = unicodedata.name(character, "")

        if "DEVANAGARI" in name:
            hindi_count += 1

        elif "BENGALI" in name:
            bengali_count += 1

        elif "LATIN" in name:
            english_count += 1

    counts = {
        "en": english_count,
        "hi": hindi_count,
        "bn": bengali_count,
    }

    if max(counts.values()) == 0:
        return None

    return max(counts, key=counts.get)


def validate_text(text):

    if not isinstance(text, str):
        return {
            "valid": False,
            "text": "",
            "reason": "invalid_input_type",
        }

    if len(text) > MAX_INPUT_LENGTH:
        return {
            "valid": False,
            "text": "",
            "reason": "input_too_long",
        }

    normalized = normalize_text(text)

    if not normalized:
        return {
            "valid": False,
            "text": "",
            "reason": "empty_input",
        }

    if len(normalized) > MAX_INPUT_LENGTH:
        return {
            "valid": False,
            "text": "",
            "reason": "input_too_long",
        }

    if "\ufffd" in normalized:
        return {
            "valid": False,
            "text": "",
            "reason": "corrupted_unicode",
        }

    if any(unicodedata.category(c) == "Cc" for c in normalized):
        return {
            "valid": False,
            "text": "",
            "reason": "invalid_control_character",
        }

    if not any(c.isalpha() for c in normalized):
        return {
            "valid": False,
            "text": "",
            "reason": "no_valid_letters",
        }

    if detect_language(normalized) is None:
        return {
            "valid": False,
            "text": "",
            "reason": "unsupported_script",
        }

    return {
        "valid": True,
        "text": normalized,
        "reason": "validation_passed",
    }


class InputHandler:
    def __init__(
        self,
        recorder=None,
        input_fn: Callable = input,
        output_fn: Callable = print,
    ):

        self.recorder = recorder
        self.input_fn = input_fn
        self.output_fn = output_fn

    def get_recorder(self):

        # Lazy loading avoids loading Whisper
        # when the customer chooses text mode.

        if self.recorder is None:
            from controlled_recording import (
                ControlledRecorder,
            )

            self.recorder = ControlledRecorder()

        return self.recorder

    @staticmethod
    def build_result(
        *,
        accepted=False,
        text="",
        language=None,
        source=None,
        requested_mode=None,
        customer_confirmed=False,
        fallback_used=False,
        reason="",
        next_action="request_clarification",
        attempts=0,
        processing_time=0.0,
    ):

        return {
            "version": VERSION,
            "accepted": accepted,
            "text": text if accepted else "",
            "language": language,
            "language_name": SUPPORTED_LANGUAGES.get(language),
            "source": source,
            "requested_mode": requested_mode,
            "customer_confirmed": customer_confirmed,
            "fallback_used": fallback_used,
            "reason": reason,
            "next_action": next_action,
            "attempts": attempts,
            "processing_time": round(processing_time, 4),
            "can_access_customer_data": False,
            "can_modify_database": False,
            "can_execute_financial_action": False,
        }

    def capture_text(
        self,
        language=None,
        fallback_used=False,
        requested_mode="text",
    ):

        if language is not None and language not in SUPPORTED_LANGUAGES:
            raise ValueError("Unsupported language.")

        start = time.perf_counter()

        messages = MESSAGES.get(language, MESSAGES["en"])

        for attempt in range(1, MAX_TEXT_ATTEMPTS + 1):
            try:
                raw_text = self.input_fn(messages["prompt"])

            except (EOFError, KeyboardInterrupt):
                return self.build_result(
                    source="text",
                    requested_mode=requested_mode,
                    fallback_used=fallback_used,
                    reason="input_cancelled",
                    next_action="end_session",
                    attempts=attempt,
                    processing_time=(time.perf_counter() - start),
                )

            if (
                isinstance(raw_text, str)
                and raw_text.strip().casefold() in EXIT_COMMANDS
            ):
                return self.build_result(
                    source="text",
                    requested_mode=requested_mode,
                    fallback_used=fallback_used,
                    reason="customer_requested_exit",
                    next_action="end_session",
                    attempts=attempt,
                    processing_time=(time.perf_counter() - start),
                )

            validation = validate_text(raw_text)

            if not validation["valid"]:
                self.output_fn(messages["invalid"])

                self.output_fn(f"Reason: {validation['reason']}")

                continue

            text = validation["text"]

            selected_language = language or detect_language(text)

            return self.build_result(
                accepted=True,
                text=text,
                language=selected_language,
                source="text",
                requested_mode=requested_mode,
                customer_confirmed=True,
                fallback_used=fallback_used,
                reason="typed_input_accepted",
                next_action="classify_intent",
                attempts=attempt,
                processing_time=(time.perf_counter() - start),
            )

        return self.build_result(
            source="text",
            requested_mode=requested_mode,
            fallback_used=fallback_used,
            reason="maximum_text_attempts_exhausted",
            next_action="request_clarification",
            attempts=MAX_TEXT_ATTEMPTS,
            processing_time=(time.perf_counter() - start),
        )

    def capture_voice(self, language=None):

        if language is not None and language not in SUPPORTED_LANGUAGES:
            raise ValueError("Unsupported language.")

        start = time.perf_counter()

        voice_failure_reason = None
        voice_attempts = 0

        try:
            recorder = self.get_recorder()

            result = recorder.capture(language=language)

            voice_attempts = result.get("attempt_count", 0)

            validation = validate_text(result.get("text", ""))

            detected_language = result.get("language")

            if (
                result.get("accepted") is True
                and result.get("customer_confirmed") is True
                and validation["valid"]
                and detected_language in SUPPORTED_LANGUAGES
                and (language is None or detected_language == language)
            ):
                return self.build_result(
                    accepted=True,
                    text=validation["text"],
                    language=detected_language,
                    source="voice",
                    requested_mode="voice",
                    customer_confirmed=True,
                    reason="confirmed_voice_input",
                    next_action="classify_intent",
                    attempts=voice_attempts,
                    processing_time=(time.perf_counter() - start),
                )

            voice_failure_reason = (
                "voice_input_not_confirmed_or_invalid"
                if result.get("accepted") is True
                else result.get("reason", "voice_input_rejected")
            )

        except (KeyboardInterrupt, EOFError):
            return self.build_result(
                source="voice",
                requested_mode="voice",
                reason="voice_input_cancelled",
                next_action="end_session",
                processing_time=(time.perf_counter() - start),
            )

        except (
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
        ) as error:
            voice_failure_reason = f"voice_error:{type(error).__name__}"

        messages = MESSAGES.get(language, MESSAGES["en"])

        self.output_fn(messages["fallback"])

        fallback_result = self.capture_text(
            language=language,
            fallback_used=True,
            requested_mode="voice",
        )

        fallback_result["voice_failure_reason"] = voice_failure_reason

        fallback_result["voice_attempts"] = voice_attempts

        fallback_result["processing_time"] = round(time.perf_counter() - start, 4)

        return fallback_result

    def capture(self, mode="text", language=None):

        if not isinstance(mode, str):
            raise TypeError("Invalid input mode.")

        mode = mode.strip().lower()

        if language is not None and language not in SUPPORTED_LANGUAGES:
            raise ValueError("Unsupported language.")

        if mode == "text":
            return self.capture_text(language)

        if mode == "voice":
            return self.capture_voice(language)

        if mode == "exit":
            return self.build_result(
                requested_mode="exit",
                reason="customer_requested_exit",
                next_action="end_session",
            )

        raise ValueError("Invalid mode. Use voice, text or exit.")


def main():

    print("=" * 65)
    print("FINVOICE AI - UNIFIED INPUT HANDLER V1.0")
    print("=" * 65)

    print("1. Voice input")
    print("2. Text input")
    print("3. Exit")

    try:
        choice = input("\nSelect input mode: ").strip()

        modes = {
            "1": "voice",
            "2": "text",
            "3": "exit",
        }

        if choice not in modes:
            print("Invalid input mode.")
            return

        mode = modes[choice]

        language = None

        if mode != "exit":
            language = input("Language (auto/en/hi/bn): ").strip().lower()

            if language in ("", "auto"):
                language = None

        handler = InputHandler()

        result = handler.capture(
            mode=mode,
            language=language,
        )

    except (KeyboardInterrupt, EOFError):
        print("\nSession ended.")
        return

    except ValueError as error:
        print(f"Input error: {error}")
        return

    print("\n" + "=" * 65)
    print("UNIFIED INPUT RESULT")
    print("=" * 65)

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
