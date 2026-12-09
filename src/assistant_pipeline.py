import json
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from input_pipeline import InputPipeline
from response_generator import ResponseGenerator

VERSION = "1.0"
ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "assistant"
SUPPORTED_LANGUAGES = {"en", "hi", "bn"}
SUPPORTED_MODES = {"voice", "text"}
MAX_SESSION_TURNS = 100
PERMISSIONS = {
    "can_access_customer_data": False,
    "can_modify_database": False,
    "can_execute_financial_action": False,
}
ALLOWED_RESPONSE_ACTIONS = {
    "continue_session",
    "request_clarification",
    "request_verification",
    "request_confirmation",
    "reject_out_of_scope",
    "offer_human_handoff",
    "end_session",
}
FALLBACK_MESSAGES = {
    "en": ("I could not process your request safely. Please try again."),
    "hi": ("मैं आपके अनुरोध को सुरक्षित रूप से पूरा नहीं कर पाया। कृपया दोबारा प्रयास करें।"),
    "bn": ("আমি আপনার অনুরোধটি নিরাপদভাবে সম্পন্ন করতে পারিনি। অনুগ্রহ করে আবার চেষ্টা করুন।"),
}


def utc_now():
    return datetime.now(UTC).isoformat()


class AssistantPipeline:
    def __init__(
        self,
        input_pipeline=None,
        response_generator=None,
    ):
        start = time.perf_counter()
        self.input_pipeline = (
            input_pipeline if input_pipeline is not None else InputPipeline()
        )
        self.response_generator = (
            response_generator
            if response_generator is not None
            else ResponseGenerator()
        )
        self.session_id = uuid4().hex
        self.session_started_at = utc_now()
        self.session_start_time = time.perf_counter()
        self.active = True
        self.turn_count = 0
        self.history = []
        self.initialization_time = time.perf_counter() - start

    def fallback_response(self, language="en"):
        if language not in SUPPORTED_LANGUAGES:
            language = "en"
        return {
            "response_version": VERSION,
            "language": language,
            "intent": None,
            "response": FALLBACK_MESSAGES[language],
            "next_action": "request_clarification",
            "status": "fallback",
            "grounded": False,
            "source_ids": [],
            "retrieval": None,
            "processing_time_seconds": 0.0,
            **PERMISSIONS,
        }

    def validate_response(self, response):
        if not isinstance(response, dict):
            return False
        if response.get("language") not in SUPPORTED_LANGUAGES:
            return False
        text = response.get("response")
        if not isinstance(text, str) or not text.strip():
            return False
        if response.get("next_action") not in ALLOWED_RESPONSE_ACTIONS:
            return False
        if not all(response.get(key) is False for key in PERMISSIONS):
            return False
        source_ids = response.get("source_ids")
        if not isinstance(source_ids, list):
            return False
        return not (response.get("grounded") is True and not source_ids)

    def process_turn(self, mode="text", language=None):
        if not self.active:
            raise RuntimeError("Session has already ended.")
        if self.turn_count >= MAX_SESSION_TURNS:
            self.active = False
            raise RuntimeError("Maximum session turns reached.")
        if mode not in SUPPORTED_MODES:
            raise ValueError("Unsupported input mode.")
        if language is not None and language not in SUPPORTED_LANGUAGES:
            raise ValueError("Unsupported language.")
        start = time.perf_counter()
        self.turn_count += 1
        pipeline_result = None
        response_result = None
        error = None
        pipeline_time = 0.0
        response_time = 0.0
        try:
            pipeline_start = time.perf_counter()
            pipeline_result = self.input_pipeline.run(
                mode=mode,
                language=language,
            )
            pipeline_time = time.perf_counter() - pipeline_start
            if not isinstance(pipeline_result, dict):
                raise TypeError("Invalid input pipeline result.")
            input_result = pipeline_result.get("input") or {}
            detected_language = input_result.get(
                "language",
                language or "en",
            )
            response_start = time.perf_counter()
            response_result = self.response_generator.generate(pipeline_result)
            response_time = time.perf_counter() - response_start
            if not self.validate_response(response_result):
                error = "invalid_response"
                response_result = self.fallback_response(detected_language)
        except (KeyboardInterrupt, EOFError):
            self.active = False
            response_result = {
                **self.fallback_response(language or "en"),
                "response": "Session ended.",
                "next_action": "end_session",
                "status": "completed",
            }
        except (
            TypeError,
            ValueError,
            RuntimeError,
            OSError,
            AttributeError,
            ImportError,
            KeyError,
        ) as exc:
            error = type(exc).__name__
            response_result = self.fallback_response(language or "en")
        action = response_result["next_action"]
        if action == "end_session":
            self.active = False
        if self.turn_count >= MAX_SESSION_TURNS:
            self.active = False
        pipeline_result = pipeline_result or {}
        input_result = pipeline_result.get("input") or {}
        classification = pipeline_result.get("classification") or {}
        if not isinstance(input_result, dict):
            input_result = {}
        if not isinstance(classification, dict):
            classification = {}
        result = {
            "assistant_version": VERSION,
            "session_id": self.session_id,
            "turn_id": self.turn_count,
            "timestamp": utc_now(),
            "input_mode": mode,
            "input_source": input_result.get("source"),
            "language": response_result["language"],
            "intent": response_result.get("intent"),
            "raw_intent": classification.get("raw_intent"),
            "confidence": classification.get("confidence"),
            "input_accepted": (input_result.get("accepted") is True),
            "classification_accepted": (classification.get("accepted") is True),
            "fallback_used": (
                input_result.get("fallback_used") is True
                or response_result.get("status") == "fallback"
            ),
            "response": response_result["response"],
            "response_status": response_result["status"],
            "grounded": response_result["grounded"],
            "source_ids": response_result["source_ids"],
            "next_action": action,
            "session_active": self.active,
            "error": error,
            "performance": {
                "input_pipeline_seconds": round(pipeline_time, 6),
                "response_generation_seconds": round(response_time, 6),
                "total_turn_seconds": round(time.perf_counter() - start, 6),
            },
            **PERMISSIONS,
        }
        # Store operational metadata only.
        # Do not persist customer queries or transcripts.
        self.history.append(
            {
                "turn_id": result["turn_id"],
                "language": result["language"],
                "intent": result["intent"],
                "input_mode": result["input_mode"],
                "response_status": result["response_status"],
                "grounded": result["grounded"],
                "source_ids": result["source_ids"],
                "next_action": result["next_action"],
                "fallback_used": result["fallback_used"],
                "error": result["error"],
                "performance": result["performance"],
            }
        )
        return result

    def end_session(self):
        self.active = False

    def get_session_summary(self):
        total = len(self.history)
        errors = sum(turn["error"] is not None for turn in self.history)
        grounded = sum(turn["grounded"] is True for turn in self.history)
        fallbacks = sum(turn["fallback_used"] is True for turn in self.history)
        average_time = (
            sum(turn["performance"]["total_turn_seconds"] for turn in self.history)
            / total
            if total
            else 0.0
        )
        language_distribution = {}
        for turn in self.history:
            language = turn["language"]
            language_distribution[language] = language_distribution.get(language, 0) + 1
        return {
            "project": "FinVoice AI",
            "assistant_version": VERSION,
            "session_id": self.session_id,
            "session_started_at": self.session_started_at,
            "session_active": self.active,
            "total_turns": total,
            "error_free_turns": total - errors,
            "runtime_errors": errors,
            "grounded_responses": grounded,
            "fallback_turns": fallbacks,
            "language_distribution": language_distribution,
            "initialization_time_seconds": round(self.initialization_time, 6),
            "average_turn_seconds": round(average_time, 6),
            "session_duration_seconds": round(
                time.perf_counter() - self.session_start_time,
                6,
            ),
            "history": self.history,
            **PERMISSIONS,
        }

    def save_session_report(self):
        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )
        report_path = REPORT_DIR / f"session_{self.session_id}.json"
        report_path.write_text(
            json.dumps(
                self.get_session_summary(),
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            ),
            encoding="utf-8",
        )
        return report_path


def print_response(result):
    print("\n" + "-" * 65)
    print("FINVOICE AI RESPONSE")
    print("-" * 65)
    print(f"\nAssistant: {result['response']}")
    print("\nRESPONSE METADATA")
    print(f"Turn: {result['turn_id']}")
    print(f"Language: {result['language']}")
    print(f"Intent: {result['intent']}")
    print(f"Confidence: {result['confidence']}")
    print(f"Grounded: {result['grounded']}")
    print(f"Sources: {result['source_ids']}")
    print(f"Next action: {result['next_action']}")
    print(f"Fallback: {result['fallback_used']}")
    print(f"Error: {result['error']}")
    print("\nPERFORMANCE")
    for key, value in result["performance"].items():
        print(f"{key}: {value:.6f}s")
    print("-" * 65)


def main():
    print("=" * 65)
    print("FINVOICE AI - ASSISTANT PIPELINE V1.0")
    print("=" * 65)
    print("Initializing assistant...")
    assistant = AssistantPipeline()
    print("[PASS] Assistant initialized")
    print(f"Initialization time: {assistant.initialization_time:.4f}s")
    print(f"Session ID: {assistant.session_id}")
    print("\nSUPPORTED LANGUAGES")
    print("en - English")
    print("hi - Hindi")
    print("bn - Bengali")
    print("auto - Automatic language detection")
    try:
        while assistant.active:
            print("\nINPUT MODE")
            print("1. Voice input")
            print("2. Text input")
            print("3. End session")
            choice = input("Select mode: ").strip()
            if choice == "3":
                assistant.end_session()
                break
            if choice not in {"1", "2"}:
                print("Invalid selection.")
                continue
            mode = "voice" if choice == "1" else "text"
            language = input("Language (en/hi/bn/auto): ").strip().lower()
            if language in {"", "auto"}:
                language = None
            elif language not in SUPPORTED_LANGUAGES:
                print("Unsupported language.")
                continue
            result = assistant.process_turn(
                mode=mode,
                language=language,
            )
            print_response(result)
    except (KeyboardInterrupt, EOFError):
        print("\nSession interrupted.")
    finally:
        assistant.end_session()
        summary = assistant.get_session_summary()
        report_path = assistant.save_session_report()
        print("\n" + "=" * 65)
        print("FINAL ASSISTANT SESSION SUMMARY")
        print("=" * 65)
        for key, value in summary.items():
            if key != "history":
                print(f"{key}: {value}")
        print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    main()
