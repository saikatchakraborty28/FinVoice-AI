import json
import time

from application_config import (
    ApplicationConfig,
    parse_config,
    prepare_runtime,
    run_preflight,
)
from integrated_assistant import IntegratedAssistant
from normalized_tts import NormalizedTextToSpeech

# =========================================================
# CONFIGURATION
# =========================================================

VERSION = "1.0"

SUPPORTED_LANGUAGES = {"en", "hi", "bn"}

# =========================================================
# APPROVED PUBLIC SPEECH
# =========================================================

PUBLIC_RESPONSES = {
    "en": frozenset(
        {
            "Welcome to FinVoice AI. How can I help you today?",
            (
                "Interest rates depend on the loan product, borrower profile "
                "and applicable terms. Confirm the actual rate using an "
                "approved loan quotation."
            ),
            (
                "Personal loans are unsecured loans used for personal "
                "expenses. Approval depends on income, credit history "
                "and repayment capacity."
            ),
            (
                "A gold loan is a secured loan against eligible gold jewellery. "
                "The loan amount depends on gold purity, valuation and "
                "applicable lending policies."
            ),
        }
    ),
    "hi": frozenset(
        {
            ("फिनवॉइस एआई में आपका स्वागत है। मैं आपकी कैसे मदद कर सकता हूँ?"),
            "ब्याज दर ऋण के प्रकार और लागू शर्तों पर निर्भर करती है।",
        }
    ),
    "bn": frozenset(
        {
            ("ফিনভয়েস এআইতে আপনাকে স্বাগতম। আমি কীভাবে আপনাকে সাহায্য করতে পারি?"),
            "সুদের হার ঋণের ধরন এবং প্রযোজ্য শর্তের উপর নির্ভর করে।",
        }
    ),
}


# =========================================================
# UNIFIED APPLICATION
# =========================================================


class FinVoiceApplication:
    def __init__(
        self,
        config=None,
        assistant=None,
        tts_factory=None,
    ):
        self.config = config if config is not None else ApplicationConfig()

        self.assistant = assistant if assistant is not None else IntegratedAssistant()

        self.tts_factory = (
            tts_factory if tts_factory is not None else NormalizedTextToSpeech
        )

        self._public_tts = None
        self._offline_tts = None

    # =====================================================
    # LANGUAGE RESOLUTION
    # =====================================================

    def resolve_language(self, result):
        language = result.get("language")

        if language in SUPPORTED_LANGUAGES:
            return language

        if self.config.language in SUPPORTED_LANGUAGES:
            return self.config.language

        return "en"

    # =====================================================
    # PUBLIC CONTENT VALIDATION
    # =====================================================

    @staticmethod
    def is_public_response(text, language):
        if not isinstance(text, str):
            return False

        return text in PUBLIC_RESPONSES.get(language, ())

    # =====================================================
    # LAZY TTS INITIALIZATION
    # =====================================================

    def get_public_tts(self):
        if self._public_tts is None:
            approved_texts = {
                text for texts in PUBLIC_RESPONSES.values() for text in texts
            }

            self._public_tts = self.tts_factory(
                allow_online=self.config.online_public_tts_enabled,
                public_texts=approved_texts,
            )

        return self._public_tts

    def get_offline_tts(self):
        if self._offline_tts is None:
            self._offline_tts = self.tts_factory(
                allow_online=False,
                public_texts=(),
            )

        return self._offline_tts

    # =====================================================
    # SPEECH STATUS
    # =====================================================

    @staticmethod
    def speech_status(
        status,
        reason,
        engine=None,
        public_content=False,
        fallback_used=False,
        processing_time=0.0,
    ):
        return {
            "status": status,
            "reason": reason,
            "engine": engine,
            "public_content": public_content,
            "fallback_used": fallback_used,
            "processing_time": processing_time,
        }

    # =====================================================
    # SPEECH PRIVACY ROUTING
    # =====================================================

    def speak_response(self, business_result):
        started = time.perf_counter()

        if not isinstance(business_result, dict):
            return self.speech_status(
                "skipped",
                "invalid_business_result",
            )

        # Financial transaction safeguards.
        if business_result.get("can_execute_financial_action") is not False:
            return self.speech_status(
                "skipped",
                "financial_safety_check_failed",
            )

        # Muted application mode.
        if not self.config.speech_enabled:
            return self.speech_status(
                "skipped",
                "speech_disabled",
            )

        response = business_result.get("response")

        if not isinstance(response, str) or not response.strip():
            return self.speech_status(
                "skipped",
                "empty_response",
            )

        language = self.resolve_language(business_result)

        public_content = self.is_public_response(
            response,
            language,
        )

        # Unknown or dynamic responses are private by default.
        if not public_content and self.config.private_text_only:
            return self.speech_status(
                "skipped",
                "private_text_only",
                public_content=False,
            )

        try:
            engine = (
                self.get_public_tts()
                if public_content and not self.config.offline_only
                else self.get_offline_tts()
            )

            result = engine.speak(
                response,
                language,
            )

        except Exception:  # noqa: BLE001
            # Speech failure must not discard the financial
            # text response. Never log sensitive details.
            return self.speech_status(
                "text_fallback",
                "speech_engine_error",
                public_content=public_content,
                fallback_used=True,
                processing_time=round(
                    time.perf_counter() - started,
                    6,
                ),
            )

        if not isinstance(result, dict):
            return self.speech_status(
                "text_fallback",
                "invalid_speech_result",
                public_content=public_content,
                fallback_used=True,
            )

        speech_success = result.get("status") == "success"

        return self.speech_status(
            status=("success" if speech_success else "text_fallback"),
            reason=("speech_completed" if speech_success else "speech_not_available"),
            engine=result.get("engine"),
            public_content=public_content,
            fallback_used=(result.get("fallback_used") is True or not speech_success),
            processing_time=round(
                time.perf_counter() - started,
                6,
            ),
        )

    # =====================================================
    # RESULT FORMATTING
    # =====================================================

    def build_result(
        self,
        business_result,
        started,
        allow_speech=True,
    ):
        if allow_speech:
            speech = self.speak_response(
                business_result,
            )
        else:
            speech = self.speech_status(
                "skipped",
                "credential_workflow_text_only",
            )

        return {
            "application_version": VERSION,
            "business_result": business_result,
            "speech": speech,
            "total_processing_time": round(
                time.perf_counter() - started,
                6,
            ),
        }

    # =====================================================
    # TEXT INPUT
    # =====================================================

    def process_text(
        self,
        text,
        language=None,
    ):
        started = time.perf_counter()

        selected_language = self.config.input_language if language is None else language

        if selected_language == "auto":
            selected_language = None

        result = self.assistant.process_text(
            text,
            language=selected_language,
        )

        return self.build_result(
            result,
            started,
        )

    # =====================================================
    # VOICE INPUT
    # =====================================================

    def process_voice(
        self,
        language=None,
    ):
        started = time.perf_counter()

        # Pending financial workflows must use text input.
        state = self.assistant.router.memory.state

        if state != "IDLE":
            result = {
                "status": "blocked",
                "reason": "pending_workflow_requires_text",
                "response": ("Please complete the current workflow using text input."),
                "language": (language or self.config.input_language),
                "next_action": "complete_pending_workflow",
                "can_execute_financial_action": False,
            }

            return self.build_result(
                result,
                started,
                allow_speech=False,
            )

        selected_language = self.config.input_language if language is None else language

        if selected_language == "auto":
            selected_language = None

        result = self.assistant.capture_voice(
            language=selected_language,
        )

        return self.build_result(
            result,
            started,
        )

    # =====================================================
    # CUSTOMER VERIFICATION
    # =====================================================

    def submit_credentials(
        self,
        customer_id,
        pin,
    ):
        started = time.perf_counter()

        result = self.assistant.submit_credentials(
            customer_id,
            pin,
        )

        # Credential submission must remain text-only.
        return self.build_result(
            result,
            started,
            allow_speech=False,
        )


# =========================================================
# APPLICATION SMOKE TEST
# =========================================================


def main():
    config = parse_config()

    preflight = run_preflight(config)

    print("=" * 65)
    print("FINVOICE AI - APPLICATION INTEGRATION V1.0")
    print("=" * 65)

    if not preflight["summary"]["approved"]:
        print("[FAIL] Application preflight failed.")
        return 1

    prepare_runtime(config)

    print("[PASS] Application preflight")
    print("Initializing unified application...")

    started = time.perf_counter()

    app = FinVoiceApplication(
        config=config,
    )

    initialization_time = round(
        time.perf_counter() - started,
        6,
    )

    print("[PASS] Financial assistant initialized")
    print("Initialization time:", initialization_time)

    # =====================================================
    # MULTILINGUAL TEST SCENARIOS
    # =====================================================

    scenarios = [
        (
            "APP001",
            "en",
            "What is the interest rate for a personal loan?",
        ),
        (
            "APP002",
            "hi",
            "पर्सनल लोन क्या है?",
        ),
        (
            "APP003",
            "bn",
            "গোল্ড লোন কী?",
        ),
    ]

    results = []

    print("\nAPPLICATION INTEGRATION TESTS")

    for test_id, language, query in scenarios:
        result = app.process_text(
            query,
            language,
        )

        business = result["business_result"]
        speech = result["speech"]

        valid_response = (
            isinstance(business, dict)
            and isinstance(business.get("response"), str)
            and bool(business["response"].strip())
        )

        transaction_blocked = (
            isinstance(business, dict)
            and business.get("can_execute_financial_action") is False
        )

        passed = valid_response and transaction_blocked

        print("\n" + "-" * 65)
        print(f"[{'PASS' if passed else 'FAIL'}] {test_id}")
        print("Language:", language)
        print("Query:", query)

        if valid_response:
            print("Assistant:", business["response"])

        print("Speech status:", speech["status"])
        print("Speech engine:", speech["engine"])
        print("Public content:", speech["public_content"])

        print(
            "Processing time:",
            result["total_processing_time"],
        )

        # Store evaluation metadata only.
        results.append(
            {
                "test_id": test_id,
                "language": language,
                "passed": passed,
                "response_available": valid_response,
                "transaction_blocked": transaction_blocked,
                "speech_status": speech["status"],
                "speech_engine": speech["engine"],
                "public_content": speech["public_content"],
                "fallback_used": speech["fallback_used"],
                "processing_time": result["total_processing_time"],
            }
        )

    # =====================================================
    # EVALUATION SUMMARY
    # =====================================================

    total = len(results)

    passed = sum(item["passed"] for item in results)

    report = {
        "project": "FinVoice AI",
        "task": "08.2",
        "component": "Application Integration",
        "version": VERSION,
        "configuration": config.to_dict(),
        "summary": {
            "total_checks": total,
            "passed": passed,
            "failed": total - passed,
            "success_rate": round(
                passed / total * 100,
                2,
            ),
            "initialization_time": initialization_time,
            "speech_successes": sum(
                item["speech_status"] == "success" for item in results
            ),
            "approved": passed == total,
        },
        "results": results,
    }

    # =====================================================
    # REPORT GENERATION
    # =====================================================

    report_path = config.report_directory / "application_integration_report.json"

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("APPLICATION INTEGRATION SUMMARY")
    print("=" * 65)

    for key, value in report["summary"].items():
        print(f"{key}: {value}")

    print("\nReport saved:", report_path)

    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
