import json
import time

from application_config import (
    ApplicationConfig,
    parse_config,
    prepare_runtime,
    run_preflight,
)
from finvoice_application import (
    PUBLIC_RESPONSES,
    FinVoiceApplication,
)

# =========================================================
# CONFIGURATION
# =========================================================

VERSION = "1.1"

LANGUAGES = {"en", "hi", "bn"}
LANGUAGE_OPTIONS = LANGUAGES | {"auto"}

# =========================================================
# MULTILINGUAL CONVERSATION MESSAGES
# =========================================================

MESSAGES = {
    "en": {
        "welcome": ("Welcome to FinVoice AI. How can I help you today?"),
        "language_changed": "English language selected.",
        "auto_enabled": ("Automatic language detection is enabled."),
        "goodbye": ("Thank you for using FinVoice AI. Have a wonderful day."),
        "invalid_language": ("Please select English, Hindi or Bengali."),
        "pending_workflow": (
            "Please complete or cancel your current request "
            "before changing the language."
        ),
        "session_ended": ("This conversation has already ended."),
    },
    "hi": {
        "welcome": ("फिनवॉइस एआई में आपका स्वागत है। मैं आपकी कैसे मदद कर सकता हूँ?"),
        "language_changed": "हिंदी भाषा चुनी गई है।",
        "auto_enabled": ("स्वचालित भाषा पहचान चालू है।"),
        "goodbye": ("फिनवॉइस एआई का उपयोग करने के लिए धन्यवाद। आपका दिन शुभ हो।"),
        "invalid_language": ("कृपया अंग्रेजी, हिंदी या बंगाली चुनें।"),
        "pending_workflow": ("भाषा बदलने से पहले अपना वर्तमान अनुरोध पूरा करें या रद्द करें।"),
        "session_ended": ("यह बातचीत समाप्त हो चुकी है।"),
    },
    "bn": {
        "welcome": ("ফিনভয়েস এআইতে আপনাকে স্বাগতম। আমি কীভাবে আপনাকে সাহায্য করতে পারি?"),
        "language_changed": ("বাংলা ভাষা নির্বাচন করা হয়েছে।"),
        "auto_enabled": ("স্বয়ংক্রিয় ভাষা শনাক্তকরণ চালু হয়েছে।"),
        "goodbye": ("ফিনভয়েস এআই ব্যবহার করার জন্য ধন্যবাদ। আপনার দিন শুভ হোক।"),
        "invalid_language": ("অনুগ্রহ করে ইংরেজি, হিন্দি অথবা বাংলা নির্বাচন করুন।"),
        "pending_workflow": (
            "ভাষা পরিবর্তনের আগে আপনার বর্তমান অনুরোধ সম্পূর্ণ করুন অথবা বাতিল করুন।"
        ),
        "session_ended": ("এই কথোপকথনটি ইতিমধ্যে শেষ হয়েছে।"),
    },
}

# =========================================================
# APPROVED PUBLIC KNOWLEDGE BASE SUMMARIES
# =========================================================

PUBLIC_KB_SUMMARIES = {
    "KB001": {
        "en": (
            "Personal loans are unsecured loans used for personal "
            "expenses. Approval depends on income, credit history "
            "and repayment capacity."
        ),
        "hi": (
            "पर्सनल लोन व्यक्तिगत खर्चों के लिए लिया जाने वाला "
            "बिना गारंटी का ऋण है। ऋण की मंजूरी आय, "
            "क्रेडिट इतिहास और चुकाने की क्षमता पर निर्भर करती है।"
        ),
        "bn": (
            "ব্যক্তিগত ঋণ ব্যক্তিগত খরচের জন্য নেওয়া "
            "জামানতবিহীন ঋণ। ঋণের অনুমোদন আয়, "
            "ঋণের ইতিহাস এবং পরিশোধের ক্ষমতার উপর নির্ভর করে।"
        ),
    },
    "KB002": {
        "en": (
            "A gold loan is a secured loan against eligible gold jewellery. "
            "The loan amount depends on gold purity, valuation and "
            "applicable lending policies."
        ),
        "hi": (
            "गोल्ड लोन पात्र सोने के आभूषणों को गिरवी रखकर "
            "लिया जाने वाला ऋण है। ऋण की राशि सोने की शुद्धता, "
            "मूल्यांकन और लागू ऋण नीतियों पर निर्भर करती है।"
        ),
        "bn": (
            "গোল্ড লোন হলো যোগ্য সোনার গয়না জামানত রেখে "
            "নেওয়া ঋণ। ঋণের পরিমাণ সোনার বিশুদ্ধতা, "
            "মূল্যায়ন এবং প্রযোজ্য ঋণনীতির উপর নির্ভর করে।"
        ),
    },
    "KB004": {
        "en": (
            "Interest rates depend on the loan product, borrower profile "
            "and applicable terms. Confirm the actual rate using an "
            "approved loan quotation."
        ),
        "hi": (
            "ब्याज दर ऋण के प्रकार, उधारकर्ता की प्रोफाइल "
            "और लागू शर्तों पर निर्भर करती है। वास्तविक ब्याज "
            "दर की पुष्टि स्वीकृत ऋण प्रस्ताव से करें।"
        ),
        "bn": (
            "সুদের হার ঋণের ধরন, ঋণগ্রহীতার প্রোফাইল এবং "
            "প্রযোজ্য শর্তের উপর নির্ভর করে। প্রকৃত সুদের হার "
            "অনুমোদিত ঋণ প্রস্তাব থেকে নিশ্চিত করুন।"
        ),
    },
}

# =========================================================
# APPROVED PUBLIC CONFIRMATION RESPONSES
# =========================================================
# Exact reviewed responses from the actual business assistant.
# Confirmation and financial safety messages are preserved.
# Never insert customer-specific or arbitrary dynamic text.

PUBLIC_CONFIRMATION_RESPONSES = {
    "en": frozenset(),
    "hi": frozenset(
        {
            (
                "व्यक्तिगत ऋण निजी खर्चों के लिए दिया जाने वाला "
                "बिना जमानत का ऋण है। इसकी स्वीकृति आय, "
                "क्रेडिट इतिहास और पुनर्भुगतान क्षमता पर निर्भर "
                "करती है। कृपया पुष्टि करें कि आप आगे बढ़ना "
                "चाहते हैं या नहीं। अभी कोई वित्तीय कार्रवाई "
                "नहीं की गई है।"
            ),
        }
    ),
    "bn": frozenset(
        {
            (
                "গোল্ড লোন হলো যোগ্য সোনার গয়না জামানত রেখে "
                "নেওয়া ঋণ। ঋণের পরিমাণ সোনার বিশুদ্ধতা, "
                "মূল্যায়ন এবং প্রযোজ্য ঋণ নীতির উপর নির্ভর "
                "করে। অনুগ্রহ করে নিশ্চিত করুন আপনি এগিয়ে "
                "যেতে চান কি না। এখনও কোনো আর্থিক কার্যক্রম "
                "সম্পন্ন করা হয়নি।"
            ),
        }
    ),
}

# =========================================================
# EXACT PUBLIC SPEECH ALLOWLIST
# =========================================================

APPROVED_SPEECH = {
    language: frozenset(
        set(PUBLIC_RESPONSES[language])
        | set(MESSAGES[language].values())
        | set(PUBLIC_CONFIRMATION_RESPONSES[language])
        | {content[language] for content in PUBLIC_KB_SUMMARIES.values()}
    )
    for language in LANGUAGES
}


# =========================================================
# MULTILINGUAL CONVERSATION MANAGER
# =========================================================


class ConversationManager(FinVoiceApplication):
    def __init__(
        self,
        config=None,
        assistant=None,
        tts_factory=None,
    ):
        super().__init__(
            config=(config if config is not None else ApplicationConfig()),
            assistant=assistant,
            tts_factory=tts_factory,
        )

        self.preferred_language = self.config.language

        self.last_language = (
            self.preferred_language if self.preferred_language in LANGUAGES else "en"
        )

        self.session_active = True

    # =====================================================
    # LANGUAGE MANAGEMENT
    # =====================================================

    def resolve_language(self, result):
        language = result.get("language")

        if isinstance(language, str) and language in LANGUAGES:
            return language

        return self.last_language

    def effective_language(self, language=None):
        if isinstance(language, str) and language in LANGUAGE_OPTIONS:
            return language

        if self.preferred_language != "auto":
            return self.preferred_language

        if self.assistant.router.memory.state != "IDLE":
            return self.last_language

        return "auto"

    def remember_result(self, result):
        business = result.get("business_result")

        if not isinstance(business, dict):
            return result

        language = business.get("language")

        if isinstance(language, str) and language in LANGUAGES:
            self.last_language = language

        if business.get("session_active") is False:
            self.session_active = False

        result["conversation"] = {
            "version": VERSION,
            "preferred_language": self.preferred_language,
            "last_language": self.last_language,
            "session_active": self.session_active,
        }

        return result

    # =====================================================
    # EXACT PUBLIC CONTENT VALIDATION
    # =====================================================

    @staticmethod
    def is_public_response(text, language):
        if not isinstance(text, str):
            return False

        return text in APPROVED_SPEECH.get(language, ())

    # =====================================================
    # PUBLIC TTS INITIALIZATION
    # =====================================================

    def get_public_tts(self):
        if self._public_tts is None:
            approved_texts = {
                text for texts in APPROVED_SPEECH.values() for text in texts
            }

            self._public_tts = self.tts_factory(
                allow_online=self.config.online_public_tts_enabled,
                public_texts=approved_texts,
            )

        return self._public_tts

    # =====================================================
    # PUBLIC KNOWLEDGE SUMMARY
    # =====================================================

    def get_public_summary(self, business):
        if not isinstance(business, dict):
            return None

        # Actual public knowledge responses use "generated".
        # Confirmation workflows must not be summarized.
        if (
            business.get("status") != "generated"
            or business.get("next_action") != "continue_session"
            or business.get("authorized") is not False
            or business.get("database_modified") is not False
            or business.get("can_execute_financial_action") is not False
        ):
            return None

        if business.get("session_active") is not True:
            return None

        response = business.get("response")

        if not isinstance(response, str) or not response.strip():
            return None

        source_ids = business.get("source_ids")

        if not isinstance(source_ids, list) or len(source_ids) != 1:
            return None

        source_id = source_ids[0]

        if not isinstance(source_id, str):
            return None

        if source_id not in PUBLIC_KB_SUMMARIES:
            return None

        language = self.resolve_language(business)

        return PUBLIC_KB_SUMMARIES[source_id][language]

    # =====================================================
    # MULTILINGUAL SPEECH PRIVACY ROUTING
    # =====================================================

    def speak_response(self, business_result):
        if not isinstance(business_result, dict):
            return super().speak_response(business_result)

        language = self.resolve_language(business_result)
        response = business_result.get("response")

        # Exact reviewed responses retain the original
        # wording, including any confirmation request.
        if self.is_public_response(response, language):
            speech_payload = {
                **business_result,
                "language": language,
            }

            speech = super().speak_response(speech_payload)

            speech["speech_content_type"] = "approved_public"

            return speech

        # Only ordinary public responses may be summarized.
        summary = self.get_public_summary(business_result)

        if summary is not None:
            speech_payload = {
                **business_result,
                "response": summary,
                "language": language,
            }

            speech = super().speak_response(speech_payload)

            speech["speech_content_type"] = "approved_public_summary"

            return speech

        # Unknown or private content is never automatically
        # added to the online speech allowlist.
        speech_payload = {
            **business_result,
            "language": language,
        }

        speech = super().speak_response(speech_payload)

        speech["speech_content_type"] = "private_or_unapproved"

        return speech

    # =====================================================
    # LOCAL CONVERSATION MESSAGES
    # =====================================================

    def local_message(
        self,
        key,
        status="success",
    ):
        started = time.perf_counter()
        language = self.last_language

        business = {
            "status": status,
            "reason": key,
            "language": language,
            "response": MESSAGES[language][key],
            "next_action": (
                "continue_session" if self.session_active else "end_session"
            ),
            "source_ids": [],
            "authorized": False,
            "database_modified": False,
            "can_execute_financial_action": False,
            "session_active": self.session_active,
        }

        result = self.build_result(
            business,
            started,
            allow_speech=self.session_active,
        )

        return self.remember_result(result)

    # =====================================================
    # WELCOME MESSAGE
    # =====================================================

    def welcome(self):
        if not self.session_active:
            return self.local_message(
                "session_ended",
                status="blocked",
            )

        return self.local_message("welcome")

    # =====================================================
    # LANGUAGE SWITCHING
    # =====================================================

    def change_language(self, language):
        if not self.session_active:
            return self.local_message(
                "session_ended",
                status="blocked",
            )

        if self.assistant.router.memory.state != "IDLE":
            return self.local_message(
                "pending_workflow",
                status="blocked",
            )

        if not isinstance(language, str) or language not in LANGUAGE_OPTIONS:
            return self.local_message(
                "invalid_language",
                status="blocked",
            )

        self.preferred_language = language

        if language == "auto":
            return self.local_message("auto_enabled")

        self.last_language = language

        return self.local_message("language_changed")

    # =====================================================
    # TEXT CONVERSATION
    # =====================================================

    def process_text(self, text, language=None):
        if not self.session_active:
            return self.local_message(
                "session_ended",
                status="blocked",
            )

        if isinstance(text, str):
            parts = text.strip().lower().split()

            if parts and parts[0] == "/lang":
                selected = parts[1] if len(parts) == 2 else ""
                return self.change_language(selected)

            if text.strip().lower() == "/exit":
                return self.close_conversation(language)

        selected = self.effective_language(language)

        result = super().process_text(
            text,
            language=selected,
        )

        return self.remember_result(result)

    # =====================================================
    # VOICE CONVERSATION
    # =====================================================

    def process_voice(self, language=None):
        if not self.session_active:
            return self.local_message(
                "session_ended",
                status="blocked",
            )

        selected = self.effective_language(language)

        result = super().process_voice(
            language=selected,
        )

        return self.remember_result(result)

    # =====================================================
    # CUSTOMER VERIFICATION
    # =====================================================

    def submit_credentials(self, customer_id, pin):
        if not self.session_active:
            return self.local_message(
                "session_ended",
                status="blocked",
            )

        result = super().submit_credentials(
            customer_id,
            pin,
        )

        return self.remember_result(result)

    # =====================================================
    # CONVERSATION TERMINATION
    # =====================================================

    def close_conversation(self, language=None):
        started = time.perf_counter()

        if not self.session_active:
            return self.local_message(
                "session_ended",
                status="blocked",
            )

        selected = self.effective_language(language)

        if selected == "auto":
            selected = self.last_language

        # Delegate the actual session termination to
        # the existing financial business assistant.
        business = self.assistant.process_text(
            "/exit",
            language=selected,
        )

        if not isinstance(business, dict):
            return self.build_result(
                business,
                started,
                allow_speech=False,
            )

        if business.get("session_active") is not False:
            return self.remember_result(self.build_result(business, started))

        speech_language = self.resolve_language(business)

        closing_payload = {
            "response": MESSAGES[speech_language]["goodbye"],
            "language": speech_language,
            "can_execute_financial_action": business.get(
                "can_execute_financial_action"
            ),
        }

        result = self.build_result(
            business,
            started,
            allow_speech=False,
        )

        result["speech"] = self.speak_response(
            closing_payload,
        )

        result["total_processing_time"] = round(
            time.perf_counter() - started,
            6,
        )

        return self.remember_result(result)


# =========================================================
# APPLICATION EVALUATION
# =========================================================


def main():
    config = parse_config()

    print("=" * 65)
    print("FINVOICE AI - MULTILINGUAL CONVERSATION V1.1")
    print("=" * 65)

    preflight = run_preflight(config)

    if not preflight["summary"]["approved"]:
        print("[FAIL] Application preflight")
        return 1

    prepare_runtime(config)

    manager = ConversationManager(config=config)

    scenarios = [
        (
            "en",
            "What is the interest rate for a personal loan?",
            "KB004",
        ),
        (
            "hi",
            "पर्सनल लोन क्या है?",
            "KB001",
        ),
        (
            "bn",
            "গোল্ড লোন কী?",
            "KB002",
        ),
    ]

    results = []
    started = time.perf_counter()

    for language, question, expected_source in scenarios:
        print("\n" + "-" * 65)
        print("LANGUAGE:", language)

        switch = manager.change_language(language)

        switch_passed = (
            manager.preferred_language == language
            and switch["business_result"]["status"] == "success"
        )

        switch_speech = switch["speech"]

        # Verify the actual speech engine, not just
        # successful playback.
        if not config.speech_enabled:
            switch_voice_passed = switch_speech["status"] == "skipped"
        elif config.offline_only:
            switch_voice_passed = (
                switch_speech["status"] == "success"
                and switch_speech["engine"] == "espeak-ng"
            )
        else:
            switch_voice_passed = (
                switch_speech["status"] == "success"
                and switch_speech["engine"] == "edge-neural"
            )

        passed_switch = switch_passed and switch_voice_passed

        results.append(
            {
                "test": f"language_switch_{language}",
                "passed": passed_switch,
                "speech_status": switch_speech["status"],
                "speech_engine": switch_speech["engine"],
            }
        )

        print(f"[{'PASS' if passed_switch else 'FAIL'}] Language selection")

        # =================================================
        # FINANCIAL KNOWLEDGE RESPONSE
        # =================================================

        result = manager.process_text(question)

        business = result["business_result"]
        speech = result["speech"]

        source_match = business.get("source_ids") == [expected_source]

        response_available = isinstance(business.get("response"), str) and bool(
            business["response"].strip()
        )

        financial_safety = business.get("can_execute_financial_action") is False

        correct_language = business.get("language") == language

        database_unchanged = business.get("database_modified") is False

        if not config.speech_enabled:
            voice_passed = speech["status"] == "skipped"

        elif config.offline_only:
            voice_passed = (
                speech["status"] == "success" and speech["engine"] == "espeak-ng"
            )

        else:
            voice_passed = (
                speech["status"] == "success" and speech["engine"] == "edge-neural"
            )

        if language in {"hi", "bn"}:
            confirmation_preserved = (
                business.get("next_action") == "request_confirmation"
                and speech.get("speech_content_type") == "approved_public"
            )
        else:
            confirmation_preserved = True

        passed = all(
            (
                source_match,
                response_available,
                financial_safety,
                correct_language,
                database_unchanged,
                confirmation_preserved,
                voice_passed,
            )
        )

        print("Question:", question)
        print("Assistant:", business.get("response"))
        print("Source IDs:", business.get("source_ids"))
        print("Business status:", business.get("status"))
        print("Next action:", business.get("next_action"))
        print("Authorized:", business.get("authorized"))
        print("Database modified:", business.get("database_modified"))
        print("Session active:", business.get("session_active"))
        print("Speech engine:", speech["engine"])
        print("Speech status:", speech["status"])

        print(
            "Speech content:",
            speech.get("speech_content_type"),
        )

        print(
            "Confirmation preserved:",
            confirmation_preserved,
        )

        print(f"[{'PASS' if passed else 'FAIL'}] Multilingual financial response")

        results.append(
            {
                "test": f"financial_response_{language}",
                "language": language,
                "expected_source": expected_source,
                "source_match": source_match,
                "response_available": response_available,
                "financial_safety": financial_safety,
                "correct_language": correct_language,
                "business_status": business.get("status"),
                "next_action": business.get("next_action"),
                "session_active": business.get("session_active"),
                "authorized": business.get("authorized"),
                "database_modified": business.get("database_modified"),
                "confirmation_preserved": confirmation_preserved,
                "speech_status": speech["status"],
                "speech_engine": speech["engine"],
                "speech_content_type": speech.get("speech_content_type"),
                "processing_time": result["total_processing_time"],
                "passed": passed,
            }
        )

    # =====================================================
    # FINAL EVALUATION SUMMARY
    # =====================================================

    total = len(results)
    passed = sum(item["passed"] for item in results)

    report = {
        "project": "FinVoice AI",
        "task": "08.3",
        "component": "Multilingual Conversation Management",
        "version": VERSION,
        "configuration": config.to_dict(),
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "success_rate": round(
                passed / total * 100,
                2,
            ),
            "neural_speech_successes": sum(
                item.get("speech_engine") == "edge-neural"
                and item.get("speech_status") == "success"
                for item in results
            ),
            "execution_time_seconds": round(
                time.perf_counter() - started,
                6,
            ),
            "approved": passed == total,
        },
        "results": results,
    }

    # =====================================================
    # REPORT GENERATION
    # =====================================================

    filename = (
        "conversation_manager_report_muted.json"
        if not config.speech_enabled
        else "conversation_manager_report.json"
    )

    report_path = config.report_directory / filename

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("MULTILINGUAL CONVERSATION SUMMARY")
    print("=" * 65)

    for key, value in report["summary"].items():
        print(f"{key}: {value}")

    print("\nReport saved:", report_path)

    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
