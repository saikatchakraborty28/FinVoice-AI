import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from application_config import ApplicationConfig
from conversation_manager import (
    MESSAGES,
    PUBLIC_CONFIRMATION_RESPONSES,
    PUBLIC_KB_SUMMARIES,
    ConversationManager,
)

# =========================================================
# MOCK FINANCIAL ASSISTANT
# =========================================================


class FakeAssistant:
    def __init__(self):
        self.router = SimpleNamespace(memory=SimpleNamespace(state="IDLE"))

        self.detected_language = "en"
        self.overrides = {}
        self.last_call = None

    def build_result(self, language=None):
        return {
            "status": "generated",
            "reason": "public_knowledge_retrieved",
            "response": "Original business response.",
            "language": (language or self.detected_language),
            "next_action": "continue_session",
            "source_ids": ["KB004"],
            "authorized": False,
            "database_modified": False,
            "can_execute_financial_action": False,
            "session_active": True,
            **self.overrides,
        }

    def process_text(self, text, language=None):
        self.last_call = ("text", text, language)

        result = self.build_result(language)

        if text == "/exit":
            result["session_active"] = False
            result["next_action"] = "end_session"

        return result

    def capture_voice(self, language=None):
        self.last_call = ("voice", language)

        return self.build_result(language)

    def submit_credentials(self, customer_id, pin):
        self.last_call = ("credentials", customer_id)

        return self.build_result()


# =========================================================
# MOCK SPEECH ENGINE
# =========================================================


class FakeTTS:
    def __init__(self, allow_online, public_texts):
        self.allow_online = allow_online
        self.public_texts = frozenset(public_texts)
        self.calls = []

    def speak(self, text, language):
        self.calls.append((text, language))

        engine = (
            "edge-neural"
            if self.allow_online and text in self.public_texts
            else "espeak-ng"
        )

        return {
            "status": "success",
            "engine": engine,
            "fallback_used": False,
        }


# =========================================================
# TEST APPLICATION FACTORY
# =========================================================


def make_manager(**options):
    return ConversationManager(
        config=ApplicationConfig(**options),
        assistant=FakeAssistant(),
        tts_factory=FakeTTS,
    )


# =========================================================
# LANGUAGE SWITCHING - 3 TESTS
# =========================================================


@pytest.mark.parametrize("language", ["en", "hi", "bn"])
def test_language_switching(language):
    manager = make_manager()

    result = manager.process_text(f"/lang {language}")

    assert manager.preferred_language == language
    assert manager.last_language == language

    assert result["business_result"]["language"] == language
    assert result["speech"]["status"] == "success"
    assert result["speech"]["engine"] == "edge-neural"


# =========================================================
# MULTILINGUAL GREETING - 3 TESTS
# =========================================================


@pytest.mark.parametrize("language", ["en", "hi", "bn"])
def test_multilingual_welcome(language):
    manager = make_manager(language=language)

    result = manager.welcome()

    assert result["business_result"]["response"] == MESSAGES[language]["welcome"]

    assert result["speech"]["status"] == "success"
    assert result["speech"]["engine"] == "edge-neural"


# =========================================================
# PUBLIC KNOWLEDGE BASE SPEECH - 3 TESTS
# =========================================================


@pytest.mark.parametrize("language", ["en", "hi", "bn"])
def test_public_knowledge_neural_summary(language):
    manager = make_manager()

    result = manager.process_text(
        "Public loan enquiry",
        language=language,
    )

    assert result["speech"]["status"] == "success"
    assert result["speech"]["engine"] == "edge-neural"

    assert result["speech"]["speech_content_type"] == "approved_public_summary"

    assert manager._public_tts.calls[-1] == (
        PUBLIC_KB_SUMMARIES["KB004"][language],
        language,
    )

    # The original business response must remain unchanged.
    assert result["business_result"]["response"] == "Original business response."


# =========================================================
# PRIVACY AND FINANCIAL SAFETY - 4 TESTS
# =========================================================


@pytest.mark.parametrize(
    "overrides",
    [
        {"authorized": True},
        {"database_modified": True},
        {"source_ids": ["UNKNOWN"]},
        {"next_action": "request_verification"},
    ],
)
def test_unapproved_business_metadata_stays_offline(overrides):
    manager = make_manager()

    manager.assistant.overrides.update(overrides)

    result = manager.process_text(
        "Private financial enquiry",
        language="en",
    )

    assert result["speech"]["status"] == "success"
    assert result["speech"]["engine"] == "espeak-ng"

    assert result["speech"]["speech_content_type"] == "private_or_unapproved"

    assert manager._public_tts is None
    assert manager._offline_tts.allow_online is False


# =========================================================
# PENDING FINANCIAL WORKFLOW - 1 TEST
# =========================================================


def test_language_switch_blocked_during_workflow():
    manager = make_manager(language="en")

    manager.assistant.router.memory.state = "VERIFYING"

    result = manager.process_text("/lang hi")

    assert result["business_result"]["status"] == "blocked"

    assert result["business_result"]["reason"] == "pending_workflow"

    assert manager.preferred_language == "en"


# =========================================================
# AUTOMATIC LANGUAGE PERSISTENCE - 1 TEST
# =========================================================


def test_automatic_language_persistence():
    manager = make_manager(language="auto")

    manager.assistant.detected_language = "hi"

    manager.process_text("Demo financial query")

    assert manager.last_language == "hi"

    manager.assistant.router.memory.state = "COLLECTING_INPUT"

    manager.process_text("100000")

    assert manager.assistant.last_call == (
        "text",
        "100000",
        "hi",
    )


# =========================================================
# CUSTOMER CREDENTIAL PROTECTION - 1 TEST
# =========================================================


def test_credential_submission_text_only():
    manager = make_manager()

    result = manager.submit_credentials(
        "DEMO_CUSTOMER",
        "0000",
    )

    assert result["speech"]["status"] == "skipped"

    assert result["speech"]["reason"] == "credential_workflow_text_only"

    assert manager._public_tts is None
    assert manager._offline_tts is None


# =========================================================
# CONVERSATION TERMINATION - 1 TEST
# =========================================================


def test_conversation_closing_and_session_protection():
    manager = make_manager(language="bn")

    result = manager.process_text("/exit")

    assert manager.session_active is False
    assert result["speech"]["engine"] == "edge-neural"

    assert manager._public_tts.calls[-1] == (
        MESSAGES["bn"]["goodbye"],
        "bn",
    )

    result = manager.process_text("/lang en")

    assert result["business_result"]["status"] == "blocked"

    assert result["business_result"]["reason"] == "session_ended"

    assert manager.session_active is False


# =========================================================
# INVALID LANGUAGE COMMAND - 1 TEST
# =========================================================


def test_invalid_language_selection():
    manager = make_manager(language="en")

    result = manager.process_text("/lang fr")

    assert result["business_result"]["status"] == "blocked"

    assert result["business_result"]["reason"] == "invalid_language"

    assert manager.preferred_language == "en"


# =========================================================
# PUBLIC CONFIRMATION NEURAL SPEECH - 2 TESTS
# =========================================================


@pytest.mark.parametrize(
    ("language", "source_id"),
    [
        ("hi", "KB001"),
        ("bn", "KB002"),
    ],
)
def test_public_confirmation_neural_speech(
    language,
    source_id,
):
    manager = make_manager()

    approved_response = next(iter(PUBLIC_CONFIRMATION_RESPONSES[language]))

    manager.assistant.overrides.update(
        {
            "status": "generated",
            "response": approved_response,
            "next_action": "request_confirmation",
            "source_ids": [source_id],
        }
    )

    result = manager.process_text(
        "Demo public loan enquiry",
        language=language,
    )

    assert result["speech"]["status"] == "success"
    assert result["speech"]["engine"] == "edge-neural"

    assert result["speech"]["speech_content_type"] == "approved_public"

    assert result["business_result"]["next_action"] == "request_confirmation"

    assert result["business_result"]["response"] == approved_response

    # Complete original confirmation message must be spoken.
    assert manager._public_tts.calls[-1] == (
        approved_response,
        language,
    )

    assert result["business_result"]["can_execute_financial_action"] is False

    assert result["business_result"]["database_modified"] is False


# =========================================================
# MODIFIED PRIVATE CONFIRMATION PROTECTION - 2 TESTS
# =========================================================


@pytest.mark.parametrize("language", ["hi", "bn"])
def test_modified_confirmation_response_stays_offline(
    language,
):
    manager = make_manager()

    approved_response = next(iter(PUBLIC_CONFIRMATION_RESPONSES[language]))

    modified_response = approved_response + " Demo customer C1001 balance 85000."

    manager.assistant.overrides.update(
        {
            "status": "generated",
            "response": modified_response,
            "next_action": "request_confirmation",
            "authorized": True,
        }
    )

    result = manager.process_text(
        "Demo private financial enquiry",
        language=language,
    )

    assert result["speech"]["status"] == "success"
    assert result["speech"]["engine"] == "espeak-ng"

    assert result["speech"]["speech_content_type"] == "private_or_unapproved"

    assert manager._public_tts is None
    assert manager._offline_tts.allow_online is False

    assert manager._offline_tts.calls[-1] == (
        modified_response,
        language,
    )
