import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from application_config import ApplicationConfig
from finvoice_application import (
    PUBLIC_RESPONSES,
    FinVoiceApplication,
)

# =========================================================
# MOCK FINANCIAL ASSISTANT
# =========================================================


class FakeAssistant:
    def __init__(self):
        self.router = SimpleNamespace(memory=SimpleNamespace(state="IDLE"))

        self.response = (
            "Interest rates depend on the loan product, borrower "
            "profile and applicable terms. Confirm the actual "
            "rate using an approved loan quotation."
        )

        self.last_call = None

    def build_result(self, language=None):
        return {
            "status": "success",
            "response": self.response,
            "language": language or "en",
            "next_action": "continue_session",
            "can_execute_financial_action": False,
        }

    def process_text(self, text, language=None):
        self.last_call = ("text", text, language)
        return self.build_result(language)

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

        assert self.allow_online and text in self.public_texts
        engine = "edge-neural"

        return {
            "status": "success",
            "engine": engine,
            "fallback_used": False,
        }


class FailingTTS(FakeTTS):
    def speak(self, text, language):
        raise RuntimeError("Simulated TTS failure")


class InvalidTTS(FakeTTS):
    def speak(self, text, language):
        return None


# =========================================================
# TEST APPLICATION FACTORY
# =========================================================


def make_app(tts_factory=FakeTTS, **config_options):
    config = ApplicationConfig(**config_options)

    assistant = FakeAssistant()

    return FinVoiceApplication(
        config=config,
        assistant=assistant,
        tts_factory=tts_factory,
    )


# =========================================================
# PUBLIC SPEECH TESTS
# =========================================================


@pytest.mark.parametrize("language", ["en", "hi", "bn"])
def test_multilingual_public_neural_speech(language):
    app = make_app()

    app.assistant.response = next(iter(PUBLIC_RESPONSES[language]))

    result = app.process_text("Demo question", language)

    assert result["speech"]["status"] == "success"
    assert result["speech"]["engine"] == "edge-neural"
    assert result["speech"]["public_content"] is True


# =========================================================
# PRIVATE FINANCIAL SPEECH TESTS
# =========================================================


def test_private_response_stays_text_only():
    app = make_app()

    app.assistant.response = "Demo customer C1001 has a balance of 85000 rupees."

    result = app.process_text("Check my balance", "en")

    assert result["speech"]["status"] == "skipped"
    assert result["speech"]["engine"] is None
    assert result["speech"]["public_content"] is False
    assert app._public_tts is None
    assert app._offline_tts is None


def test_private_text_only():
    app = make_app(private_text_only=True)

    app.assistant.response = "Your demo outstanding balance is 85000."

    result = app.process_text("Check balance", "en")

    assert result["speech"]["status"] == "skipped"
    assert result["speech"]["reason"] == "private_text_only"
    assert result["business_result"]["response"]
    assert app._offline_tts is None
    assert app._public_tts is None


def test_muted_application():
    app = make_app(speech_enabled=False)

    result = app.process_text("Interest rate", "en")

    assert result["speech"]["status"] == "skipped"
    assert result["speech"]["reason"] == "speech_disabled"
    assert app._public_tts is None
    assert app._offline_tts is None


def test_offline_only_public_response():
    app = make_app(offline_only=True)

    result = app.process_text("Interest rate", "en")

    assert result["speech"]["status"] == "skipped"
    assert result["speech"]["engine"] is None
    assert result["speech"]["reason"] == "online_speech_disabled"
    assert app._public_tts is None
    assert app._offline_tts is None


def test_unknown_response_never_sent_online():
    app = make_app()

    app.assistant.response = "An unapproved new response."

    result = app.process_text("Demo question", "en")

    assert result["speech"]["public_content"] is False
    assert result["speech"]["status"] == "skipped"
    assert result["speech"]["engine"] is None
    assert app._public_tts is None


# =========================================================
# FINANCIAL SAFETY TESTS
# =========================================================


@pytest.mark.parametrize("unsafe_value", [True, None])
def test_unsafe_financial_result_not_spoken(unsafe_value):
    app = make_app()

    result = app.speak_response(
        {
            "response": "Execute a transaction.",
            "language": "en",
            "can_execute_financial_action": unsafe_value,
        }
    )

    assert result["status"] == "skipped"
    assert result["reason"] == "financial_safety_check_failed"
    assert app._public_tts is None
    assert app._offline_tts is None


def test_empty_response_not_spoken():
    app = make_app()

    app.assistant.response = ""

    result = app.process_text("Demo query", "en")

    assert result["speech"]["status"] == "skipped"
    assert result["speech"]["reason"] == "empty_response"


# =========================================================
# VOICE WORKFLOW TESTS
# =========================================================


def test_voice_delegation():
    app = make_app()

    result = app.process_voice("en")

    assert app.assistant.last_call == ("voice", "en")
    assert result["speech"]["status"] == "success"


@pytest.mark.parametrize(
    "state",
    [
        "VERIFYING",
        "COLLECTING_INPUT",
        "AWAITING_CONFIRMATION",
    ],
)
def test_pending_workflows_block_voice(state):
    app = make_app()

    app.assistant.router.memory.state = state

    result = app.process_voice("en")

    assert result["business_result"]["status"] == "blocked"

    assert result["business_result"]["reason"] == "pending_workflow_requires_text"

    assert result["speech"]["status"] == "skipped"
    assert app.assistant.last_call is None


def test_credentials_remain_text_only():
    app = make_app()

    result = app.submit_credentials(
        "DEMO_CUSTOMER",
        "0000",
    )

    assert result["speech"]["status"] == "skipped"

    assert result["speech"]["reason"] == "credential_workflow_text_only"

    assert app._public_tts is None
    assert app._offline_tts is None


# =========================================================
# ERROR RECOVERY TESTS
# =========================================================


def test_speech_failure_preserves_financial_response():
    app = make_app(tts_factory=FailingTTS)

    result = app.process_text("Interest rate", "en")

    assert result["speech"]["status"] == "text_fallback"
    assert result["speech"]["reason"] == "speech_engine_error"
    assert result["business_result"]["response"]


def test_invalid_tts_result_preserves_response():
    app = make_app(tts_factory=InvalidTTS)

    result = app.process_text("Interest rate", "en")

    assert result["speech"]["status"] == "text_fallback"
    assert result["business_result"]["response"]


def test_configured_language_forwarding():
    app = make_app(language="hi")

    app.process_text("Demo question")

    assert app.assistant.last_call == (
        "text",
        "Demo question",
        "hi",
    )


def test_invalid_business_result():
    app = make_app()

    result = app.speak_response(None)

    assert result["status"] == "skipped"
    assert result["reason"] == "invalid_business_result"
