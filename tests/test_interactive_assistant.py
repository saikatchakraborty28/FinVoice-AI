import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from interactive_assistant import InteractiveAssistant


class FakeConversationManager:
    def __init__(self):
        self.config = SimpleNamespace(
            input_mode="menu",
        )

        self.session_active = True

        self.assistant = SimpleNamespace(
            router=SimpleNamespace(
                memory=SimpleNamespace(
                    state="IDLE",
                )
            )
        )

        self.language = "en"
        self.calls = []

    def result(
        self,
        response="Demo response",
        status="generated",
        next_action="continue_session",
    ):
        return {
            "business_result": {
                "response": response,
                "language": self.language,
                "status": status,
                "next_action": next_action,
                "source_ids": ["KB001"],
                "database_modified": False,
                "can_execute_financial_action": False,
                "session_active": self.session_active,
            },
            "speech": {
                "status": "skipped",
                "engine": None,
            },
        }

    def welcome(self):
        return self.result(
            response="Welcome",
        )

    def process_text(self, text):
        self.calls.append(("text", text))

        if text == "/exit":
            self.session_active = False

        elif text == "/cancel" or text == "/logout":
            self.assistant.router.memory.state = "IDLE"

        elif text.startswith("/lang "):
            self.language = text.split()[1]

        return self.result()

    def process_voice(self):
        self.calls.append(("voice",))

        return self.result()

    def submit_credentials(self, customer_id, pin):
        self.calls.append(("verification", customer_id))

        self.assistant.router.memory.state = "IDLE"

        return self.result(
            response="Demo customer verified",
            status="success",
        )


def make_app():
    manager = FakeConversationManager()

    application = InteractiveAssistant(
        manager=manager,
        output_fn=lambda message: None,
    )

    return application, manager


@pytest.mark.parametrize(
    "mode",
    ["voice", "text", "menu"],
)
def test_input_mode_switching(mode):
    application, _ = make_app()

    assert application.change_mode(mode) is True

    assert application.mode == mode


def test_invalid_mode_rejected():
    application, _ = make_app()

    assert application.change_mode("invalid") is False

    assert application.mode == "menu"


@pytest.mark.parametrize(
    "language",
    ["en", "hi", "bn", "auto"],
)
def test_language_switching(language):
    application, manager = make_app()

    assert application.handle_command(f"/lang {language}") is True

    assert manager.language == language


def test_text_processing():
    application, manager = make_app()

    application.process_text("What is a personal loan?")

    assert (
        "text",
        "What is a personal loan?",
    ) in manager.calls

    assert len(application.events) == 1


def test_empty_input_rejected():
    application, manager = make_app()

    application.process_text("   ")

    assert manager.calls == []
    assert application.events == []


def test_voice_processing():
    application, manager = make_app()

    application.process_voice()

    assert ("voice",) in manager.calls

    assert application.events[0]["kind"] == "voice"


@pytest.mark.parametrize(
    "state",
    [
        "VERIFYING",
        "COLLECTING_INPUT",
        "AWAITING_CONFIRMATION",
    ],
)
def test_voice_blocked_during_workflow(state):
    application, manager = make_app()

    manager.assistant.router.memory.state = state

    application.process_voice()

    assert manager.calls == []

    assert application.change_mode("voice") is False


def test_verification_does_not_store_pin():
    application, manager = make_app()

    manager.assistant.router.memory.state = "VERIFYING"

    application.input_fn = lambda prompt: "C1001"

    application.pin_fn = lambda prompt: "SYNTHETIC_PIN"

    application.verification_step()

    assert (
        "verification",
        "C1001",
    ) in manager.calls

    serialized = json.dumps(application.events)

    assert "SYNTHETIC_PIN" not in serialized

    assert "C1001" not in serialized

    assert application.state == "IDLE"


def test_verification_cancellation():
    application, manager = make_app()

    manager.assistant.router.memory.state = "VERIFYING"

    application.input_fn = lambda prompt: "/cancel"

    application.verification_step()

    assert manager.calls == [("text", "/cancel")]

    assert application.state == "IDLE"


def test_logout():
    application, manager = make_app()

    assert application.handle_command("/logout") is True

    assert ("text", "/logout") in manager.calls


def test_session_exit():
    application, _ = make_app()

    assert application.handle_command("/exit") is True

    assert application.active is False


def test_quit_alias():
    application, manager = make_app()

    application.handle_command("/quit")

    assert ("text", "/exit") in manager.calls

    assert application.active is False


def test_no_financial_transactions():
    application, _ = make_app()

    application.process_text("Transfer money to another account")

    assert application.get_summary()["financial_action_enabled"] is False


def test_interactive_menu_execution():
    application, manager = make_app()

    inputs = iter(
        [
            "2",
            "What is a personal loan?",
            "3",
        ]
    )

    application.input_fn = lambda prompt: next(inputs)

    summary = application.run()

    assert (
        "text",
        "What is a personal loan?",
    ) in manager.calls

    assert summary["text_events"] == 1

    assert summary["session_active"] is False


def test_safe_keyboard_interrupt():
    application, _ = make_app()

    def interrupted_input(prompt):
        raise KeyboardInterrupt

    application.input_fn = interrupted_input

    summary = application.run()

    assert summary["session_active"] is False
