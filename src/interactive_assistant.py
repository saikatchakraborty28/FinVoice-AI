import time
import warnings
from getpass import GetPassWarning, getpass

from application_config import (
    parse_config,
    prepare_runtime,
)
from conversation_manager import ConversationManager

VERSION = "1.0"

SUPPORTED_MODES = {"menu", "voice", "text"}

CONTROL_COMMANDS = {
    "/cancel",
    "/logout",
    "/exit",
    "/quit",
}

WORKFLOW_STATES = {
    "VERIFYING",
    "COLLECTING_INPUT",
    "AWAITING_CONFIRMATION",
}


class InteractiveAssistant:
    def __init__(
        self,
        manager,
        input_fn=input,
        output_fn=print,
        pin_fn=getpass,
    ):
        self.manager = manager
        self.input_fn = input_fn
        self.output_fn = output_fn
        self.pin_fn = pin_fn

        self.mode = getattr(
            manager.config,
            "input_mode",
            "menu",
        )

        if self.mode not in SUPPORTED_MODES:
            self.mode = "menu"

        self.events = []

        self.started_at = time.perf_counter()

    @property
    def active(self):
        return self.manager.session_active is True

    @property
    def state(self):
        return self.manager.assistant.router.memory.state

    def print_header(self):
        self.output_fn("=" * 69)
        self.output_fn(f"FINVOICE AI - INTERACTIVE ASSISTANT V{VERSION}")
        self.output_fn("=" * 69)

        self.output_fn("Synthetic financial demonstration only.")

        self.output_fn("Real financial transactions are disabled.")

        self.output_fn("Never enter real banking credentials.")

        self.show_help()

    def show_help(self):
        self.output_fn("\nAVAILABLE COMMANDS")

        commands = {
            "/help": "Display available commands",
            "/voice": "Switch to voice input",
            "/text": "Switch to text input",
            "/menu": "Return to input selection menu",
            "/lang en": "Switch to English",
            "/lang hi": "Switch to Hindi",
            "/lang bn": "Switch to Bengali",
            "/lang auto": "Automatic language detection",
            "/cancel": "Cancel the current workflow",
            "/logout": "End customer authentication",
            "/exit": "End assistant session",
        }

        for command, description in commands.items():
            self.output_fn(f"{command:<15} {description}")

    def record_result(self, result, kind):
        if not isinstance(result, dict):
            return

        business = result.get("business_result", {})
        speech = result.get("speech", {})

        if not isinstance(business, dict):
            business = {}

        if not isinstance(speech, dict):
            speech = {}

        source_ids = business.get("source_ids", [])

        if not isinstance(source_ids, list):
            source_ids = []

        event = {
            "kind": kind,
            "language": business.get("language"),
            "status": business.get("status"),
            "next_action": business.get("next_action"),
            "speech_status": speech.get("status"),
            "speech_engine": speech.get("engine"),
            "fallback_used": (speech.get("fallback_used") is True),
            "database_modified": (business.get("database_modified") is True),
            "financial_action_enabled": (
                business.get("can_execute_financial_action") is True
            ),
            "session_active": self.active,
            "source_ids": [
                value
                for value in source_ids
                if isinstance(value, str)
                and value.startswith("KB")
                and value[2:].isdigit()
            ],
        }

        self.events.append(event)

    def display_result(self, result, kind="text"):
        if not isinstance(result, dict):
            self.output_fn("Assistant response unavailable.")
            return

        business = result.get("business_result", {})
        speech = result.get("speech", {})

        if not isinstance(business, dict):
            business = {}

        if not isinstance(speech, dict):
            speech = {}

        response = business.get("response")

        self.output_fn("\n" + "-" * 69)
        self.output_fn("FINVOICE AI RESPONSE")
        self.output_fn("-" * 69)

        if isinstance(response, str) and response.strip():
            self.output_fn(response)

        self.output_fn(f"Language: {business.get('language', 'unknown')}")

        self.output_fn(f"Status: {business.get('status', 'unknown')}")

        self.output_fn(f"Next action: {business.get('next_action', 'none')}")

        self.output_fn(f"Speech status: {speech.get('status', 'unknown')}")

        if speech.get("engine"):
            self.output_fn(f"Speech engine: {speech['engine']}")

        self.output_fn("-" * 69)

        self.record_result(result, kind)

    def change_mode(self, mode):
        if mode not in SUPPORTED_MODES:
            return False

        if self.state in WORKFLOW_STATES and mode == "voice":
            self.output_fn(
                "Complete or cancel the current workflow before switching to voice."
            )
            return False

        self.mode = mode

        self.output_fn(f"Input mode changed to: {mode}")

        return True

    def handle_command(self, text):
        text = text.strip()
        command = text.lower()

        if command == "/help":
            self.show_help()
            return True

        if command == "/voice":
            self.change_mode("voice")
            return True

        if command == "/text":
            self.change_mode("text")
            return True

        if command == "/menu":
            self.change_mode("menu")
            return True

        if command == "/quit":
            text = "/exit"
            command = "/exit"

        is_language_command = command == "/lang" or command.startswith("/lang ")

        if command in CONTROL_COMMANDS or is_language_command:
            result = self.manager.process_text(text)

            self.display_result(
                result,
                kind="command",
            )

            return True

        return False

    def process_text(self, text):
        text = text.strip()

        if not text:
            self.output_fn("Please enter a valid enquiry.")
            return

        if self.handle_command(text):
            return

        result = self.manager.process_text(text)

        self.display_result(
            result,
            kind="text",
        )

    def process_voice(self):
        if self.state != "IDLE":
            self.output_fn("The current workflow requires text input.")
            return

        result = self.manager.process_voice()

        self.display_result(
            result,
            kind="voice",
        )

    def read_pin(self):
        # Do not allow an unsupported terminal to
        # silently expose the PIN through normal input.
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error",
                GetPassWarning,
            )

            return self.pin_fn("Enter synthetic demo PIN: ")

    def verification_step(self):
        self.output_fn("\nCUSTOMER VERIFICATION REQUIRED")

        self.output_fn("Use configured synthetic customer credentials only.")

        customer_id = self.input_fn("Demo customer ID or /cancel: ").strip()

        if not customer_id:
            self.output_fn("Customer ID cannot be empty.")
            return

        if customer_id.startswith("/"):
            if not self.handle_command(customer_id):
                self.output_fn("Unknown command.")
            return

        try:
            pin = self.read_pin()

        except GetPassWarning:
            self.output_fn("Secure PIN input is unavailable. Verification cancelled.")

            self.handle_command("/cancel")
            return

        if not pin:
            self.output_fn("Verification cancelled.")

            self.handle_command("/cancel")
            return

        try:
            result = self.manager.submit_credentials(
                customer_id,
                pin,
            )

        finally:
            del pin

        self.display_result(
            result,
            kind="verification",
        )

    def pending_workflow_step(self):
        self.output_fn(f"\nCurrent workflow: {self.state}")

        self.output_fn("Enter the requested value, confirmation, or /cancel.")

        text = self.input_fn("Customer: ")

        self.process_text(text)

    def menu_step(self):
        self.output_fn("\nINPUT MODE")
        self.output_fn("1. Voice input")
        self.output_fn("2. Text input")
        self.output_fn("3. End session")

        choice = self.input_fn("Select mode: ").strip()

        if self.handle_command(choice):
            return

        if choice == "1":
            self.process_voice()

        elif choice == "2":
            self.process_text(self.input_fn("Customer: "))

        elif choice == "3":
            self.handle_command("/exit")

        else:
            self.output_fn("Invalid selection. Choose 1, 2 or 3.")

    def voice_step(self):
        self.output_fn("\nPress Enter to speak, or type a question or command.")

        text = self.input_fn("Customer: ").strip()

        if text:
            self.process_text(text)
        else:
            self.process_voice()

    def text_step(self):
        self.process_text(self.input_fn("\nCustomer: "))

    def run(self):
        self.print_header()

        try:
            welcome = self.manager.welcome()

            self.display_result(
                welcome,
                kind="welcome",
            )

            while self.active:
                state = self.state

                if state == "VERIFYING":
                    self.verification_step()

                elif state in WORKFLOW_STATES:
                    self.pending_workflow_step()

                elif state != "IDLE":
                    self.output_fn(
                        "Unrecognized workflow state. Ending session safely."
                    )

                    self.handle_command("/exit")
                    break

                elif self.mode == "voice":
                    self.voice_step()

                elif self.mode == "text":
                    self.text_step()

                else:
                    self.menu_step()

        except (KeyboardInterrupt, EOFError):
            self.output_fn("\nSession interruption detected.")

        finally:
            if self.active:
                self.handle_command("/exit")

            self.print_summary()

        return self.get_summary()

    def get_summary(self):
        return {
            "project": "FinVoice AI",
            "version": VERSION,
            "total_events": len(self.events),
            "text_events": sum(event["kind"] == "text" for event in self.events),
            "voice_events": sum(event["kind"] == "voice" for event in self.events),
            "verification_events": sum(
                event["kind"] == "verification" for event in self.events
            ),
            "command_events": sum(event["kind"] == "command" for event in self.events),
            "neural_voice_events": sum(
                event["speech_engine"] == "edge-neural"
                and event["speech_status"] == "success"
                for event in self.events
            ),
            "financial_action_enabled": any(
                event["financial_action_enabled"] for event in self.events
            ),
            "session_active": self.active,
            "duration_seconds": round(
                time.perf_counter() - self.started_at,
                4,
            ),
        }

    def print_summary(self):
        self.output_fn("\n" + "=" * 69)

        self.output_fn("FINVOICE AI - SESSION SUMMARY")

        for key, value in self.get_summary().items():
            self.output_fn(f"{key}: {value}")

        self.output_fn("=" * 69)


def main():
    config = parse_config()

    prepare_runtime(config)

    manager = ConversationManager(
        config=config,
    )

    application = InteractiveAssistant(
        manager=manager,
    )

    application.run()


if __name__ == "__main__":
    main()
