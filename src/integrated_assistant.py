import re
import sqlite3
import time
from getpass import getpass

from account_intent_router import ACCOUNT_ROUTES
from business_response_generator import BusinessResponseGenerator
from financial_workflow_router import FinancialWorkflowRouter
from input_handler import (
    InputHandler,
    detect_language,
    validate_text,
)
from input_pipeline import InputPipeline
from response_generator import ResponseGenerator

VERSION = "1.0"
LANGUAGES = {"en", "hi", "bn"}
BALANCE_QUERIES = {
    "what is my outstanding balance",
    "what is my outstanding loan balance",
    "check my outstanding balance",
    "i want to check my outstanding loan balance",
    "how can i check my remaining loan balance",
    "मेरे ऋण की बकाया राशि कितनी है",
    "मेरा बकाया लोन कितना है",
    "আমার ঋণের বাকি টাকা কত",
    "আমার বকেয়া ঋণের পরিমাণ কত",
}
COMPLAINT_QUERIES = {
    "i want to register a complaint",
    "i want to file a complaint",
    "i have a complaint",
    "मुझे शिकायत दर्ज करनी है",
    "मुझे शिकायत करनी है",
    "मुझे शिकायत है",
    "আমি অভিযোগ জানাতে চাই",
    "আমি অভিযোগ করতে চাই",
    "আমার একটি অভিযোগ আছে",
}


class IntegratedAssistant:
    def __init__(
        self,
        router=None,
        pipeline=None,
        generator=None,
    ):
        self.router = router if router is not None else FinancialWorkflowRouter()
        self.pipeline = pipeline if pipeline is not None else InputPipeline()
        self.generator = generator if generator is not None else ResponseGenerator()
        self.business_generator = BusinessResponseGenerator()
        self.input_handler = InputHandler()
        self.language = "en"

    def wrap(self, result, response=None, source_ids=None):
        if response is None:
            response = self.business_generator.generate(result, self.language)
        return {
            "assistant_version": VERSION,
            "status": result.get("status"),
            "reason": result.get("reason"),
            "language": self.language,
            "response": response,
            "next_action": result.get("next_action", "continue_session"),
            "source_ids": source_ids or [],
            "authorized": result.get("authorized", False),
            "database_modified": result.get("database_modified", False),
            "can_execute_financial_action": False,
            "session_active": self.router.memory.active,
        }

    def clarify(self, reason="invalid_input"):
        return self.wrap(
            {
                "status": "rejected",
                "reason": reason,
                "next_action": "request_clarification",
            }
        )

    def submit_credentials(self, customer_id, pin):
        try:
            result = self.router.submit_credentials(customer_id, pin)
        except (
            sqlite3.Error,
            RuntimeError,
            ValueError,
            TypeError,
            OSError,
        ):
            self.router.logout()
            return self.clarify("verification_service_error")
        return self.wrap(result)

    @staticmethod
    def normalize_query(text):
        return " ".join(text.casefold().strip().rstrip("?.!").split())

    def process_pending(self, text):
        state = self.router.memory.state
        if state == "VERIFYING":
            return self.wrap(
                {
                    "status": "verification_required",
                    "reason": "dedicated_credentials_required",
                    "next_action": "request_verification",
                }
            )
        if state == "AWAITING_CONFIRMATION":
            return self.wrap(self.router.submit_confirmation(text))
        if state == "COLLECTING_INPUT":
            operation = self.router._pending_operation
            if operation == "emi_calculation":
                return self.wrap(self.router.submit_financial_input(text))
            if operation == "complaint":
                if re.search(
                    r"\b[0-9]{8,}\b",
                    text,
                ):
                    return self.wrap(
                        {
                            "status": "collecting_input",
                            "reason": "possible_sensitive_data",
                            "next_action": "request_complaint_description",
                        }
                    )
                return self.wrap(self.router.submit_complaint_description(text))
            if self.router._pending_field == "loan_id":
                return self.wrap(
                    self.router.submit_loan_selection(text.strip().upper())
                )
        return self.clarify("unsupported_pending_state")

    def process_new_query(self, text):
        validation = validate_text(text)
        if not validation["valid"]:
            return self.clarify(validation["reason"])
        text = validation["text"]
        captured = {
            "version": "1.0",
            "accepted": True,
            "text": text,
            "language": self.language,
            "source": "text",
            "requested_mode": "text",
            "customer_confirmed": True,
            "fallback_used": False,
            "next_action": "classify_intent",
            "can_access_customer_data": False,
            "can_modify_database": False,
            "can_execute_financial_action": False,
        }
        pipeline_result = self.pipeline.classify_input(captured)
        classification = pipeline_result.get("classification") or {}
        action = pipeline_result.get("next_action")
        normalized = self.normalize_query(text)
        # Never override explicit unsupported-operation
        # or out-of-scope safety decisions.
        if action in {
            "offer_human_handoff",
            "reject_out_of_scope",
            "end_session",
        }:
            return self.general_response(pipeline_result)
        if pipeline_result.get("status") == "error":
            return self.clarify("classifier_error")
        # Narrow deterministic fallback rules for
        # previously identified classification gaps.
        if normalized in COMPLAINT_QUERIES:
            recognized = self.router.complaint_recognizer.recognize(text, self.language)
            if recognized["recognized"]:
                return self.wrap(
                    self.router.start_workflow(
                        "complaint",
                        self.language,
                    )
                )
        if normalized in BALANCE_QUERIES:
            return self.wrap(
                self.router.start_account_request(
                    "outstanding_balance",
                    self.language,
                )
            )
        if (
            pipeline_result.get("status") != "classified"
            or classification.get("accepted") is not True
        ):
            return self.general_response(pipeline_result)
        intent = classification.get("intent")
        if intent in ACCOUNT_ROUTES and action == "request_verification":
            return self.wrap(self.router.start_account_request(intent, self.language))
        if intent == "complaint" and action == "request_verification":
            recognized = self.router.complaint_recognizer.recognize(text, self.language)
            if recognized["recognized"]:
                return self.wrap(self.router.start_workflow(intent, self.language))
        if intent == "emi_calculation" and action in {
            "request_confirmation",
            "provide_information",
        }:
            return self.wrap(self.router.start_workflow(intent, self.language))
        return self.general_response(pipeline_result)

    def general_response(self, pipeline_result):
        generated = self.generator.generate(pipeline_result)
        if any(
            generated.get(key) is True
            for key in (
                "can_access_customer_data",
                "can_modify_database",
                "can_execute_financial_action",
            )
        ):
            return self.clarify("invalid_response_permissions")
        if generated.get("next_action") == "end_session":
            self.router.end_session()
        return self.wrap(
            generated,
            response=generated["response"],
            source_ids=generated.get("source_ids", []),
        )

    def process_text(self, text, language=None):
        start = time.perf_counter()
        try:
            result = self.handle_text(text, language)
        except (
            sqlite3.Error,
            ValueError,
            TypeError,
            RuntimeError,
            OSError,
            KeyError,
            ArithmeticError,
        ):
            self.router.cancel_current_request()
            result = self.clarify("assistant_processing_error")
        result["processing_time_seconds"] = round(time.perf_counter() - start, 6)
        return result

    def handle_text(self, text, language):
        if not self.router.ensure_active():
            return self.wrap(self.router.expired_result())
        if not isinstance(text, str):
            return self.clarify()
        text = text.strip()
        if not text or len(text) > 1000:
            return self.clarify()
        command = text.casefold()
        # =================================================
        # SESSION CONTROL LANGUAGE SYNCHRONIZATION
        # =================================================
        if (
            command
            in {
                "/exit",
                "/quit",
                "/logout",
                "/cancel",
            }
            and isinstance(language, str)
            and language in LANGUAGES
        ):
            self.language = language
            self.router.memory.set_language(language)
        # =================================================
        # SESSION CONTROL COMMANDS
        # =================================================
        if command in {"/exit", "/quit"}:
            return self.wrap(self.router.end_session())
        if command == "/logout":
            return self.wrap(self.router.logout())
        if command == "/cancel":
            return self.wrap(self.router.cancel_current_request())
        # =================================================
        # ORDINARY QUERY LANGUAGE MANAGEMENT
        # =================================================
        if language is not None:
            if language not in LANGUAGES:
                return self.clarify("unsupported_language")
            self.language = language
        elif self.router.memory.state == "IDLE":
            detected = detect_language(text)
            if detected in LANGUAGES:
                self.language = detected
        self.router.memory.set_language(self.language)
        # =================================================
        # PENDING FINANCIAL WORKFLOWS
        # =================================================
        if self.router.memory.state != "IDLE":
            return self.process_pending(text)
        # =================================================
        # CREDENTIAL PROTECTION
        # =================================================
        if re.search(
            r"\bC[0-9]{4}\b|\b(?:pin|otp|password)\s*[:=]",
            text,
            flags=re.IGNORECASE,
        ):
            return self.clarify("credentials_not_allowed_in_query")
        # =================================================
        # NEW FINANCIAL ENQUIRY
        # =================================================
        return self.process_new_query(text)

    def capture_voice(self, language=None):
        if not self.router.ensure_active():
            return self.wrap(self.router.expired_result())
        # Financial fields, descriptions, credentials,
        # and confirmations are collected as text.
        if self.router.memory.state != "IDLE":
            return self.clarify("typed_input_required")
        captured = self.input_handler.capture(
            mode="voice",
            language=language,
        )
        if captured.get("next_action") == "end_session":
            return self.wrap(self.router.end_session())
        if (
            captured.get("accepted") is not True
            or captured.get("customer_confirmed") is not True
        ):
            return self.clarify("voice_input_not_confirmed")
        return self.process_text(
            captured["text"],
            captured["language"],
        )


def main():
    print("=" * 65)
    print("FINVOICE AI - INTEGRATED ASSISTANT V1.0")
    print("=" * 65)
    print("Synthetic demo only. No real banking transactions.")
    print("Commands: /cancel, /logout, /exit")
    assistant = IntegratedAssistant()
    try:
        while assistant.router.ensure_active():
            state = assistant.router.memory.state
            if state == "VERIFYING":
                print("\nDemo identity verification.")
                print("Use synthetic credentials only.")
                customer_id = input("Customer ID (/cancel or /exit): ").strip()
                if customer_id in {"/cancel", "/exit"}:
                    result = assistant.process_text(customer_id)
                else:
                    pin = getpass("Demo PIN: ")
                    result = assistant.submit_credentials(customer_id, pin)
                    del pin
            elif state != "IDLE":
                text = input("\nCustomer: ")
                result = assistant.process_text(text)
            else:
                print("\n1. Voice input")
                print("2. Text input")
                print("3. End session")
                mode = input("Select mode: ").strip()
                if mode == "3":
                    result = assistant.process_text("/exit")
                elif mode in {"1", "2"}:
                    language = input("Language (auto/en/hi/bn): ").strip().lower()
                    if language in {"auto", ""}:
                        language = None
                    if mode == "1":
                        result = assistant.capture_voice(language)
                    else:
                        text = input("\nCustomer: ")
                        result = assistant.process_text(text, language)
                else:
                    print("Invalid selection.")
                    continue
            print(f"\nFinVoice AI: {result['response']}")
            if result.get("source_ids"):
                print(f"Sources: {result['source_ids']}")
            print(f"Next action: {result['next_action']}")
    except (KeyboardInterrupt, EOFError):
        print("\nSession interrupted.")
    finally:
        assistant.router.end_session()


if __name__ == "__main__":
    main()
