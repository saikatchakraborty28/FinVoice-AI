import sqlite3

from business_orchestrator import BusinessOrchestrator

VERSION = "1.0"
ACCOUNT_ROUTES = {
    "emi_status",
    "payment_due",
    "loan_status",
    "outstanding_balance",
    "loan_foreclosure",
}
LANGUAGES = {"en", "hi", "bn"}


class AccountIntentRouter(BusinessOrchestrator):
    @staticmethod
    def route_result(
        status,
        reason,
        next_action="continue_session",
        data=None,
        authorized=False,
    ):
        return {
            "router_version": VERSION,
            "status": status,
            "reason": reason,
            "next_action": next_action,
            "data": data,
            "authorized": authorized,
            "can_access_customer_data": authorized,
            "can_modify_database": False,
            "can_execute_financial_action": False,
        }

    def finish_request(self):
        self.clear_pending()
        self.memory.finish_intent()

    def expired_result(self):
        return self.route_result(
            "ended",
            "session_expired",
            "end_session",
        )

    def request_verification(self):
        if self.memory.state != "VERIFYING" and not self.memory.transition("VERIFYING"):
            self.finish_request()
            return self.route_result(
                "error",
                "invalid_session_state",
                "request_clarification",
            )
        return self.route_result(
            "verification_required",
            "authentication_required",
            "request_verification",
        )

    def start_account_request(
        self,
        intent,
        language="en",
    ):
        if not self.ensure_active():
            return self.expired_result()
        if not isinstance(intent, str) or intent not in ACCOUNT_ROUTES:
            return self.route_result(
                "rejected",
                "unsupported_account_intent",
                "request_clarification",
            )
        if not isinstance(language, str) or language not in LANGUAGES:
            return self.route_result(
                "rejected",
                "unsupported_language",
                "request_clarification",
            )
        self.finish_request()
        self.memory.set_language(language)
        memory_intent = "loan_status" if intent == "outstanding_balance" else intent
        if not self.memory.begin_intent(memory_intent):
            return self.route_result(
                "error",
                "intent_initialization_failed",
                "request_clarification",
            )
        self._pending_operation = intent
        if not self.memory.is_authenticated():
            return self.request_verification()
        return self.execute_account_request()

    def submit_credentials(self, customer_id, pin):
        if not self.ensure_active():
            return self.expired_result()
        if (
            self.memory.state != "VERIFYING"
            or self._pending_operation not in ACCOUNT_ROUTES
        ):
            return self.route_result(
                "rejected",
                "verification_not_requested",
                "request_clarification",
            )
        try:
            verification = self.verification.verify(
                customer_id,
                pin,
            )
        except (
            sqlite3.Error,
            ValueError,
            TypeError,
            RuntimeError,
            OSError,
        ):
            self.logout()
            return self.route_result(
                "error",
                "verification_service_unavailable",
                "offer_human_handoff",
            )
        if not verification.get("verified"):
            self.memory.clear_account_context()
            if verification.get("locked"):
                self.finish_request()
                return self.route_result(
                    "rejected",
                    "verification_locked",
                    "offer_human_handoff",
                )
            return self.route_result(
                "verification_required",
                "verification_failed",
                "request_verification",
                {
                    "remaining_attempts": verification.get("remaining_attempts", 0),
                },
            )
        if not self.memory.bind_authentication(verification):
            self.logout()
            return self.route_result(
                "rejected",
                "authentication_binding_failed",
                "request_verification",
            )
        return self.execute_account_request()

    def execute_account_request(self):
        if not self.ensure_active():
            return self.expired_result()
        operation = self._pending_operation
        if operation not in ACCOUNT_ROUTES:
            return self.route_result(
                "rejected",
                "no_pending_account_request",
                "request_clarification",
            )
        if self.memory.state not in {
            "INTENT_IDENTIFIED",
            "VERIFYING",
            "COLLECTING_INPUT",
        }:
            self.finish_request()
            return self.route_result(
                "rejected",
                "invalid_execution_state",
                "request_clarification",
            )
        authorization = self.memory.get_authorization()
        if authorization is None:
            return self.request_verification()
        customer_id = authorization["customer_id"]
        token = authorization["session_token"]
        loan_id = self.memory.selected_loan_id
        routes = {
            "emi_status": (self.payment_service.get_emi_status),
            "payment_due": (self.payment_service.get_payment_due),
            "loan_status": (self.loan_service.get_loan_status),
            "outstanding_balance": (self.loan_service.get_outstanding_balance),
            "loan_foreclosure": (self.loan_service.get_foreclosure_information),
        }
        try:
            service_result = routes[operation](
                customer_id,
                token,
                loan_id,
            )
        except (
            sqlite3.Error,
            ValueError,
            TypeError,
            RuntimeError,
            OSError,
        ):
            self.finish_request()
            return self.route_result(
                "error",
                "account_service_unavailable",
                "offer_human_handoff",
            )
        if not self.memory.is_authenticated():
            return self.request_verification()
        status = service_result.get("status")
        if status == "selection_required":
            if not service_result.get("authorized"):
                self.finish_request()
                return self.route_result(
                    "rejected",
                    "authorization_required",
                    "request_verification",
                )
            if self.memory.state != "COLLECTING_INPUT" and not self.memory.transition(
                "COLLECTING_INPUT"
            ):
                self.finish_request()
                return self.route_result(
                    "error",
                    "invalid_selection_state",
                    "request_clarification",
                )
            self._pending_field = "loan_id"
            return self.route_result(
                "selection_required",
                "multiple_loans_found",
                "select_loan",
                service_result.get("data"),
                authorized=True,
            )
        if not service_result.get("authorized"):
            self.finish_request()
            return self.route_result(
                "rejected",
                service_result.get(
                    "reason",
                    "authorization_required",
                ),
                service_result.get(
                    "next_action",
                    "request_verification",
                ),
            )
        if not self.memory.transition("EXECUTING"):
            self.finish_request()
            return self.route_result(
                "error",
                "execution_transition_failed",
                "request_clarification",
            )
        if not self.memory.transition("RESPONDING"):
            self.finish_request()
            return self.route_result(
                "error",
                "response_transition_failed",
                "request_clarification",
            )
        if not self.memory.is_authenticated():
            self.finish_request()
            return self.route_result(
                "rejected",
                "authentication_expired",
                "request_verification",
            )
        result = self.route_result(
            status,
            service_result.get("reason", ""),
            service_result.get(
                "next_action",
                "continue_session",
            ),
            service_result.get("data"),
            authorized=True,
        )
        self.memory.record_turn("success" if status == "success" else "rejected")
        self.finish_request()
        return result

    def submit_loan_selection(self, loan_id):
        if not self.ensure_active():
            return self.expired_result()
        if (
            self.memory.state != "COLLECTING_INPUT"
            or self._pending_field != "loan_id"
            or self._pending_operation not in ACCOUNT_ROUTES
        ):
            return self.route_result(
                "rejected",
                "loan_selection_not_requested",
                "request_clarification",
            )
        if not self.memory.is_authenticated():
            self._pending_field = None
            return self.request_verification()
        try:
            selected = self.memory.select_loan(loan_id)
        except (
            sqlite3.Error,
            ValueError,
            TypeError,
            RuntimeError,
            OSError,
        ):
            selected = False
        if not selected:
            return self.route_result(
                "selection_required",
                "invalid_loan_selection",
                "select_loan",
            )
        self._pending_field = None
        return self.execute_account_request()
