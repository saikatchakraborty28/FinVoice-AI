import sqlite3

from account_intent_router import AccountIntentRouter

VERSION = "1.0"
FINANCIAL_FIELDS = (
    "principal",
    "annual_interest",
    "tenure_months",
)
LANGUAGES = {"en", "hi", "bn"}


class FinancialWorkflowRouter(AccountIntentRouter):
    @staticmethod
    def workflow_result(
        status,
        reason,
        next_action="continue_session",
        data=None,
        authorized=False,
        modified=False,
    ):
        return {
            "workflow_version": VERSION,
            "status": status,
            "reason": reason,
            "next_action": next_action,
            "data": data,
            "authorized": authorized,
            "can_access_customer_data": authorized,
            "can_modify_database": False,
            "database_modified": modified,
            "can_execute_financial_action": False,
        }

    def start_workflow(self, intent, language="en"):
        if not self.ensure_active():
            return self.expired_result()
        if intent not in ("emi_calculation", "complaint"):
            return self.workflow_result(
                "rejected",
                "unsupported_workflow",
                "request_clarification",
            )
        if language not in LANGUAGES:
            return self.workflow_result(
                "rejected",
                "unsupported_language",
                "request_clarification",
            )
        self.finish_request()
        self.memory.set_language(language)
        if not self.memory.begin_intent(intent):
            return self.workflow_result(
                "error",
                "intent_initialization_failed",
                "request_clarification",
            )
        self._pending_operation = intent
        if intent == "complaint":
            if not self.memory.is_authenticated():
                return self.request_verification()
            return self.collect_complaint()
        return self.collect_emi_parameter()

    def collect_emi_parameter(self):
        if not self.ensure_active():
            return self.expired_result()
        if self._pending_operation != "emi_calculation":
            return self.workflow_result(
                "rejected",
                "no_pending_emi_request",
                "request_clarification",
            )
        slots = self.memory.get_slots()
        missing = [field for field in FINANCIAL_FIELDS if field not in slots]
        if not missing:
            return self.prepare_emi_confirmation()
        if self.memory.state != "COLLECTING_INPUT" and not self.memory.transition(
            "COLLECTING_INPUT"
        ):
            self.finish_request()
            return self.workflow_result(
                "error",
                "invalid_collection_state",
                "request_clarification",
            )
        self._pending_field = missing[0]
        return self.workflow_result(
            "collecting_input",
            "financial_parameter_required",
            "request_financial_input",
            {"field": self._pending_field},
        )

    def submit_financial_input(self, text):
        if not self.ensure_active():
            return self.expired_result()
        if (
            self._pending_operation != "emi_calculation"
            or self.memory.state != "COLLECTING_INPUT"
            or self._pending_field not in FINANCIAL_FIELDS
        ):
            return self.workflow_result(
                "rejected",
                "financial_input_not_requested",
                "request_clarification",
            )
        field = self._pending_field
        try:
            parsed = self.input_handler.parse(
                field,
                text,
            )
        except (
            ValueError,
            TypeError,
            ArithmeticError,
        ):
            parsed = {"valid": False}
        if not parsed.get("valid"):
            return self.workflow_result(
                "collecting_input",
                "invalid_financial_input",
                "request_financial_input",
                {"field": field},
            )
        if not self.memory.set_slot(
            field,
            parsed["value"],
        ):
            return self.workflow_result(
                "collecting_input",
                "financial_parameter_rejected",
                "request_financial_input",
                {"field": field},
            )
        return self.collect_emi_parameter()

    def prepare_emi_confirmation(self):
        if not self.ensure_active():
            return self.expired_result()
        if (
            self._pending_operation != "emi_calculation"
            or self.memory.state != "COLLECTING_INPUT"
        ):
            return self.workflow_result(
                "rejected",
                "invalid_confirmation_state",
                "request_clarification",
            )
        prepared = self.confirmation.prepare_emi(
            self.memory.session_id,
            self.memory.get_slots(),
        )
        if prepared["status"] != "confirmation_required":
            self.finish_request()
            return self.workflow_result(
                "rejected",
                "emi_preparation_failed",
                "request_clarification",
            )
        if not self.memory.transition("AWAITING_CONFIRMATION"):
            self.finish_request()
            return self.workflow_result(
                "error",
                "confirmation_transition_failed",
                "request_clarification",
            )
        self._confirmation_token = prepared["data"]["confirmation_token"]
        self._pending_field = None
        return self.workflow_result(
            "confirmation_required",
            "emi_prepared",
            "request_confirmation",
            {
                "parameters": prepared["data"]["parameters"],
                "expires_in_seconds": prepared["data"]["expires_in_seconds"],
            },
        )

    def submit_credentials(self, customer_id, pin):
        if self._pending_operation != "complaint":
            return super().submit_credentials(
                customer_id,
                pin,
            )
        if not self.ensure_active():
            return self.expired_result()
        if self.memory.state != "VERIFYING":
            return self.workflow_result(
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
            return self.workflow_result(
                "error",
                "verification_service_unavailable",
                "offer_human_handoff",
            )
        if not verification.get("verified"):
            self.memory.clear_account_context()
            if verification.get("locked"):
                self.finish_request()
                return self.workflow_result(
                    "rejected",
                    "verification_locked",
                    "offer_human_handoff",
                )
            return self.workflow_result(
                "verification_required",
                "verification_failed",
                "request_verification",
                {
                    "remaining_attempts": verification.get("remaining_attempts", 0),
                },
            )
        if not self.memory.bind_authentication(verification):
            self.logout()
            return self.workflow_result(
                "rejected",
                "authentication_binding_failed",
                "request_clarification",
            )
        return self.collect_complaint()

    def collect_complaint(self):
        if not self.ensure_active():
            return self.expired_result()
        if self._pending_operation != "complaint":
            return self.workflow_result(
                "rejected",
                "no_pending_complaint",
                "request_clarification",
            )
        if not self.memory.is_authenticated():
            return self.request_verification()
        if self.memory.state != "COLLECTING_INPUT" and not self.memory.transition(
            "COLLECTING_INPUT"
        ):
            self.finish_request()
            return self.workflow_result(
                "error",
                "invalid_complaint_state",
                "request_clarification",
            )
        self._pending_field = "complaint_description"
        return self.workflow_result(
            "collecting_input",
            "complaint_description_required",
            "request_complaint_description",
        )

    def submit_complaint_description(self, text):
        if not self.ensure_active():
            return self.expired_result()
        if (
            self._pending_operation != "complaint"
            or self.memory.state != "COLLECTING_INPUT"
            or self._pending_field != "complaint_description"
        ):
            return self.workflow_result(
                "rejected",
                "complaint_description_not_requested",
                "request_clarification",
            )
        authorization = self.memory.get_authorization()
        if authorization is None:
            self.clear_pending()
            self._pending_operation = "complaint"
            return self.request_verification()
        prepared = self.complaint_service.prepare_complaint(
            authorization["customer_id"],
            authorization["session_token"],
            text,
        )
        if prepared["status"] != "confirmation_required":
            return self.workflow_result(
                "collecting_input",
                prepared["reason"],
                "request_complaint_description",
            )
        if not self.memory.transition("AWAITING_CONFIRMATION"):
            self.finish_request()
            return self.workflow_result(
                "error",
                "confirmation_transition_failed",
                "request_clarification",
            )
        self._confirmation_token = prepared["data"]["confirmation_token"]
        self._pending_field = None
        return self.workflow_result(
            "confirmation_required",
            "complaint_prepared",
            "request_confirmation",
            {
                "description": prepared["data"]["description"],
                "expires_in_seconds": prepared["data"]["expires_in_seconds"],
            },
            authorized=True,
        )

    def submit_confirmation(self, answer):
        if not self.ensure_active():
            return self.expired_result()
        if (
            self.memory.state != "AWAITING_CONFIRMATION"
            or self._confirmation_token is None
            or self._pending_operation not in ("emi_calculation", "complaint")
        ):
            return self.workflow_result(
                "rejected",
                "confirmation_not_requested",
                "request_clarification",
            )
        operation = self._pending_operation
        authorization = None
        if operation == "complaint":
            authorization = self.memory.get_authorization()
            if authorization is None:
                self.finish_request()
                return self.workflow_result(
                    "rejected",
                    "authentication_expired",
                    "restart_request",
                )
        decision = self.confirmation.interpret(answer)
        if decision == "unclear":
            return self.workflow_result(
                "confirmation_required",
                "ambiguous_confirmation",
                "request_confirmation",
            )
        if decision == "cancelled":
            return self.cancel_current_request()
        if decision != "confirmed":
            self.finish_request()
            return self.workflow_result(
                "rejected",
                "invalid_confirmation",
                "request_clarification",
            )
        if not self.memory.transition("EXECUTING"):
            self.finish_request()
            return self.workflow_result(
                "error",
                "execution_transition_failed",
                "request_clarification",
            )
        try:
            if operation == "emi_calculation":
                result = self.confirmation.confirm(
                    self.memory.session_id,
                    self._confirmation_token,
                    answer,
                )
            else:
                result = self.complaint_service.confirm_complaint(
                    authorization["customer_id"],
                    authorization["session_token"],
                    self._confirmation_token,
                    confirmed=True,
                )
        except (
            sqlite3.Error,
            ValueError,
            TypeError,
            RuntimeError,
            OSError,
            ArithmeticError,
        ):
            self.finish_request()
            return self.workflow_result(
                "error",
                "workflow_execution_failed",
                "offer_human_handoff",
            )
        status = result["status"]
        modified = result.get("database_modified", False)
        if operation == "complaint" and not self.memory.is_authenticated():
            self.finish_request()
            return self.workflow_result(
                "rejected",
                "authentication_expired",
                "restart_request",
                modified=modified,
            )
        self.memory.transition("RESPONDING")
        self.memory.record_turn(
            "success" if status in ("success", "duplicate") else "rejected"
        )
        response = self.workflow_result(
            status,
            result["reason"],
            data=result.get("data"),
            authorized=(
                operation == "complaint" and status in ("success", "duplicate")
            ),
            modified=modified,
        )
        self.finish_request()
        return response
