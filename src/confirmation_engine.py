import hmac
import secrets
import time
from copy import deepcopy

from emi_calculator import EMICalculator
from financial_input_handler import FinancialInputHandler

VERSION = "1.0"
CONFIRMATION_TTL = 120
REQUIRED_FIELDS = (
    "principal",
    "annual_interest",
    "tenure_months",
)
AFFIRMATIVE = {
    "yes",
    "y",
    "confirm",
    "i confirm",
    "\u0939\u093e\u0901",
    "\u0939\u093e\u0902",
    "\u0939\u093e",
    "\u091c\u0940 \u0939\u093e\u0901",
    "\u09b9\u09cd\u09af\u09be\u0981",
    "\u09b9\u09cd\u09af\u09be",
}
NEGATIVE = {
    "no",
    "n",
    "cancel",
    "stop",
    "\u0928\u0939\u0940\u0902",
    "\u0928\u0939\u0940",
    "\u0930\u0926\u094d\u0926",
    "\u09a8\u09be",
    "\u09ac\u09be\u09a4\u09bf\u09b2",
}


class ConfirmationEngine:
    def __init__(self, clock=None):
        self.clock = clock or time.monotonic
        self.handler = FinancialInputHandler()
        self.calculator = EMICalculator()
        self.pending = None

    @staticmethod
    def result(status, reason, data=None):
        return {
            "version": VERSION,
            "status": status,
            "reason": reason,
            "data": data,
            "can_execute_financial_action": False,
        }

    def interpret(self, text):
        text = self.handler.normalize(text)
        text = text.rstrip(".!?").strip()
        if text in AFFIRMATIVE:
            return "confirmed"
        if text in NEGATIVE:
            return "cancelled"
        return "unclear"

    def missing_fields(self, slots):
        if not isinstance(slots, dict):
            return list(REQUIRED_FIELDS)
        return [
            field
            for field in REQUIRED_FIELDS
            if field not in slots or slots[field] is None
        ]

    def prepare_emi(self, session_id, slots):
        self.pending = None
        if not isinstance(session_id, str) or not session_id or len(session_id) > 128:
            return self.result("rejected", "invalid_session")
        missing = self.missing_fields(slots)
        if missing:
            return self.result(
                "collecting_input",
                "missing_parameters",
                {"missing_fields": missing},
            )
        try:
            principal, interest, tenure = self.calculator.validate_inputs(
                slots["principal"],
                slots["annual_interest"],
                slots["tenure_months"],
            )
        except (ValueError, TypeError, ArithmeticError):
            return self.result("rejected", "invalid_parameters")
        parameters = {
            "principal": float(principal),
            "annual_interest": float(interest),
            "tenure_months": tenure,
        }
        token = secrets.token_urlsafe(32)
        self.pending = {
            "session_id": session_id,
            "token": token,
            "parameters": deepcopy(parameters),
            "expires_at": (self.clock() + CONFIRMATION_TTL),
        }
        return self.result(
            "confirmation_required",
            "emi_prepared",
            {
                "parameters": deepcopy(parameters),
                "confirmation_token": token,
                "expires_in_seconds": CONFIRMATION_TTL,
            },
        )

    def confirm(self, session_id, token, answer):
        if self.pending is None:
            return self.result("rejected", "no_pending_request")
        pending = self.pending
        if self.clock() >= pending["expires_at"]:
            self.pending = None
            return self.result("rejected", "confirmation_expired")
        if session_id != pending["session_id"]:
            return self.result("rejected", "session_mismatch")
        if (
            not isinstance(token, str)
            or not token.isascii()
            or len(token) > 128
            or not hmac.compare_digest(token, pending["token"])
        ):
            return self.result("rejected", "invalid_confirmation_token")
        decision = self.interpret(answer)
        if decision == "unclear":
            return self.result(
                "confirmation_required",
                "unclear_confirmation",
            )
        self.pending = None
        if decision == "cancelled":
            return self.result("cancelled", "customer_cancelled")
        parameters = pending["parameters"]
        try:
            calculation = self.calculator.calculate(
                parameters["principal"],
                parameters["annual_interest"],
                parameters["tenure_months"],
                include_schedule=False,
            )
        except (ValueError, TypeError, ArithmeticError):
            return self.result("error", "calculation_failed")
        return self.result(
            "success",
            "emi_calculated",
            calculation,
        )

    def cancel(self):
        self.pending = None
        return self.result("cancelled", "pending_request_cleared")
