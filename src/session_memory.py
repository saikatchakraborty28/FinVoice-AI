import math
import time
import uuid
from collections import deque
from copy import deepcopy

from customer_verification import CustomerVerification

VERSION = "1.0"
SESSION_TIMEOUT = 300
MAX_HISTORY = 20
LANGUAGES = {"en", "hi", "bn"}
INTENTS = {
    "greeting",
    "personal_loan",
    "gold_loan",
    "loan_eligibility",
    "interest_rate",
    "emi_calculation",
    "emi_status",
    "payment_due",
    "loan_status",
    "loan_documents",
    "loan_foreclosure",
    "complaint",
    "human_agent",
    "goodbye",
    "out_of_scope",
    "clarification_required",
}
ALLOWED_TRANSITIONS = {
    "IDLE": {
        "INTENT_IDENTIFIED",
        "ENDED",
    },
    "INTENT_IDENTIFIED": {
        "VERIFYING",
        "COLLECTING_INPUT",
        "AWAITING_CONFIRMATION",
        "EXECUTING",
        "RESPONDING",
        "IDLE",
        "ENDED",
    },
    "VERIFYING": {
        "COLLECTING_INPUT",
        "AWAITING_CONFIRMATION",
        "EXECUTING",
        "RESPONDING",
        "IDLE",
        "ENDED",
    },
    "COLLECTING_INPUT": {
        "VERIFYING",
        "AWAITING_CONFIRMATION",
        "EXECUTING",
        "RESPONDING",
        "IDLE",
        "ENDED",
    },
    "AWAITING_CONFIRMATION": {
        "EXECUTING",
        "RESPONDING",
        "IDLE",
        "ENDED",
    },
    "EXECUTING": {
        "RESPONDING",
        "IDLE",
        "ENDED",
    },
    "RESPONDING": {
        "IDLE",
        "ENDED",
    },
    "ENDED": set(),
}
ALLOWED_SLOTS = {
    "principal",
    "annual_interest",
    "tenure_months",
    "loan_id",
}
HISTORY_STATUSES = {
    "success",
    "rejected",
    "fallback",
    "cancelled",
    "error",
    "pending",
}


class SessionMemory:
    def __init__(self, verification=None, clock=None):
        self.verification = verification or CustomerVerification()
        self.clock = clock or time.monotonic
        self.history = deque(maxlen=MAX_HISTORY)
        self.reset()

    def reset(self):
        self.verification.logout()
        self.session_id = uuid.uuid4().hex
        self.state = "IDLE"
        self.active = True
        self.created_at = self.clock()
        self.last_activity = self.created_at
        self.language = "en"
        self.current_intent = None
        self.previous_intent = None
        self.customer_id = None
        self._session_token = None
        self.selected_loan_id = None
        self.slots = {}
        self.history.clear()
        self.turn_count = 0

    def ensure_active(self):
        if not self.active:
            return False
        elapsed = self.clock() - self.last_activity
        if elapsed >= SESSION_TIMEOUT:
            self.end_session()
            return False
        return True

    def touch(self):
        if not self.ensure_active():
            return False
        self.last_activity = self.clock()
        return True

    def transition(self, new_state):
        if not self.ensure_active():
            return False
        if not isinstance(new_state, str):
            return False
        if new_state not in ALLOWED_TRANSITIONS[self.state]:
            return False
        if new_state == "ENDED":
            self.end_session()
            return True
        self.state = new_state
        self.touch()
        return True

    def set_language(self, language):
        if (
            not self.ensure_active()
            or not isinstance(language, str)
            or language not in LANGUAGES
        ):
            return False
        self.language = language
        self.touch()
        return True

    def begin_intent(self, intent):
        if not self.ensure_active():
            return False
        if not isinstance(intent, str) or intent not in INTENTS or self.state != "IDLE":
            return False
        self.previous_intent = self.current_intent
        self.current_intent = intent
        self.slots.clear()
        return self.transition("INTENT_IDENTIFIED")

    def bind_authentication(self, verification_result):
        if not self.ensure_active():
            return False
        self.clear_account_context()
        if not isinstance(verification_result, dict):
            return False
        if verification_result.get("verified") is not True:
            return False
        customer_id = verification_result.get("customer_id")
        token = verification_result.get("session_token")
        if not self.verification.authorize(token, customer_id):
            return False
        self.customer_id = customer_id
        self._session_token = token
        self.touch()
        return True

    def clear_account_context(self):
        self.customer_id = None
        self._session_token = None
        self.selected_loan_id = None
        self.slots.clear()

    def is_authenticated(self):
        if not self.ensure_active():
            return False
        if not self.customer_id or not self._session_token:
            return False
        authorized = self.verification.authorize(
            self._session_token,
            self.customer_id,
        )
        if not authorized:
            self.clear_account_context()
        return authorized

    def get_authorization(self):
        if not self.is_authenticated():
            return None
        return {
            "customer_id": self.customer_id,
            "session_token": self._session_token,
        }

    def logout(self):
        self.verification.logout()
        self.clear_account_context()
        self.current_intent = None
        self.previous_intent = None
        self.history.clear()
        if self.ensure_active():
            self.state = "IDLE"
            self.touch()

    @staticmethod
    def valid_loan_id(loan_id):
        return (
            isinstance(loan_id, str)
            and 1 <= len(loan_id) <= 50
            and loan_id.isascii()
            and loan_id.isalnum()
        )

    def select_loan(self, loan_id):
        if not self.is_authenticated():
            return False
        if not self.valid_loan_id(loan_id):
            return False
        loan_id = loan_id.upper()
        loan = self.verification.database.get_loan(
            self.customer_id,
            loan_id,
        )
        if loan is None:
            return False
        self.selected_loan_id = loan_id
        self.touch()
        return True

    def set_slot(self, name, value):
        if not self.ensure_active():
            return False
        if (
            not isinstance(name, str)
            or name not in ALLOWED_SLOTS
            or self.state != "COLLECTING_INPUT"
        ):
            return False
        if name == "loan_id":
            if not self.select_loan(value):
                return False
            value = self.selected_loan_id
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False
            try:
                finite = math.isfinite(value)
            except OverflowError:
                return False
            if not finite:
                return False
            if name == "principal":
                if not 1000 <= value <= 100000000:
                    return False
            elif name == "annual_interest":
                if not 0 <= value <= 60:
                    return False
            elif name == "tenure_months":
                if not 1 <= value <= 360:
                    return False
                if value != int(value):
                    return False
                value = int(value)
        self.slots[name] = value
        self.touch()
        return True

    def get_slots(self):
        if not self.ensure_active():
            return {}
        if "loan_id" in self.slots:
            self.is_authenticated()
        return deepcopy(self.slots)

    def record_turn(self, status):
        if not self.ensure_active():
            return False
        if not isinstance(status, str) or status not in HISTORY_STATUSES:
            return False
        self.turn_count += 1
        self.history.append(
            {
                "turn_id": self.turn_count,
                "intent": self.current_intent,
                "language": self.language,
                "status": status,
            }
        )
        self.touch()
        return True

    def get_context(self):
        self.ensure_active()
        authenticated = self.is_authenticated()
        return {
            "session_memory_version": VERSION,
            "session_id": self.session_id,
            "active": self.active,
            "state": self.state,
            "language": self.language,
            "current_intent": self.current_intent,
            "previous_intent": self.previous_intent,
            "authenticated": authenticated,
            "loan_selected": (self.selected_loan_id is not None),
            "stored_slot_names": sorted(self.slots),
            "turn_count": self.turn_count,
            "history": deepcopy(list(self.history)),
        }

    def finish_intent(self):
        if not self.ensure_active():
            return False
        self.slots.clear()
        if self.state == "IDLE":
            return True
        return self.transition("IDLE")

    def end_session(self):
        self.verification.logout()
        self.clear_account_context()
        self.current_intent = None
        self.previous_intent = None
        self.history.clear()
        self.state = "ENDED"
        self.active = False
