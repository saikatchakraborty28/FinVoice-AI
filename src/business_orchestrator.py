import time

from complaint_recognizer import ComplaintRecognizer
from complaint_service import ComplaintService
from confirmation_engine import ConfirmationEngine
from customer_verification import CustomerVerification
from database_service import DatabaseService
from emi_calculator import EMICalculator
from financial_input_handler import FinancialInputHandler
from loan_service import LoanService
from payment_service import PaymentService
from session_memory import SessionMemory

VERSION = "1.0"
ACCOUNT_INTENTS = {
    "emi_status",
    "payment_due",
    "loan_status",
    "loan_foreclosure",
    "complaint",
}
BUSINESS_INTENTS = ACCOUNT_INTENTS | {
    "emi_calculation",
}
SUPPORTED_LANGUAGES = {"en", "hi", "bn"}


class BusinessOrchestrator:
    def __init__(
        self,
        database=None,
        clock=None,
        date_provider=None,
    ):
        start = time.perf_counter()
        self.clock = clock or time.monotonic
        self.database = database or DatabaseService()
        self.verification = CustomerVerification(
            database=self.database,
            clock=self.clock,
        )
        self.memory = SessionMemory(
            verification=self.verification,
            clock=self.clock,
        )
        self.emi_calculator = EMICalculator()
        self.input_handler = FinancialInputHandler()
        self.confirmation = ConfirmationEngine(
            clock=self.clock,
        )
        self.payment_service = PaymentService(
            database=self.database,
            verification=self.verification,
            date_provider=date_provider,
        )
        self.loan_service = LoanService(
            database=self.database,
            verification=self.verification,
        )
        self.complaint_service = ComplaintService(
            database=self.database,
            verification=self.verification,
        )
        self.complaint_recognizer = ComplaintRecognizer()
        self._confirmation_token = None
        self._pending_field = None
        self._pending_operation = None
        self.initialization_time = time.perf_counter() - start

    @staticmethod
    def result(
        status,
        reason,
        next_action="continue_session",
        data=None,
    ):
        return {
            "orchestrator_version": VERSION,
            "status": status,
            "reason": reason,
            "next_action": next_action,
            "data": data,
            "can_execute_financial_action": False,
        }

    def clear_pending(self):
        self.confirmation.cancel()
        self.complaint_service.cancel_pending()
        self._confirmation_token = None
        self._pending_field = None
        self._pending_operation = None

    def ensure_active(self):
        if not self.memory.ensure_active():
            self.clear_pending()
            return False
        return True

    def cancel_current_request(self):
        self.clear_pending()
        if not self.ensure_active():
            return self.result(
                "ended",
                "session_expired",
                "end_session",
            )
        self.memory.finish_intent()
        return self.result(
            "cancelled",
            "request_cancelled",
        )

    def logout(self):
        self.clear_pending()
        self.memory.logout()
        return self.result(
            "success",
            "customer_logged_out",
        )

    def end_session(self):
        self.clear_pending()
        self.memory.end_session()
        return self.result(
            "ended",
            "session_ended",
            "end_session",
        )

    def reset_session(self):
        self.clear_pending()
        self.memory.reset()
        return self.result(
            "success",
            "session_reset",
        )

    def get_context(self):
        self.ensure_active()
        context = self.memory.get_context()
        context.update(
            {
                "orchestrator_version": VERSION,
                "pending_operation": self._pending_operation,
                "pending_field": self._pending_field,
                "confirmation_pending": (self._confirmation_token is not None),
                "can_execute_financial_action": False,
            }
        )
        return context

    def get_health_status(self):
        return {
            "orchestrator_version": VERSION,
            "database_initialized": (self.database is not None),
            "shared_database": all(
                (
                    self.verification.database is self.database,
                    self.payment_service.database is self.database,
                    self.loan_service.database is self.database,
                    self.complaint_service.database is self.database,
                )
            ),
            "shared_authentication": all(
                (
                    self.memory.verification is self.verification,
                    self.payment_service.verification is self.verification,
                    self.loan_service.verification is self.verification,
                    self.complaint_service.verification is self.verification,
                )
            ),
            "session_active": self.ensure_active(),
            "supported_languages": sorted(SUPPORTED_LANGUAGES),
            "business_intents": sorted(BUSINESS_INTENTS),
            "initialization_time_seconds": round(self.initialization_time, 6),
            "financial_transactions_enabled": False,
        }
