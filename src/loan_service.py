import json
import math
import time
from pathlib import Path

from customer_verification import CustomerVerification
from database_service import DatabaseService
from payment_service import PaymentService

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "business"
VERSION = "1.0"
LOAN_STATUS_MESSAGES = {
    "PENDING": "Loan application is pending.",
    "UNDER_REVIEW": "Loan application is under review.",
    "APPROVED": "Loan application has been approved.",
    "REJECTED": "Loan application has been rejected.",
    "DISBURSED": "Loan has been disbursed.",
    "CLOSED": "Loan account is closed.",
}


class LoanService:
    def __init__(self, database=None, verification=None):
        self.database = database or DatabaseService()
        self.verification = verification or CustomerVerification(database=self.database)
        self.payment_service = PaymentService(
            database=self.database,
            verification=self.verification,
        )

    @staticmethod
    def build_result(
        status,
        reason,
        data=None,
        authorized=False,
        next_action="continue_session",
    ):
        return {
            "loan_service_version": VERSION,
            "status": status,
            "reason": reason,
            "authorized": authorized,
            "data": data,
            "next_action": next_action,
            "can_access_customer_data": authorized,
            "can_modify_database": False,
            "can_execute_financial_action": False,
        }

    @staticmethod
    def valid_amount(value):
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
        )

    def validate_loan_record(self, loan):
        if not isinstance(loan, dict):
            return False
        required_fields = {
            "customer_id",
            "loan_id",
            "loan_type",
            "principal",
            "annual_interest",
            "tenure_months",
            "emi_amount",
            "outstanding_balance",
            "loan_status",
            "payment_status",
        }
        if not required_fields.issubset(loan):
            return False
        for field in (
            "principal",
            "annual_interest",
            "emi_amount",
            "outstanding_balance",
        ):
            if not self.valid_amount(loan[field]):
                return False
        tenure = loan["tenure_months"]
        return isinstance(tenure, int) and not isinstance(tenure, bool) and tenure > 0

    def get_loan_information(
        self,
        customer_id,
        session_token,
        loan_id=None,
    ):
        result = self.payment_service.resolve_loan(
            customer_id,
            session_token,
            loan_id,
        )
        if result["status"] != "success":
            return self.build_result(
                status=result["status"],
                reason=result["reason"],
                data=result["data"],
                authorized=result["authorized"],
                next_action=result["next_action"],
            )
        loan = result["data"]
        if not self.validate_loan_record(loan):
            return self.build_result(
                status="error",
                reason="invalid_loan_record",
                next_action="offer_human_handoff",
            )
        loan_status = str(loan["loan_status"]).upper()
        status_message = LOAN_STATUS_MESSAGES.get(
            loan_status,
            "Loan status requires lender verification.",
        )
        disbursement_confirmed = loan_status == "DISBURSED"
        data = {
            "customer_id": loan["customer_id"],
            "loan_id": loan["loan_id"],
            "loan_type": loan["loan_type"],
            "currency": "INR",
            "principal": loan["principal"],
            "annual_interest_rate": loan["annual_interest"],
            "tenure_months": loan["tenure_months"],
            "emi_amount": loan["emi_amount"],
            "outstanding_balance": (
                loan["outstanding_balance"]
                if disbursement_confirmed or loan_status == "CLOSED"
                else None
            ),
            "loan_status": loan_status,
            "status_message": status_message,
            "payment_status": loan["payment_status"],
            "disbursement_confirmed": disbursement_confirmed,
            "foreclosure_quote_available": False,
            "data_source": "synthetic_sqlite_database",
        }
        return self.build_result(
            status="success",
            reason="loan_information_retrieved",
            data=data,
            authorized=True,
        )

    def get_loan_status(
        self,
        customer_id,
        session_token,
        loan_id=None,
    ):
        result = self.get_loan_information(
            customer_id,
            session_token,
            loan_id,
        )
        if result["status"] == "success":
            data = result["data"]
            result["reason"] = "loan_status_retrieved"
            result["data"] = {
                "customer_id": data["customer_id"],
                "loan_id": data["loan_id"],
                "loan_type": data["loan_type"],
                "loan_status": data["loan_status"],
                "status_message": data["status_message"],
                "disbursement_confirmed": (data["disbursement_confirmed"]),
                "data_source": data["data_source"],
            }
        return result

    def get_outstanding_balance(
        self,
        customer_id,
        session_token,
        loan_id=None,
    ):
        result = self.get_loan_information(
            customer_id,
            session_token,
            loan_id,
        )
        if result["status"] != "success":
            return result
        data = result["data"]
        if data["outstanding_balance"] is None:
            return self.build_result(
                status="unavailable",
                reason="outstanding_balance_not_available",
                authorized=True,
            )
        return self.build_result(
            status="success",
            reason="outstanding_balance_retrieved",
            data={
                "customer_id": data["customer_id"],
                "loan_id": data["loan_id"],
                "currency": "INR",
                "outstanding_balance": data["outstanding_balance"],
                "loan_status": data["loan_status"],
                "is_foreclosure_quote": False,
                "data_source": data["data_source"],
            },
            authorized=True,
        )

    def get_foreclosure_information(
        self,
        customer_id,
        session_token,
        loan_id=None,
    ):
        result = self.get_outstanding_balance(
            customer_id,
            session_token,
            loan_id,
        )
        if result["status"] != "success":
            return result
        data = result["data"]
        data["foreclosure_quote_available"] = False
        data["foreclosure_amount"] = None
        data["requires_lender_verification"] = True
        return self.build_result(
            status="success",
            reason="foreclosure_information_only",
            data=data,
            authorized=True,
            next_action="offer_human_handoff",
        )


def main():
    print("=" * 65)
    print("FINVOICE AI - LOAN SERVICE V1.0")
    print("=" * 65)
    start = time.perf_counter()
    simulated_time = [1000.0]
    database = DatabaseService()
    verification = CustomerVerification(
        database=database,
        clock=lambda: simulated_time[0],
    )
    service = LoanService(
        database=database,
        verification=verification,
    )
    results = []

    def check(name, passed):
        passed = bool(passed)
        results.append(
            {
                "test": name,
                "passed": passed,
            }
        )
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    rejected = service.get_loan_information("C1001", None)
    check(
        "Unauthenticated loan access rejected",
        rejected["status"] == "rejected",
    )
    check(
        "Unauthenticated response contains no data",
        rejected["data"] is None,
    )
    auth = verification.verify("C1001", "4821")
    token = auth["session_token"]
    personal = service.get_loan_information("C1001", token)
    data = personal["data"]
    check(
        "Authenticated loan retrieval",
        personal["status"] == "success",
    )
    check(
        "Correct customer ID",
        data["customer_id"] == "C1001",
    )
    check(
        "Correct loan ID",
        data["loan_id"] == "L1001",
    )
    check(
        "Correct loan type",
        data["loan_type"] == "Personal",
    )
    check(
        "Correct principal",
        data["principal"] == 100000,
    )
    check(
        "Correct annual interest rate",
        data["annual_interest_rate"] == 12,
    )
    check(
        "Correct loan tenure",
        data["tenure_months"] == 24,
    )
    check(
        "Correct EMI amount",
        abs(data["emi_amount"] - 4707.35) < 0.01,
    )
    check(
        "Correct outstanding balance",
        data["outstanding_balance"] == 85000,
    )
    check(
        "Disbursement confirmed",
        data["disbursement_confirmed"] is True,
    )
    status = service.get_loan_status("C1001", token)
    check(
        "Loan status retrieval",
        status["data"]["loan_status"] == "DISBURSED",
    )
    check(
        "Status-only response minimizes financial data",
        "principal" not in status["data"]
        and "outstanding_balance" not in status["data"],
    )
    balance = service.get_outstanding_balance("C1001", token)
    check(
        "Outstanding balance retrieval",
        balance["data"]["outstanding_balance"] == 85000,
    )
    foreclosure = service.get_foreclosure_information("C1001", token)
    check(
        "Foreclosure information retrieved",
        foreclosure["status"] == "success",
    )
    check(
        "Unverified foreclosure quote prevented",
        foreclosure["data"]["foreclosure_amount"] is None,
    )
    check(
        "Lender verification required",
        foreclosure["data"]["requires_lender_verification"],
    )
    check(
        "Cross-customer access rejected",
        service.get_loan_information("C1002", token)["status"] == "rejected",
    )
    check(
        "Cross-customer loan access rejected",
        service.get_loan_information("C1001", token, "L1002")["status"] == "not_found",
    )
    check(
        "Unknown loan rejected",
        service.get_loan_information("C1001", token, "L9999")["status"] == "not_found",
    )
    check(
        "Invalid token rejected",
        service.get_loan_information("C1001", "invalid-token")["status"] == "rejected",
    )
    auth = verification.verify("C1002", "7359")
    token2 = auth["session_token"]
    gold = service.get_loan_information("C1002", token2)
    check(
        "Gold loan retrieval",
        gold["data"]["loan_type"] == "Gold",
    )
    check(
        "Gold loan outstanding balance",
        gold["data"]["outstanding_balance"] == 42000,
    )
    check(
        "Previous customer token invalidated",
        service.get_loan_information("C1001", token)["status"] == "rejected",
    )
    auth = verification.verify("C1004", "8517")
    token4 = auth["session_token"]
    approved = service.get_loan_information("C1004", token4)
    check(
        "Approved loan status retrieved",
        approved["data"]["loan_status"] == "APPROVED",
    )
    check(
        "Approved loan not marked disbursed",
        approved["data"]["disbursement_confirmed"] is False,
    )
    check(
        "Undisbursed balance not disclosed",
        approved["data"]["outstanding_balance"] is None,
    )
    check(
        "Undisbursed balance unavailable",
        service.get_outstanding_balance("C1004", token4)["status"] == "unavailable",
    )
    auth = verification.verify("C1005", "6438")
    token5 = auth["session_token"]
    under_review = service.get_loan_information("C1005", token5)
    check(
        "Under-review loan status retrieved",
        under_review["data"]["loan_status"] == "UNDER_REVIEW",
    )
    check(
        "Under-review loan not marked disbursed",
        not under_review["data"]["disbursement_confirmed"],
    )
    check(
        "Missing loan fields rejected",
        not service.validate_loan_record({}),
    )
    check(
        "Negative financial amount rejected",
        not service.valid_amount(-100),
    )
    check(
        "NaN financial amount rejected",
        not service.valid_amount(float("nan")),
    )
    check(
        "Infinite financial amount rejected",
        not service.valid_amount(float("inf")),
    )
    check(
        "Boolean financial amount rejected",
        not service.valid_amount(True),
    )
    check(
        "Database modification disabled",
        personal["can_modify_database"] is False,
    )
    check(
        "Financial transaction disabled",
        personal["can_execute_financial_action"] is False,
    )
    simulated_time[0] += 300
    check(
        "Expired session rejected",
        service.get_loan_information("C1005", token5)["status"] == "rejected",
    )
    auth = verification.verify("C1001", "4821")
    logout_token = auth["session_token"]
    verification.logout()
    check(
        "Logged-out session rejected",
        service.get_loan_information("C1001", logout_token)["status"] == "rejected",
    )
    passed = sum(item["passed"] for item in results)
    total = len(results)
    report = {
        "project": "FinVoice AI",
        "task": "06.5",
        "component": "Loan Status and Outstanding Balance Service",
        "version": VERSION,
        "configuration": {
            "authentication_required": True,
            "database_read_only": True,
            "synthetic_data": True,
            "foreclosure_execution_enabled": False,
            "financial_transactions_enabled": False,
        },
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "success_rate": round(passed / total * 100, 2),
            "execution_time_seconds": round(time.perf_counter() - start, 6),
            "approved": passed == total,
        },
        "examples": {
            "personal_loan": personal,
            "gold_loan": gold,
            "approved_loan": approved,
            "under_review_loan": under_review,
            "outstanding_balance": balance,
            "foreclosure_information": foreclosure,
        },
        "results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "loan_service_report.json"
    report_path.write_text(
        json.dumps(report, indent=4, allow_nan=False),
        encoding="utf-8",
    )
    print("\nTEST SUMMARY")
    print(json.dumps(report["summary"], indent=4))
    print(f"\nReport saved: {report_path}")
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
