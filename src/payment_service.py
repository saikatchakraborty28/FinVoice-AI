import json
import time
from datetime import date, timedelta
from pathlib import Path

from customer_verification import CustomerVerification
from database_service import DatabaseService

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "business"
VERSION = "1.0"


class PaymentService:
    def __init__(
        self,
        database=None,
        verification=None,
        date_provider=None,
    ):
        self.database = database or DatabaseService()
        self.verification = verification or CustomerVerification(database=self.database)
        self.date_provider = date_provider or date.today

    @staticmethod
    def build_result(
        status,
        reason,
        data=None,
        authorized=False,
        next_action="continue_session",
    ):
        return {
            "payment_service_version": VERSION,
            "status": status,
            "reason": reason,
            "authorized": authorized,
            "data": data,
            "next_action": next_action,
            "can_access_customer_data": authorized,
            "can_modify_database": False,
            "can_execute_financial_action": False,
        }

    def resolve_loan(
        self,
        customer_id,
        session_token,
        loan_id=None,
    ):
        if not self.verification.authorize(session_token, customer_id):
            return self.build_result(
                status="rejected",
                reason="authorization_required",
                next_action="request_verification",
            )
        try:
            if loan_id is not None:
                loan = self.database.get_loan(customer_id, loan_id)
                if loan is None:
                    return self.build_result(
                        status="not_found",
                        reason="loan_not_found",
                        authorized=True,
                    )
                return self.build_result(
                    status="success",
                    reason="loan_retrieved",
                    data=loan,
                    authorized=True,
                )
            loans = self.database.get_customer_loans(customer_id)
        except (ValueError, TypeError):
            return self.build_result(
                status="rejected",
                reason="invalid_identifier",
                next_action="request_clarification",
            )
        if not loans:
            return self.build_result(
                status="not_found",
                reason="no_loans_found",
                authorized=True,
            )
        if len(loans) > 1:
            return self.build_result(
                status="selection_required",
                reason="multiple_loans_found",
                data=[
                    {
                        "loan_id": loan["loan_id"],
                        "loan_type": loan["loan_type"],
                    }
                    for loan in loans
                ],
                authorized=True,
                next_action="select_loan",
            )
        return self.build_result(
            status="success",
            reason="loan_retrieved",
            data=loans[0],
            authorized=True,
        )

    @staticmethod
    def calculate_due_information(
        due_date,
        payment_status,
        current_date,
    ):
        payment_status = str(payment_status).upper()
        result = {
            "next_due_date": due_date,
            "days_until_due": None,
            "days_overdue": 0,
            "is_overdue": False,
            "due_status": "UNKNOWN",
        }
        if payment_status == "NOT_STARTED":
            result["due_status"] = "NOT_STARTED"
            return result
        if not due_date:
            result["due_status"] = "NO_DUE_DATE"
            return result
        try:
            parsed_date = date.fromisoformat(due_date)
        except (ValueError, TypeError):
            result["next_due_date"] = None
            result["due_status"] = "INVALID_DUE_DATE"
            return result
        days = (parsed_date - current_date).days
        result["days_until_due"] = days
        if payment_status == "PAID":
            result["due_status"] = "PAYMENT_RECORDED"
        elif payment_status not in {"DUE", "OVERDUE"}:
            result["due_status"] = "UNKNOWN"
        elif days < 0:
            result["due_status"] = "OVERDUE"
            result["days_overdue"] = abs(days)
            result["is_overdue"] = True
        elif days == 0:
            result["due_status"] = "DUE_TODAY"
        else:
            result["due_status"] = "UPCOMING"
        return result

    def get_payment_information(
        self,
        customer_id,
        session_token,
        loan_id=None,
    ):
        result = self.resolve_loan(
            customer_id,
            session_token,
            loan_id,
        )
        if result["status"] != "success":
            return result
        loan = result["data"]
        current_date = self.date_provider()
        due_information = self.calculate_due_information(
            loan["next_due_date"],
            loan["payment_status"],
            current_date,
        )
        payment_data = {
            "customer_id": loan["customer_id"],
            "loan_id": loan["loan_id"],
            "loan_type": loan["loan_type"],
            "currency": "INR",
            "emi_amount": loan["emi_amount"],
            "payment_status": loan["payment_status"],
            "loan_status": loan["loan_status"],
            "as_of_date": current_date.isoformat(),
            "data_source": "synthetic_sqlite_database",
            **due_information,
        }
        return self.build_result(
            status="success",
            reason="payment_information_retrieved",
            data=payment_data,
            authorized=True,
        )

    def get_emi_status(
        self,
        customer_id,
        session_token,
        loan_id=None,
    ):
        result = self.get_payment_information(
            customer_id,
            session_token,
            loan_id,
        )
        if result["status"] == "success":
            result["reason"] = "emi_status_retrieved"
        return result

    def get_payment_due(
        self,
        customer_id,
        session_token,
        loan_id=None,
    ):
        result = self.get_payment_information(
            customer_id,
            session_token,
            loan_id,
        )
        if result["status"] == "success":
            result["reason"] = "payment_due_retrieved"
        return result


def main():
    print("=" * 65)
    print("FINVOICE AI - PAYMENT SERVICE V1.0")
    print("=" * 65)
    start = time.perf_counter()
    simulated_time = [1000.0]
    simulated_date = [date(2026, 12, 8)]
    database = DatabaseService()
    verification = CustomerVerification(
        database=database,
        clock=lambda: simulated_time[0],
    )
    service = PaymentService(
        database=database,
        verification=verification,
        date_provider=lambda: simulated_date[0],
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

    rejected = service.get_payment_information("C1001", None)
    check(
        "Unauthenticated access rejected",
        rejected["status"] == "rejected",
    )
    check(
        "Unauthenticated response contains no customer data",
        rejected["data"] is None,
    )
    check(
        "Verification requested",
        rejected["next_action"] == "request_verification",
    )
    auth = verification.verify("C1001", "4821")
    token = auth["session_token"]
    paid = service.get_emi_status("C1001", token)
    check(
        "Authenticated EMI retrieval",
        paid["status"] == "success",
    )
    check(
        "Correct customer identity",
        paid["data"]["customer_id"] == "C1001",
    )
    check(
        "Correct loan identity",
        paid["data"]["loan_id"] == "L1001",
    )
    check(
        "Correct EMI amount",
        abs(paid["data"]["emi_amount"] - 4707.35) < 0.01,
    )
    check(
        "Paid status retrieval",
        paid["data"]["payment_status"] == "PAID",
    )
    check(
        "Paid installment not marked overdue",
        paid["data"]["is_overdue"] is False,
    )
    check(
        "Cross-customer access rejected",
        service.get_payment_information("C1002", token)["status"] == "rejected",
    )
    check(
        "Cross-customer loan access rejected",
        service.get_payment_information("C1001", token, "L1002")["status"]
        == "not_found",
    )
    check(
        "Unknown loan rejected",
        service.get_payment_information("C1001", token, "L9999")["status"]
        == "not_found",
    )
    check(
        "Invalid loan identifier rejected",
        service.get_payment_information("C1001", token, "' OR 1=1 --")["status"]
        == "rejected",
    )
    check(
        "Invalid token rejected",
        service.get_payment_information("C1001", "invalid-token")["status"]
        == "rejected",
    )
    auth = verification.verify("C1002", "7359")
    token2 = auth["session_token"]
    upcoming = service.get_payment_due("C1002", token2)
    check(
        "Upcoming payment retrieval",
        upcoming["status"] == "success",
    )
    check(
        "Correct payment due date",
        upcoming["data"]["next_due_date"] == "2026-12-20",
    )
    check(
        "Correct remaining days",
        upcoming["data"]["days_until_due"] == 12,
    )
    check(
        "Upcoming payment status",
        upcoming["data"]["due_status"] == "UPCOMING",
    )
    simulated_date[0] = date(2026, 12, 20)
    today = service.get_payment_due("C1002", token2)
    check(
        "Payment due today",
        today["data"]["due_status"] == "DUE_TODAY",
    )
    check(
        "Due today has zero remaining days",
        today["data"]["days_until_due"] == 0,
    )
    simulated_date[0] += timedelta(days=3)
    overdue = service.get_payment_due("C1002", token2)
    check(
        "Overdue payment detected",
        overdue["data"]["is_overdue"] is True,
    )
    check(
        "Correct overdue days",
        overdue["data"]["days_overdue"] == 3,
    )
    check(
        "Overdue status classification",
        overdue["data"]["due_status"] == "OVERDUE",
    )
    check(
        "Old authorization invalidated",
        service.get_payment_information("C1001", token)["status"] == "rejected",
    )
    auth = verification.verify("C1004", "8517")
    token4 = auth["session_token"]
    not_started = service.get_payment_information("C1004", token4)
    check(
        "Loan payment not started",
        not_started["data"]["due_status"] == "NOT_STARTED",
    )
    check(
        "Missing due date handled",
        not_started["data"]["next_due_date"] is None,
    )
    check(
        "Not-started loan is not overdue",
        not_started["data"]["is_overdue"] is False,
    )
    invalid_date = service.calculate_due_information(
        "invalid-date", "DUE", simulated_date[0]
    )
    check(
        "Invalid due date handled",
        invalid_date["due_status"] == "INVALID_DUE_DATE",
    )
    missing_date = service.calculate_due_information(None, "DUE", simulated_date[0])
    check(
        "Missing active payment date handled",
        missing_date["due_status"] == "NO_DUE_DATE",
    )
    unknown_status = service.calculate_due_information(
        "2026-12-20", "UNKNOWN", simulated_date[0]
    )
    check(
        "Unknown payment status handled safely",
        unknown_status["due_status"] == "UNKNOWN" and not unknown_status["is_overdue"],
    )
    check(
        "Database modification disabled",
        upcoming["can_modify_database"] is False,
    )
    check(
        "Financial transactions disabled",
        upcoming["can_execute_financial_action"] is False,
    )
    simulated_time[0] += 300
    check(
        "Expired authorization rejected",
        service.get_payment_information("C1004", token4)["status"] == "rejected",
    )
    auth = verification.verify("C1001", "4821")
    logout_token = auth["session_token"]
    verification.logout()
    check(
        "Logged-out customer access rejected",
        service.get_payment_information("C1001", logout_token)["status"] == "rejected",
    )
    passed = sum(item["passed"] for item in results)
    total = len(results)
    report = {
        "project": "FinVoice AI",
        "task": "06.4",
        "component": "EMI Payment Status and Due-Date Service",
        "version": VERSION,
        "configuration": {
            "authentication_required": True,
            "database_read_only": True,
            "synthetic_data": True,
            "financial_transactions_enabled": False,
            "test_clock": "simulated",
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
            "paid": paid,
            "upcoming": upcoming,
            "due_today": today,
            "overdue": overdue,
            "not_started": not_started,
        },
        "results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "payment_service_report.json"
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
