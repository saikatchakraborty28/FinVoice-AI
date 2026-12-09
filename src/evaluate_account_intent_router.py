import json
import sqlite3
import tempfile
import time
from contextlib import closing
from datetime import date
from pathlib import Path

from account_intent_router import AccountIntentRouter
from database_service import DatabaseService

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "business"
def main():
    start = time.perf_counter()
    results = []
    simulated_time = [1000.0]
    def check(name, passed):
        passed = bool(passed)
        results.append({
            "test": name,
            "passed": passed,
        })
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")
    def make_router(database=None):
        return AccountIntentRouter(
            database=database,
            clock=lambda: simulated_time[0],
            date_provider=lambda: date(2026, 12, 8),
        )
    router = make_router()
    check(
        "Initial session unauthenticated",
        not router.memory.is_authenticated(),
    )
    check(
        "Direct execution without request rejected",
        router.execute_account_request()["status"]
        == "rejected",
    )
    check(
        "Unrequested credentials rejected",
        router.submit_credentials(
            "C1001", "4821"
        )["status"] == "rejected",
    )
    check(
        "Unsupported intent rejected",
        router.start_account_request(
            "transfer_money"
        )["status"] == "rejected",
    )
    check(
        "Unsupported language rejected",
        router.start_account_request(
            "payment_due", "fr"
        )["status"] == "rejected",
    )
    for intent in [
        "emi_status",
        "payment_due",
        "loan_status",
        "outstanding_balance",
        "loan_foreclosure",
    ]:
        result = router.start_account_request(intent)
        check(
            f"Authentication required: {intent}",
            result["status"] == "verification_required"
            and result["data"] is None,
        )
    router.start_account_request("emi_status")
    result = router.submit_credentials(
        "C1001", "0000"
    )
    check(
        "Incorrect PIN rejected",
        result["status"] == "verification_required",
    )
    check(
        "Incorrect PIN exposes no account information",
        not result["can_access_customer_data"],
    )
    check(
        "Remaining verification attempts correct",
        result["data"]["remaining_attempts"] == 2,
    )
    emi = router.submit_credentials(
        "C1001", "4821"
    )
    check(
        "Successful verification resumes request",
        emi["status"] == "success",
    )
    check(
        "Correct customer EMI retrieved",
        emi["data"]["emi_amount"] == 4707.35,
    )
    check(
        "Correct payment status retrieved",
        emi["data"]["payment_status"] == "PAID",
    )
    check(
        "Authentication retained after response",
        router.memory.is_authenticated(),
    )
    check(
        "Completed request returns to IDLE",
        router.memory.state == "IDLE",
    )
    check(
        "Completed request clears pending operation",
        router._pending_operation is None,
    )
    due = router.start_account_request(
        "payment_due", "hi"
    )
    check(
        "Authenticated payment request succeeds",
        due["status"] == "success",
    )
    check(
        "Correct payment date retrieved",
        due["data"]["next_due_date"] == "2026-12-15",
    )
    check(
        "Correct days until due",
        due["data"]["days_until_due"] == 7,
    )
    check(
        "Hindi session language retained",
        router.memory.language == "hi",
    )
    loan = router.start_account_request(
        "loan_status", "bn"
    )
    check(
        "Loan status retrieval succeeds",
        loan["status"] == "success",
    )
    check(
        "Correct loan status",
        loan["data"]["loan_status"] == "DISBURSED",
    )
    check(
        "Bengali session language retained",
        router.memory.language == "bn",
    )
    balance = router.start_account_request(
        "outstanding_balance"
    )
    check(
        "Outstanding balance retrieved",
        balance["status"] == "success",
    )
    check(
        "Correct outstanding balance",
        balance["data"]["outstanding_balance"] == 85000,
    )
    foreclosure = router.start_account_request(
        "loan_foreclosure"
    )
    check(
        "Foreclosure information retrieved",
        foreclosure["status"] == "success",
    )
    check(
        "No fabricated foreclosure quotation",
        foreclosure["data"]["foreclosure_amount"] is None,
    )
    check(
        "Foreclosure requires lender verification",
        foreclosure["data"][
            "requires_lender_verification"
        ] is True,
    )
    check(
        "Foreclosure routed to human assistance",
        foreclosure["next_action"]
        == "offer_human_handoff",
    )
    check(
        "Unrequested loan selection rejected",
        router.submit_loan_selection(
            "L1002"
        )["status"] == "rejected",
    )
    check(
        "Financial transactions disabled",
        all(
            result["can_execute_financial_action"]
            is False
            for result in [
                emi, due, loan, balance, foreclosure
            ]
        ),
    )
    check(
        "Database modifications disabled",
        all(
            result["can_modify_database"] is False
            for result in [
                emi, due, loan, balance, foreclosure
            ]
        ),
    )
    auth = router.memory.get_authorization()
    check(
        "Authentication token absent from response",
        auth["session_token"] not in json.dumps(emi),
    )
    check(
        "Authentication token absent from context",
        auth["session_token"]
        not in json.dumps(router.get_context()),
    )
    router.logout()
    check(
        "Logout clears authentication",
        not router.memory.is_authenticated(),
    )
    check(
        "Account access after logout requires verification",
        router.start_account_request(
            "loan_status"
        )["status"] == "verification_required",
    )
    result = router.submit_credentials(
        "C1004", "8517"
    )
    check(
        "Approved loan status correctly retrieved",
        result["data"]["loan_status"] == "APPROVED",
    )
    result = router.start_account_request(
        "outstanding_balance"
    )
    check(
        "Undisbursed balance not disclosed as payable",
        result["status"] == "unavailable",
    )
    router.logout()
    router.start_account_request("loan_status")
    result = router.submit_credentials(
        "C1005", "6438"
    )
    check(
        "Under-review loan correctly retrieved",
        result["data"]["loan_status"] == "UNDER_REVIEW",
    )
    simulated_time[0] += 200
    router.memory.touch()
    simulated_time[0] += 101
    result = router.start_account_request(
        "payment_due"
    )
    check(
        "Expired authentication requires reverification",
        result["status"] == "verification_required",
    )
    check(
        "Expired authentication exposes no account data",
        result["data"] is None,
    )
    router.cancel_current_request()
    check(
        "Cancellation clears pending account request",
        router._pending_operation is None,
    )
    check(
        "Cancelled verification cannot resume",
        router.submit_credentials(
            "C1005", "6438"
        )["status"] == "rejected",
    )
    router.start_account_request("payment_due")
    for _ in range(3):
        locked_result = router.submit_credentials(
            "C1001", "0000"
        )
    check(
        "Three failed attempts lock verification",
        locked_result["reason"] == "verification_locked",
    )
    check(
        "Locked verification offers human assistance",
        locked_result["next_action"]
        == "offer_human_handoff",
    )
    router.start_account_request("payment_due")
    check(
        "Correct PIN cannot bypass lockout",
        router.submit_credentials(
            "C1001", "4821"
        )["status"] == "rejected",
    )
    router.reset_session()
    check(
        "Session reset cannot bypass lockout",
        router.verification.locked,
    )
    router.end_session()
    check(
        "Ended session rejects new account request",
        router.start_account_request(
            "emi_status"
        )["status"] == "ended",
    )
    original_db = DatabaseService()
    with tempfile.TemporaryDirectory() as directory:
        test_path = Path(directory) / "test_finvoice.db"
        with (
            closing(
                sqlite3.connect(
                    original_db.database_path.as_uri()
                    + "?mode=ro",
                    uri=True,
                )
            ) as source,
            closing(
                sqlite3.connect(test_path)
            ) as destination,
        ):
            source.backup(destination)
            destination.execute(
                """
                INSERT INTO loans (
                    loan_id,
                    customer_id,
                    loan_type,
                    principal,
                    annual_interest,
                    tenure_months,
                    emi_amount,
                    outstanding_balance,
                    next_due_date,
                    payment_status,
                    loan_status
                )
                SELECT
                    'L9001',
                    customer_id,
                    loan_type,
                    principal,
                    annual_interest,
                    tenure_months,
                    emi_amount,
                    outstanding_balance,
                    next_due_date,
                    payment_status,
                    loan_status
                FROM loans
                WHERE loan_id = 'L1001'
                """
            )
            destination.commit()
        multi_router = make_router(
            DatabaseService(test_path)
        )
        multi_router.start_account_request(
            "payment_due"
        )
        selection = multi_router.submit_credentials(
            "C1001", "4821"
        )
        check(
            "Multiple loans require customer selection",
            selection["status"] == "selection_required",
        )
        check(
            "Two eligible loans returned",
            len(selection["data"]) == 2,
        )
        check(
            "Other customer's loan selection rejected",
            multi_router.submit_loan_selection(
                "L1002"
            )["reason"] == "invalid_loan_selection",
        )
        check(
            "Unknown loan selection rejected",
            multi_router.submit_loan_selection(
                "L9999"
            )["reason"] == "invalid_loan_selection",
        )
        selected = multi_router.submit_loan_selection(
            "L9001"
        )
        check(
            "Owned loan selection succeeds",
            selected["status"] == "success",
        )
        check(
            "Selected loan information returned",
            selected["data"]["loan_id"] == "L9001",
        )
        check(
            "Selected loan retained across requests",
            multi_router.start_account_request(
                "emi_status"
            )["data"]["loan_id"] == "L9001",
        )
        multi_router.logout()
        check(
            "Logout clears selected loan",
            multi_router.memory.selected_loan_id is None,
        )
        multi_router.start_account_request(
            "payment_due"
        )
        multi_router.submit_credentials(
            "C1001", "4821"
        )
        simulated_time[0] += 200
        multi_router.memory.touch()
        simulated_time[0] += 101
        check(
            "Expired authentication blocks loan selection",
            multi_router.submit_loan_selection(
                "L9001"
            )["status"] == "verification_required",
        )
        multi_router.end_session()
    check(
        "Original database contains no temporary loan",
        original_db.get_loan(
            "C1001", "L9001"
        ) is None,
    )
    total = len(results)
    passed = sum(item["passed"] for item in results)
    report = {
        "project": "FinVoice AI",
        "task": "06.9.2",
        "component": "Account Intent Routing",
        "version": "1.0",
        "configuration": {
            "database_type": "synthetic",
            "authentication_required": True,
            "financial_transactions_enabled": False,
            "multiple_loan_test": "temporary_database",
            "test_date": "2026-12-08",
            "test_clock": "simulated",
        },
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "success_rate": round(
                passed / total * 100, 2
            ),
            "execution_time_seconds": round(
                time.perf_counter() - start, 6
            ),
            "approved": passed == total,
        },
        "examples": {
            "emi_status": emi,
            "payment_due": due,
            "loan_status": loan,
            "outstanding_balance": balance,
            "foreclosure_information": foreclosure,
        },
        "results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / "account_intent_router_report.json"
    path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    print("\nTEST SUMMARY")
    print(json.dumps(report["summary"], indent=4))
    print(f"\nReport saved: {path}")
    if passed != total:
        raise SystemExit(1)
if __name__ == "__main__":
    main()
