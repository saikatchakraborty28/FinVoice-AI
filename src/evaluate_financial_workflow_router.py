import hashlib
import json
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

from database_service import DatabaseService
from financial_workflow_router import FinancialWorkflowRouter

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "business"


def main():
    start = time.perf_counter()
    results = []
    clock = [1000.0]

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

    database = DatabaseService()
    original_hash = hashlib.sha256(database.database_path.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "workflow_test.db"
        with (
            closing(
                sqlite3.connect(
                    database.database_path.as_uri() + "?mode=ro",
                    uri=True,
                )
            ) as source,
            closing(sqlite3.connect(path)) as destination,
        ):
            source.backup(destination)
        router = FinancialWorkflowRouter(
            database=DatabaseService(path),
            clock=lambda: clock[0],
        )

        def complaint_count():
            with closing(sqlite3.connect(path)) as connection:
                return connection.execute("SELECT COUNT(*) FROM complaints").fetchone()[
                    0
                ]

        initial_count = complaint_count()
        check(
            "Unrequested financial input rejected",
            router.submit_financial_input("100000")["status"] == "rejected",
        )
        check(
            "Unrequested confirmation rejected",
            router.submit_confirmation("yes")["status"] == "rejected",
        )
        check(
            "Unrequested complaint description rejected",
            router.submit_complaint_description("My payment was recorded incorrectly.")[
                "status"
            ]
            == "rejected",
        )
        result = router.start_workflow("emi_calculation")
        check(
            "EMI workflow starts without authentication",
            result["status"] == "collecting_input",
        )
        check(
            "Principal requested first",
            result["data"]["field"] == "principal",
        )
        result = router.submit_financial_input("-1000")
        check(
            "Invalid principal rejected",
            result["reason"] == "invalid_financial_input",
        )
        check(
            "Invalid principal does not advance workflow",
            result["data"]["field"] == "principal",
        )
        result = router.submit_financial_input("1,00,000")
        check(
            "Indian amount accepted",
            result["data"]["field"] == "annual_interest",
        )
        result = router.submit_financial_input("100%")
        check(
            "Invalid interest rejected",
            result["reason"] == "invalid_financial_input",
        )
        result = router.submit_financial_input("12%")
        check(
            "Interest accepted and tenure requested",
            result["data"]["field"] == "tenure_months",
        )
        result = router.submit_financial_input("0 months")
        check(
            "Invalid tenure rejected",
            result["reason"] == "invalid_financial_input",
        )
        prepared = router.submit_financial_input("2 years")
        check(
            "EMI confirmation requested",
            prepared["status"] == "confirmation_required",
        )
        check(
            "Correct EMI parameters prepared",
            prepared["data"]["parameters"]
            == {
                "principal": 100000.0,
                "annual_interest": 12.0,
                "tenure_months": 24,
            },
        )
        check(
            "No EMI calculated before confirmation",
            "monthly_emi" not in prepared["data"],
        )
        check(
            "Confirmation token excluded from response",
            "confirmation_token" not in prepared["data"],
        )
        check(
            "Ambiguous confirmation rejected",
            router.submit_confirmation("maybe")["status"] == "confirmation_required",
        )
        emi = router.submit_confirmation("yes")
        check(
            "Confirmed EMI calculated",
            emi["status"] == "success",
        )
        check(
            "Correct monthly EMI",
            emi["data"]["monthly_emi"] == 4707.35,
        )
        check(
            "Correct total repayment",
            emi["data"]["total_repayment"] == 112976.34,
        )
        check(
            "EMI calculation does not require authentication",
            not router.memory.is_authenticated(),
        )
        check(
            "EMI confirmation replay rejected",
            router.submit_confirmation("yes")["status"] == "rejected",
        )
        check(
            "EMI completion returns to IDLE",
            router.memory.state == "IDLE",
        )
        check(
            "EMI completion clears financial slots",
            router.memory.get_slots() == {},
        )
        router.start_workflow("emi_calculation", "hi")
        router.submit_financial_input("1 लाख")
        router.submit_financial_input("12 प्रतिशत")
        router.submit_financial_input("2 साल")
        hindi_emi = router.submit_confirmation("हाँ")
        check(
            "Hindi EMI workflow successful",
            hindi_emi["status"] == "success",
        )
        check(
            "Hindi EMI matches English result",
            hindi_emi["data"]["monthly_emi"] == emi["data"]["monthly_emi"],
        )
        router.start_workflow("emi_calculation", "bn")
        router.submit_financial_input("১ লাখ")
        router.submit_financial_input("১২ শতাংশ")
        router.submit_financial_input("২ বছর")
        bengali_emi = router.submit_confirmation("হ্যাঁ")
        check(
            "Bengali EMI workflow successful",
            bengali_emi["status"] == "success",
        )
        check(
            "Bengali EMI matches English result",
            bengali_emi["data"]["monthly_emi"] == emi["data"]["monthly_emi"],
        )

        def prepare_emi():
            router.start_workflow("emi_calculation")
            router.submit_financial_input("100000")
            router.submit_financial_input("12")
            return router.submit_financial_input("24")

        prepare_emi()
        check(
            "EMI cancellation accepted",
            router.submit_confirmation("no")["status"] == "cancelled",
        )
        check(
            "Cancelled EMI cannot execute",
            router.submit_confirmation("yes")["status"] == "rejected",
        )
        prepare_emi()
        clock[0] += 121
        check(
            "Expired EMI confirmation rejected",
            router.submit_confirmation("yes")["status"] == "rejected",
        )
        prepare_emi()
        router.start_workflow("complaint")
        check(
            "New workflow clears old EMI confirmation",
            router.confirmation.pending is None,
        )
        check(
            "Complaint requires authentication",
            router.memory.state == "VERIFYING",
        )
        check(
            "Unauthenticated complaint input rejected",
            router.submit_complaint_description("My payment was recorded incorrectly.")[
                "status"
            ]
            == "rejected",
        )
        check(
            "Incorrect complaint PIN rejected",
            router.submit_credentials("C1001", "0000")["status"]
            == "verification_required",
        )
        result = router.submit_credentials("C1001", "4821")
        check(
            "Verified complaint resumes collection",
            result["next_action"] == "request_complaint_description",
        )
        result = router.submit_complaint_description("bad")
        check(
            "Short complaint description rejected",
            result["status"] == "collecting_input",
        )
        description = "My EMI payment was recorded incorrectly."
        prepared = router.submit_complaint_description(description)
        check(
            "Complaint confirmation requested",
            prepared["status"] == "confirmation_required",
        )
        check(
            "Complaint not registered before confirmation",
            complaint_count() == initial_count,
        )
        check(
            "Complaint token excluded from response",
            "confirmation_token" not in prepared["data"],
        )
        router.submit_confirmation("maybe")
        check(
            "Ambiguous complaint confirmation writes nothing",
            complaint_count() == initial_count,
        )
        complaint = router.submit_confirmation("yes")
        check(
            "Complaint successfully registered",
            complaint["status"] == "success",
        )
        check(
            "Complaint reference generated",
            complaint["data"]["reference"].startswith("CMP-"),
        )
        check(
            "Complaint registered exactly once",
            complaint_count() == initial_count + 1,
        )
        check(
            "Database modification reported accurately",
            complaint["database_modified"] is True,
        )
        check(
            "Complaint replay rejected",
            router.submit_confirmation("yes")["status"] == "rejected",
        )
        router.start_workflow("complaint")
        check(
            "Complaint reuses authenticated session",
            router.memory.state == "COLLECTING_INPUT",
        )
        router.submit_complaint_description(description)
        duplicate = router.submit_confirmation("yes")
        check(
            "Duplicate complaint detected",
            duplicate["status"] == "duplicate",
        )
        check(
            "Duplicate returns original reference",
            duplicate["data"]["reference"] == complaint["data"]["reference"],
        )
        check(
            "Duplicate complaint creates no new row",
            complaint_count() == initial_count + 1,
        )
        router.start_workflow("complaint")
        router.submit_complaint_description(
            "I need clarification about my loan statement."
        )
        check(
            "Complaint cancellation accepted",
            router.submit_confirmation("no")["status"] == "cancelled",
        )
        check(
            "Cancelled complaint creates no row",
            complaint_count() == initial_count + 1,
        )
        router.start_workflow("complaint")
        router.submit_complaint_description(
            "My payment information requires correction."
        )
        router.logout()
        check(
            "Logout clears pending complaint",
            router.complaint_service.pending is None,
        )
        check(
            "Logged-out complaint cannot execute",
            router.submit_confirmation("yes")["status"] == "rejected",
        )
        router.start_workflow("complaint")
        router.submit_credentials("C1001", "4821")
        clock[0] += 200
        router.memory.touch()
        router.submit_complaint_description(
            "Please investigate my loan account statement."
        )
        clock[0] += 101
        check(
            "Expired authentication blocks complaint",
            router.submit_confirmation("yes")["status"] == "rejected",
        )
        check(
            "Expired authentication creates no complaint",
            complaint_count() == initial_count + 1,
        )
        router.start_workflow("complaint")
        router.submit_credentials("C1001", "4821")
        account = router.start_account_request("loan_status")
        check(
            "Existing account routing remains functional",
            account["status"] == "success",
        )
        check(
            "Account routing clears complaint workflow",
            router._pending_operation is None,
        )
        prepare_emi()
        router.end_session()
        check(
            "Session termination clears confirmation",
            router.confirmation.pending is None,
        )
        check(
            "Ended session cannot calculate EMI",
            router.submit_confirmation("yes")["status"] == "ended",
        )
        check(
            "Financial transactions remain disabled",
            all(
                item["can_execute_financial_action"] is False
                for item in [
                    emi,
                    hindi_emi,
                    bengali_emi,
                    complaint,
                    duplicate,
                    account,
                ]
            ),
        )
        final_count = complaint_count()
    final_hash = hashlib.sha256(database.database_path.read_bytes()).hexdigest()
    check(
        "Original database unchanged",
        original_hash == final_hash,
    )
    total = len(results)
    passed = sum(item["passed"] for item in results)
    report = {
        "project": "FinVoice AI",
        "task": "06.9.3",
        "component": "Financial Conversational Workflows",
        "version": "1.0",
        "configuration": {
            "languages": ["en", "hi", "bn"],
            "database": "temporary_synthetic_copy",
            "confirmation_required": True,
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
        "database_validation": {
            "initial_test_complaints": initial_count,
            "final_test_complaints": final_count,
            "original_database_unchanged": (original_hash == final_hash),
        },
        "examples": {
            "english_emi": emi,
            "hindi_emi": hindi_emi,
            "bengali_emi": bengali_emi,
            "registered_complaint": complaint,
            "duplicate_complaint": duplicate,
        },
        "results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "financial_workflow_router_report.json"
    report_path.write_text(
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
    print(f"\nReport saved: {report_path}")
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
