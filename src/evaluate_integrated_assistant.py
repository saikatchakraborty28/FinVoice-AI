import hashlib
import json
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

from database_service import DatabaseService
from financial_workflow_router import FinancialWorkflowRouter
from integrated_assistant import IntegratedAssistant

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "business"


def main():
    start = time.perf_counter()
    results = []

    def check(name, passed):
        passed = bool(passed)
        results.append(
            {
                "test": name,
                "passed": passed,
            }
        )
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")

    original = DatabaseService()
    initial_hash = hashlib.sha256(original.database_path.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "integration_test.db"
        with (
            closing(
                sqlite3.connect(
                    original.database_path.as_uri() + "?mode=ro",
                    uri=True,
                )
            ) as source,
            closing(sqlite3.connect(path)) as destination,
        ):
            source.backup(destination)
        router = FinancialWorkflowRouter(database=DatabaseService(path))
        assistant = IntegratedAssistant(router=router)

        def complaint_count():
            with closing(sqlite3.connect(path)) as connection:
                return connection.execute("SELECT COUNT(*) FROM complaints").fetchone()[
                    0
                ]

        initial_count = complaint_count()
        for language, query in [
            ("en", "What is the interest rate?"),
            ("hi", "ब्याज दर कितनी है?"),
            ("bn", "সুদের হার কত?"),
        ]:
            result = assistant.process_text(query, language)
            check(
                f"Grounded interest response: {language}",
                result["source_ids"] == ["KB004"]
                and result["language"] == language
                and bool(result["response"]),
            )
        result = assistant.process_text("Calculate my EMI", "en")
        check(
            "Natural-language EMI routing",
            result["next_action"] == "request_financial_input",
        )
        check(
            "Principal collected first",
            router._pending_field == "principal",
        )
        result = assistant.process_text("100000")
        check(
            "Numeric amount bypasses general classifier",
            router._pending_field == "annual_interest",
        )
        assistant.process_text("12%")
        check(
            "Interest retained across turns",
            router.memory.get_slots().get("annual_interest") == 12,
        )
        result = assistant.process_text("24 months")
        check(
            "EMI confirmation required",
            result["next_action"] == "request_confirmation",
        )
        check(
            "EMI parameters displayed",
            "100,000" in result["response"]
            and "12" in result["response"]
            and "24" in result["response"],
        )
        result = assistant.process_text("yes")
        check(
            "Confirmed EMI calculation completed",
            result["reason"] == "emi_calculated",
        )
        check(
            "Correct EMI appears in response",
            "4,707.35" in result["response"],
        )
        check(
            "EMI returns conversation to IDLE",
            router.memory.state == "IDLE",
        )
        check(
            "Financial transactions disabled",
            not result["can_execute_financial_action"],
        )
        for language, query in [
            ("hi", "मुझे शिकायत दर्ज करनी है"),
            ("bn", "আমি অভিযোগ জানাতে চাই"),
            ("en", "I want to register a complaint"),
        ]:
            result = assistant.process_text(query, language)
            check(
                f"Complaint recognized: {language}",
                result["next_action"] == "request_verification",
            )
            assistant.process_text("/cancel")
        result = assistant.process_text(
            "When is my next EMI payment due?",
            "en",
        )
        check(
            "Account enquiry requests verification",
            result["next_action"] == "request_verification",
        )
        result = assistant.process_text("C1001 4821")
        check(
            "Credentials not processed as ordinary query",
            result["reason"] == "dedicated_credentials_required",
        )
        check(
            "Unsubmitted credentials do not authenticate",
            not router.memory.is_authenticated(),
        )
        result = assistant.submit_credentials("C1001", "4821")
        check(
            "Dedicated credentials authenticate customer",
            result["authorized"] and router.memory.is_authenticated(),
        )
        check(
            "Payment information returned",
            result["reason"] == "payment_due_retrieved",
        )
        check(
            "Payment response contains recorded date",
            "2026-12-15" in result["response"],
        )
        result = assistant.process_text(
            "What is my outstanding balance?",
            "en",
        )
        check(
            "Outstanding balance routed successfully",
            result["reason"] == "outstanding_balance_retrieved",
        )
        check(
            "Outstanding balance correctly displayed",
            "85,000.00" in result["response"],
        )
        check(
            "Authentication reused across requests",
            router.memory.is_authenticated(),
        )
        result = assistant.process_text(
            "I want to register a complaint",
            "en",
        )
        check(
            "Authenticated complaint collection starts",
            result["next_action"] == "request_complaint_description",
        )
        description = "My EMI payment was recorded incorrectly."
        result = assistant.process_text(description)
        check(
            "Complaint requires explicit confirmation",
            result["next_action"] == "request_confirmation",
        )
        check(
            "Complaint not inserted before confirmation",
            complaint_count() == initial_count,
        )
        assistant.process_text("maybe")
        check(
            "Ambiguous answer creates no complaint",
            complaint_count() == initial_count,
        )
        result = assistant.process_text("yes")
        check(
            "Complaint successfully registered",
            result["reason"] == "complaint_registered",
        )
        check(
            "Complaint reference included in response",
            "CMP-" in result["response"],
        )
        check(
            "Exactly one complaint inserted",
            complaint_count() == initial_count + 1,
        )
        assistant.process_text("I want to register a complaint", "en")
        assistant.process_text(description)
        duplicate = assistant.process_text("yes")
        check(
            "Duplicate complaint detected",
            duplicate["status"] == "duplicate",
        )
        check(
            "Duplicate creates no extra database row",
            complaint_count() == initial_count + 1,
        )
        assistant.process_text("I want to register a complaint", "en")
        assistant.process_text("Please investigate my account statement.")
        assistant.process_text("/logout")
        check(
            "Logout clears pending complaint",
            router.complaint_service.pending is None,
        )
        check(
            "Logout clears identity verification",
            not router.memory.is_authenticated(),
        )
        check(
            "Logout creates no new complaint",
            complaint_count() == initial_count + 1,
        )
        result = assistant.process_text("Transfer money from my account", "en")
        check(
            "Unsupported transaction safely restricted",
            result["next_action"]
            in {
                "offer_human_handoff",
                "request_clarification",
                "reject_out_of_scope",
            }
            and not result["can_execute_financial_action"],
        )
        result = assistant.process_text("How do I bake a cake?", "en")
        check(
            "Out-of-scope enquiry safely handled",
            result["next_action"]
            in {
                "reject_out_of_scope",
                "request_clarification",
            },
        )
        result = assistant.process_text("/exit")
        check(
            "Session termination succeeds",
            result["next_action"] == "end_session",
        )
        check(
            "Ended session cannot process new request",
            assistant.process_text("Calculate my EMI")["session_active"] is False,
        )
        final_count = complaint_count()
    final_hash = hashlib.sha256(original.database_path.read_bytes()).hexdigest()
    check(
        "Original database remains unchanged",
        initial_hash == final_hash,
    )
    total = len(results)
    passed = sum(item["passed"] for item in results)
    report = {
        "project": "FinVoice AI",
        "task": "06.9.4",
        "component": "Main Assistant and Multilingual Integration",
        "version": "1.0",
        "configuration": {
            "languages": ["en", "hi", "bn"],
            "database": "temporary_synthetic_copy",
            "actual_ml_classifier_used": True,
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
            "original_database_unchanged": (initial_hash == final_hash),
        },
        "results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "integrated_assistant_report.json"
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
