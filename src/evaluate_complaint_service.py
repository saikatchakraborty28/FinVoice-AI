import json
import sqlite3
import tempfile
import time
from pathlib import Path

from complaint_recognizer import ComplaintRecognizer
from complaint_service import ComplaintService
from customer_verification import CustomerVerification
from database_service import DatabaseService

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
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    recognizer = ComplaintRecognizer()
    positive_cases = [
        ("I want to register a complaint", "en"),
        ("I want to file a complaint", "en"),
        ("I have a complaint", "en"),
        ("मुझे शिकायत दर्ज करनी है", "hi"),
        ("मुझे शिकायत करनी है", "hi"),
        ("मुझे शिकायत है", "hi"),
        ("আমি অভিযোগ জানাতে চাই", "bn"),
        ("আমি অভিযোগ করতে চাই", "bn"),
        ("আমার একটি অভিযোগ আছে", "bn"),
    ]
    for text, language in positive_cases:
        result = recognizer.recognize(text, language)
        check(
            f"Complaint recognition: {text}",
            result["recognized"]
            and result["intent"] == "complaint"
            and result["requires_verification"]
            and result["requires_confirmation"],
        )
    negative_cases = [
        ("What is my EMI?", "en"),
        ("What is a complaint?", "en"),
        ("I do not want to register a complaint", "en"),
        ("मुझे शिकायत नहीं करनी है", "hi"),
        ("আমার ঋণের পরিমাণ কত", "bn"),
        ("আমি অভিযোগ করতে চাই না", "bn"),
        ("", "en"),
    ]
    for text, language in negative_cases:
        check(
            f"Non-complaint rejection: {text!r}",
            not recognizer.recognize(text, language)["recognized"],
        )
    original = DatabaseService()
    with original.connection() as conn:
        original_count = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
    with tempfile.TemporaryDirectory() as directory:
        test_path = Path(directory) / "test_finvoice.db"
        with (
            sqlite3.connect(
                original.database_path.as_uri() + "?mode=ro",
                uri=True,
            ) as source,
            sqlite3.connect(test_path) as destination,
        ):
            source.backup(destination)
        source.close()
        destination.close()
        database = DatabaseService(test_path)
        verification = CustomerVerification(database=database)
        service = ComplaintService(
            database=database,
            verification=verification,
        )
        description = "My EMI payment was recorded incorrectly."
        initial_count = len(database.get_customer_complaints("C1001"))
        rejected = service.prepare_complaint("C1001", None, description)
        check(
            "Unauthenticated complaint rejected",
            rejected["status"] == "rejected",
        )
        auth = verification.verify("C1001", "4821")
        token = auth["session_token"]
        check(
            "Customer authenticated",
            auth["verified"],
        )
        invalid = service.prepare_complaint("C1001", token, "bad")
        check(
            "Invalid description rejected",
            invalid["status"] == "rejected",
        )
        prepared = service.prepare_complaint("C1001", token, description)
        check(
            "Confirmation required",
            prepared["status"] == "confirmation_required",
        )
        check(
            "Preparation does not modify database",
            len(database.get_customer_complaints("C1001")) == initial_count,
        )
        cancelled = service.confirm_complaint(
            "C1001",
            token,
            prepared["data"]["confirmation_token"],
            confirmed=False,
        )
        check(
            "Unconfirmed complaint cancelled",
            cancelled["status"] == "cancelled",
        )
        check(
            "Cancelled complaint not inserted",
            len(database.get_customer_complaints("C1001")) == initial_count,
        )
        prepared = service.prepare_complaint("C1001", token, description)
        rejected = service.confirm_complaint(
            "C1001",
            token,
            "invalid-token",
            confirmed=True,
        )
        check(
            "Invalid confirmation token rejected",
            rejected["status"] == "rejected",
        )
        prepared = service.prepare_complaint("C1001", token, description)
        confirmation_token = prepared["data"]["confirmation_token"]
        registered = service.confirm_complaint(
            "C1001",
            token,
            confirmation_token,
            confirmed=True,
        )
        check(
            "Confirmed complaint registered",
            registered["status"] == "success",
        )
        check(
            "Database modification recorded",
            registered["database_modified"],
        )
        check(
            "Complaint reference generated",
            registered["data"]["reference"].startswith("CMP-"),
        )
        check(
            "Complaint status is OPEN",
            registered["data"]["status"] == "OPEN",
        )
        check(
            "Exactly one complaint inserted",
            len(database.get_customer_complaints("C1001")) == initial_count + 1,
        )
        replay = service.confirm_complaint(
            "C1001",
            token,
            confirmation_token,
            confirmed=True,
        )
        check(
            "Confirmation replay rejected",
            replay["status"] == "rejected",
        )
        prepared = service.prepare_complaint("C1001", token, description)
        duplicate = service.confirm_complaint(
            "C1001",
            token,
            prepared["data"]["confirmation_token"],
            confirmed=True,
        )
        check(
            "Duplicate complaint prevented",
            duplicate["status"] == "duplicate",
        )
        check(
            "Duplicate returns existing reference",
            duplicate["data"]["reference"] == registered["data"]["reference"],
        )
        check(
            "Duplicate does not modify database",
            not duplicate["database_modified"],
        )
        retrieved = service.get_complaints("C1001", token)
        check(
            "Authenticated complaint retrieval",
            retrieved["status"] == "success",
        )
        check(
            "Registered complaint reference retrieved",
            any(
                item["reference"] == registered["data"]["reference"]
                for item in retrieved["data"]
            ),
        )
        check(
            "Cross-customer retrieval rejected",
            service.get_complaints("C1002", token)["status"] == "rejected",
        )
        check(
            "Cross-customer registration rejected",
            service.prepare_complaint("C1002", token, description)["status"]
            == "rejected",
        )
        prepared = service.prepare_complaint(
            "C1001", token, "My loan documents are still pending."
        )
        service.pending["expires_at"] = time.monotonic() - 1
        expired = service.confirm_complaint(
            "C1001",
            token,
            prepared["data"]["confirmation_token"],
            confirmed=True,
        )
        check(
            "Expired confirmation rejected",
            expired["reason"] == "confirmation_expired",
        )
        check(
            "Financial transaction disabled",
            not registered["can_execute_financial_action"],
        )
        verification.logout()
        check(
            "Logged-out retrieval rejected",
            service.get_complaints("C1001", token)["status"] == "rejected",
        )
    with original.connection() as conn:
        final_count = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
    check(
        "Original database unchanged",
        final_count == original_count,
    )
    total = len(results)
    passed = sum(item["passed"] for item in results)
    report = {
        "project": "FinVoice AI",
        "task": "06.6",
        "component": "Complaint Recognition and Registration",
        "version": "1.0",
        "configuration": {
            "authentication_required": True,
            "confirmation_required": True,
            "confirmation_ttl_seconds": 120,
            "isolated_test_database": True,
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
            "registration": registered,
            "duplicate": duplicate,
            "retrieval": retrieved,
        },
        "results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / "complaint_service_report.json"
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
