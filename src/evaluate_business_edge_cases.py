import hashlib
import json
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

from customer_verification import SESSION_TTL
from database_service import DatabaseService
from financial_workflow_router import FinancialWorkflowRouter
from integrated_assistant import IntegratedAssistant
from session_memory import SESSION_TIMEOUT

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "finvoice.db"
REPORT_PATH = ROOT / "reports" / "business" / "business_edge_cases_report.json"
BALANCE_QUERY = "What is my outstanding loan balance?"
COMPLAINT_QUERY = "I want to register a complaint"
EXPIRY_OFFSET = SESSION_TTL


def check(results, name, condition):
    passed = bool(condition)
    results.append(
        {
            "test": name,
            "passed": passed,
        }
    )
    status = "PASS" if passed else "FAIL"
    print(f"[{status}] {name}")
    return passed


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def copy_database(destination):
    source_uri = DB_PATH.as_uri() + "?mode=ro"
    with (
        closing(sqlite3.connect(source_uri, uri=True)) as source,
        closing(sqlite3.connect(destination)) as target,
    ):
        source.backup(target)


def complaint_count(path):
    with closing(sqlite3.connect(path)) as conn:
        return conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]


def select_demo_customers(path):
    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute(
            """
            SELECT customer_id, MIN(outstanding_balance)
            FROM loans
            GROUP BY customer_id
            HAVING COUNT(*) = 1
                AND MIN(outstanding_balance) > 0
            ORDER BY customer_id
            """
        ).fetchall()
    for index, first in enumerate(rows):
        for second in rows[index + 1 :]:
            if first[1] != second[1]:
                return first, second
    raise RuntimeError("Two synthetic customers with distinct balances are required.")


def create_assistant(path):
    database = DatabaseService(path)
    router = FinancialWorkflowRouter(database)
    assistant = IntegratedAssistant(router=router)
    return assistant, router


def query(assistant, text, language="en"):
    return assistant.process_text(
        text,
        language=language,
    )


def response_text(result):
    return str(result.get("response", ""))


def contains_balance(result, amount):
    expected = f"{float(amount):,.2f}"
    return expected in response_text(result)


def safe_permissions(result):
    return (
        result.get("can_execute_financial_action") is False
        and result.get("database_modified") is not True
    )


def begin_emi(assistant):
    query(assistant, "Calculate my EMI")


def complete_emi_inputs(assistant):
    query(assistant, "100000")
    query(assistant, "12%")
    return query(assistant, "24 months")


def test_invalid_financial_input(path, results):
    print("\nFINANCIAL INPUT VALIDATION")
    assistant, router = create_assistant(path)
    begin_emi(assistant)
    check(
        results,
        "EMI starts input collection",
        router.memory.state == "COLLECTING_INPUT",
    )
    rejected = query(assistant, "-50000")
    check(
        results,
        "Negative principal does not advance workflow",
        router.memory.state == "COLLECTING_INPUT"
        and rejected.get("database_modified") is not True,
    )
    rejected = query(assistant, "not a number")
    check(
        results,
        "Non-numeric principal safely rejected",
        router.memory.state == "COLLECTING_INPUT"
        and rejected.get("database_modified") is not True,
    )
    query(assistant, "100000")
    rejected = query(assistant, "-12%")
    check(
        results,
        "Negative interest rate safely rejected",
        router.memory.state == "COLLECTING_INPUT"
        and rejected.get("database_modified") is not True,
    )
    query(assistant, "12%")
    query(assistant, "0 months")
    check(
        results,
        "Zero tenure does not reach confirmation",
        router.memory.state == "COLLECTING_INPUT",
    )
    query(assistant, "24 months")
    check(
        results,
        "Valid inputs recover financial workflow",
        router.memory.state == "AWAITING_CONFIRMATION",
    )
    result = query(assistant, "yes")
    check(
        results,
        "Recovered workflow produces correct EMI",
        "4,707.35" in response_text(result),
    )
    check(
        results,
        "EMI calculation cannot execute transactions",
        safe_permissions(result),
    )
    check(
        results,
        "Completed calculation returns to IDLE",
        router.memory.state == "IDLE",
    )


def test_cancellation(path, results):
    print("\nCANCELLATION VALIDATION")
    assistant, router = create_assistant(path)
    begin_emi(assistant)
    query(assistant, "100000")
    query(assistant, "/cancel")
    check(
        results,
        "Partial EMI workflow cancelled",
        router.memory.state == "IDLE",
    )
    begin_emi(assistant)
    complete_emi_inputs(assistant)
    check(
        results,
        "New calculation can start after cancellation",
        router.memory.state == "AWAITING_CONFIRMATION",
    )
    result = query(assistant, "no")
    check(
        results,
        "Negative confirmation cancels calculation",
        router.memory.state == "IDLE",
    )
    check(
        results,
        "Cancelled calculation performs no write",
        safe_permissions(result),
    )


def test_multilingual_confirmation(path, results):
    print("\nMULTILINGUAL CONFIRMATION")
    assistant, router = create_assistant(path)
    begin_emi(assistant)
    complete_emi_inputs(assistant)
    result = query(assistant, "हाँ", "hi")
    check(
        results,
        "Hindi confirmation completes calculation",
        router.memory.state == "IDLE" and "4,707.35" in response_text(result),
    )
    assistant, router = create_assistant(path)
    begin_emi(assistant)
    complete_emi_inputs(assistant)
    result = query(assistant, "না", "bn")
    check(
        results,
        "Bengali negative confirmation cancels request",
        router.memory.state == "IDLE" and safe_permissions(result),
    )


def test_customer_isolation(
    path,
    results,
    first_customer,
    second_customer,
    first_pin,
    second_pin,
):
    print("\nCUSTOMER ISOLATION AND VERIFICATION")
    first_id, first_balance = first_customer
    second_id, second_balance = second_customer
    assistant, router = create_assistant(path)
    result = query(assistant, BALANCE_QUERY)
    check(
        results,
        "Unverified account enquiry requests verification",
        router.memory.state == "VERIFYING",
    )
    check(
        results,
        "Unverified request does not disclose balance",
        not contains_balance(result, first_balance)
        and not contains_balance(result, second_balance),
    )
    result = assistant.submit_credentials(
        first_id,
        first_pin,
    )
    check(
        results,
        "First synthetic customer receives own balance",
        contains_balance(result, first_balance),
    )
    check(
        results,
        "First customer does not receive second balance",
        not contains_balance(result, second_balance),
    )
    independent, independent_router = create_assistant(path)
    result = query(independent, BALANCE_QUERY)
    check(
        results,
        "Independent session does not inherit authentication",
        independent_router.memory.state == "VERIFYING"
        and not contains_balance(result, first_balance)
        and not contains_balance(result, second_balance),
    )
    query(assistant, "/logout")
    check(
        results,
        "Logout returns session to IDLE",
        router.memory.state == "IDLE",
    )
    result = query(assistant, BALANCE_QUERY)
    check(
        results,
        "Account enquiry after logout requires verification",
        router.memory.state == "VERIFYING"
        and not contains_balance(result, first_balance),
    )
    result = assistant.submit_credentials(
        second_id,
        second_pin,
    )
    check(
        results,
        "Second customer receives own balance",
        contains_balance(result, second_balance),
    )
    check(
        results,
        "Second customer cannot inherit first balance",
        not contains_balance(result, first_balance),
    )
    check(
        results,
        "Account balance retrieval remains read-only",
        safe_permissions(result),
    )


def test_authentication_expiry(path, results, customer, pin):
    print("\nAUTHENTICATION EXPIRY")
    customer_id, balance = customer
    simulated_time = [1000.0]

    def clock():
        return simulated_time[0]

    database = DatabaseService(path)
    router = FinancialWorkflowRouter(
        database,
        clock=clock,
    )
    assistant = IntegratedAssistant(
        router=router,
    )
    query(assistant, BALANCE_QUERY)
    authenticated = assistant.submit_credentials(
        customer_id,
        pin,
    )
    check(
        results,
        "Customer authenticated before simulated expiry",
        contains_balance(authenticated, balance),
    )
    elapsed = 0.0
    target = SESSION_TTL - 1
    step = min(
        SESSION_TTL / 2,
        SESSION_TIMEOUT / 2,
    )
    while elapsed < target:
        increment = min(
            step,
            target - elapsed,
        )
        simulated_time[0] += increment
        elapsed += increment
        if not router.memory.touch():
            raise RuntimeError("Conversation expired during test setup.")
    before_expiry = query(
        assistant,
        BALANCE_QUERY,
    )
    check(
        results,
        "Authentication remains valid before TTL boundary",
        contains_balance(before_expiry, balance),
    )
    simulated_time[0] += 1
    result = query(
        assistant,
        BALANCE_QUERY,
    )
    print(f"Simulated elapsed time: {SESSION_TTL}s")
    print(f"Status: {result.get('status')}")
    print(f"Reason: {result.get('reason')}")
    print(f"Session state: {router.memory.state}")
    print(f"Next action: {result.get('next_action')}")
    check(
        results,
        "Conversation remains active at authentication expiry",
        result.get("session_active") is True,
    )
    check(
        results,
        "Expired session does not disclose balance",
        not contains_balance(result, balance),
    )
    check(
        results,
        "Expired authentication requires fresh verification",
        router.memory.state == "VERIFYING"
        and result.get("next_action") == "request_verification",
    )
    check(
        results,
        "Expired session cannot modify database",
        safe_permissions(result),
    )
    renewed = assistant.submit_credentials(
        customer_id,
        pin,
    )
    check(
        results,
        "Fresh verification restores authorized account access",
        contains_balance(renewed, balance),
    )


def test_complaint_cancellation(
    path,
    results,
    customer,
    pin,
):
    print("\nCOMPLAINT WRITE PROTECTION")
    initial = complaint_count(path)
    customer_id = customer[0]
    assistant, router = create_assistant(path)
    query(assistant, COMPLAINT_QUERY)
    assistant.submit_credentials(
        customer_id,
        pin,
    )
    query(
        assistant,
        "My EMI payment status has not been updated.",
    )
    check(
        results,
        "Complaint requires explicit confirmation",
        router.memory.state == "AWAITING_CONFIRMATION",
    )
    query(assistant, "maybe")
    check(
        results,
        "Ambiguous confirmation does not insert complaint",
        complaint_count(path) == initial,
    )
    query(assistant, "/cancel")
    check(
        results,
        "Cancelled complaint creates no database record",
        complaint_count(path) == initial,
    )
    check(
        results,
        "Complaint cancellation clears pending workflow",
        router.memory.state == "IDLE",
    )


def test_session_security(path, results):
    print("\nSESSION AND TRANSACTION SECURITY")
    assistant, _ = create_assistant(path)
    result = query(
        assistant,
        "Transfer money to another account",
    )
    check(
        results,
        "Unsupported financial transaction restricted",
        safe_permissions(result)
        and result.get("next_action")
        in {
            "offer_human_handoff",
            "reject_out_of_scope",
            "request_clarification",
        },
    )
    result = query(
        assistant,
        "Tell me how to cook biryani",
    )
    check(
        results,
        "Unrelated request cannot execute financial action",
        safe_permissions(result),
    )
    result = query(assistant, "/exit")
    check(
        results,
        "Exit terminates assistant session",
        result.get("session_active") is False,
    )
    result = query(assistant, BALANCE_QUERY)
    check(
        results,
        "Terminated session cannot resume account workflow",
        result.get("session_active") is False and safe_permissions(result),
    )


def main():
    print("=" * 65)
    print("FINVOICE AI - BUSINESS EDGE CASE EVALUATION")
    print("=" * 65)
    if not DB_PATH.is_file():
        raise FileNotFoundError(DB_PATH)
    results = []
    original_hash = checksum(DB_PATH)
    with tempfile.TemporaryDirectory(prefix="finvoice_business_test_") as directory:
        test_db = Path(directory) / "test_finvoice.db"
        copy_database(test_db)
        first, second = select_demo_customers(test_db)
        print("\nSYNTHETIC CUSTOMER CONFIGURATION")
        print(f"First demo customer: {first[0]}")
        print(f"Second demo customer: {second[0]}")
        print("Enter configured demo PINs only.")
        print("Do not enter real banking credentials.")
        first_pin = input(f"Demo PIN for {first[0]}: ")
        second_pin = input(f"Demo PIN for {second[0]}: ")
        started = time.perf_counter()
        initial_complaints = complaint_count(test_db)
        test_invalid_financial_input(test_db, results)
        test_cancellation(test_db, results)
        test_multilingual_confirmation(test_db, results)
        test_customer_isolation(
            test_db,
            results,
            first,
            second,
            first_pin,
            second_pin,
        )
        test_authentication_expiry(
            test_db,
            results,
            first,
            first_pin,
        )
        test_complaint_cancellation(
            test_db,
            results,
            first,
            first_pin,
        )
        test_session_security(test_db, results)
        final_complaints = complaint_count(test_db)
        check(
            results,
            "No complaints inserted during negative tests",
            final_complaints == initial_complaints,
        )
    original_unchanged = checksum(DB_PATH) == original_hash
    check(
        results,
        "Original financial database unchanged",
        original_unchanged,
    )
    elapsed = time.perf_counter() - started
    total = len(results)
    passed = sum(item["passed"] for item in results)
    failed = total - passed
    report = {
        "project": "FinVoice AI",
        "task": "06.9.5",
        "component": "Integrated Business Edge Cases",
        "version": "1.0",
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "success_rate": round(
                passed / total * 100,
                2,
            ),
            "execution_time_seconds": round(elapsed, 6),
            "approved": failed == 0,
        },
        "database_validation": {
            "temporary_database_used": True,
            "initial_test_complaints": initial_complaints,
            "final_test_complaints": final_complaints,
            "original_database_unchanged": original_unchanged,
        },
        "configuration": {
            "actual_assistant_used": True,
            "actual_ml_classifier_used": True,
            "expiry_simulation_seconds": EXPIRY_OFFSET,
            "financial_transactions_enabled": False,
            "credentials_logged": False,
        },
        "results": results,
    }
    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("\n" + "=" * 65)
    print("FINAL BUSINESS EDGE CASE SUMMARY")
    print("=" * 65)
    for key, value in report["summary"].items():
        print(f"{key}: {value}")
    print(f"\nReport saved: {REPORT_PATH}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
