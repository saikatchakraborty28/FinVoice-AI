import json
import time
from pathlib import Path

from customer_verification import CustomerVerification
from database_service import DatabaseService
from session_memory import SessionMemory

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "business"


def main():
    start = time.perf_counter()
    results = []
    simulated_time = [1000.0]
    database = DatabaseService()
    verification = CustomerVerification(
        database=database,
        clock=lambda: simulated_time[0],
    )
    memory = SessionMemory(
        verification=verification,
        clock=lambda: simulated_time[0],
    )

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

    check("Session initialized", memory.active)
    check("Initial state IDLE", memory.state == "IDLE")
    check(
        "Unique session identifier",
        len(memory.session_id) == 32,
    )
    check(
        "Default language English",
        memory.language == "en",
    )
    check(
        "Hindi language supported",
        memory.set_language("hi"),
    )
    check(
        "Bengali language supported",
        memory.set_language("bn"),
    )
    check(
        "Unsupported language rejected",
        not memory.set_language("fr"),
    )
    check(
        "Invalid language type rejected",
        not memory.set_language([]),
    )
    check(
        "Invalid state transition rejected",
        not memory.transition("EXECUTING"),
    )
    check(
        "Unknown intent rejected",
        not memory.begin_intent("unknown"),
    )
    check(
        "Valid intent initialized",
        memory.begin_intent("emi_calculation"),
    )
    check(
        "Current intent retained",
        memory.current_intent == "emi_calculation",
    )
    check(
        "Overlapping intent rejected",
        not memory.begin_intent("loan_status"),
    )
    check(
        "Input collection state supported",
        memory.transition("COLLECTING_INPUT"),
    )
    check(
        "Principal stored",
        memory.set_slot("principal", 100000),
    )
    check(
        "Interest rate stored",
        memory.set_slot("annual_interest", 12),
    )
    check(
        "Loan tenure stored",
        memory.set_slot("tenure_months", 24),
    )
    check(
        "Financial parameters retained",
        memory.get_slots()
        == {
            "principal": 100000,
            "annual_interest": 12,
            "tenure_months": 24,
        },
    )
    check(
        "Negative principal rejected",
        not memory.set_slot("principal", -1000),
    )
    check(
        "Invalid interest rejected",
        not memory.set_slot("annual_interest", 100),
    )
    check(
        "Fractional tenure rejected",
        not memory.set_slot("tenure_months", 12.5),
    )
    check(
        "Boolean parameter rejected",
        not memory.set_slot("principal", True),
    )
    check(
        "NaN parameter rejected",
        not memory.set_slot("principal", float("nan")),
    )
    check(
        "Infinite parameter rejected",
        not memory.set_slot("principal", float("inf")),
    )
    check(
        "PIN storage prohibited",
        not memory.set_slot("pin", "4821"),
    )
    check(
        "Token storage in slots prohibited",
        not memory.set_slot("session_token", "secret"),
    )
    check(
        "Unknown slot rejected",
        not memory.set_slot("unknown", 100),
    )
    slots = memory.get_slots()
    slots["principal"] = 1
    check(
        "Slot copy protects internal state",
        memory.get_slots()["principal"] == 100000,
    )
    check(
        "Confirmation state supported",
        memory.transition("AWAITING_CONFIRMATION"),
    )
    check(
        "Execution state supported",
        memory.transition("EXECUTING"),
    )
    check(
        "Response state supported",
        memory.transition("RESPONDING"),
    )
    check(
        "Turn recorded",
        memory.record_turn("success"),
    )
    check(
        "Intent completed",
        memory.finish_intent(),
    )
    check(
        "Completed intent slots cleared",
        memory.get_slots() == {},
    )
    check(
        "Next intent initialized",
        memory.begin_intent("loan_status"),
    )
    check(
        "Previous intent retained",
        memory.previous_intent == "emi_calculation",
    )
    check(
        "Verification state supported",
        memory.transition("VERIFYING"),
    )
    check(
        "Unauthenticated access blocked",
        memory.get_authorization() is None,
    )
    check(
        "Fake authentication rejected",
        not memory.bind_authentication(
            {
                "verified": True,
                "customer_id": "C1001",
                "session_token": "fake-token",
            }
        ),
    )
    auth = verification.verify("C1001", "4821")
    check(
        "Valid authentication bound",
        memory.bind_authentication(auth),
    )
    check(
        "Authentication retained",
        memory.is_authenticated(),
    )
    check(
        "Correct customer context retained",
        memory.get_authorization()["customer_id"] == "C1001",
    )
    check(
        "Owned loan selection accepted",
        memory.select_loan("L1001"),
    )
    check(
        "Cross-customer loan selection rejected",
        not memory.select_loan("L1002"),
    )
    check(
        "Unknown loan selection rejected",
        not memory.select_loan("L9999"),
    )
    check(
        "Selected loan retained",
        memory.selected_loan_id == "L1001",
    )
    memory.finish_intent()
    memory.begin_intent("payment_due")
    check(
        "Authentication retained across intents",
        memory.is_authenticated(),
    )
    check(
        "Loan retained across intents",
        memory.selected_loan_id == "L1001",
    )
    for _ in range(25):
        memory.record_turn("success")
    context = memory.get_context()
    check(
        "History bounded to 20 turns",
        len(context["history"]) == 20,
    )
    check(
        "Total turn count retained",
        context["turn_count"] == 26,
    )
    check(
        "Old history entries removed",
        context["history"][0]["turn_id"] == 7,
    )
    serialized = json.dumps(context)
    check(
        "Authentication token excluded from context",
        auth["session_token"] not in serialized,
    )
    check(
        "Customer PIN excluded from context",
        "4821" not in serialized,
    )
    check(
        "Customer identifier excluded from context",
        "C1001" not in serialized,
    )
    check(
        "Loan identifier excluded from context",
        "L1001" not in serialized,
    )
    check(
        "Invalid history status rejected",
        not memory.record_turn("secret"),
    )
    context["history"].clear()
    check(
        "History copy protects internal state",
        len(memory.get_context()["history"]) == 20,
    )
    safe_context_example = memory.get_context()
    simulated_time[0] += 200
    memory.touch()
    simulated_time[0] += 101
    check(
        "Authentication expiry enforced",
        not memory.is_authenticated(),
    )
    check(
        "Expired authentication clears customer context",
        memory.customer_id is None,
    )
    check(
        "Expired authentication clears selected loan",
        memory.selected_loan_id is None,
    )
    check(
        "Session remains active after auth expiry",
        memory.ensure_active(),
    )
    simulated_time[0] += 300
    check(
        "Inactive session expires",
        not memory.ensure_active(),
    )
    check(
        "Expired session enters ENDED state",
        memory.state == "ENDED",
    )
    check(
        "Expired session history cleared",
        len(memory.history) == 0,
    )
    check(
        "Expired session cannot accept new intent",
        not memory.begin_intent("greeting"),
    )
    old_session_id = memory.session_id
    memory.reset()
    check(
        "Session reset creates new identifier",
        memory.session_id != old_session_id,
    )
    check(
        "Reset restores IDLE state",
        memory.state == "IDLE" and memory.active,
    )
    check(
        "Reset clears authentication",
        memory.get_authorization() is None,
    )
    auth = verification.verify("C1002", "7359")
    memory.bind_authentication(auth)
    memory.select_loan("L1002")
    check(
        "New customer authentication supported",
        memory.customer_id == "C1002",
    )
    check(
        "New customer loan selection supported",
        memory.selected_loan_id == "L1002",
    )
    memory.logout()
    check(
        "Logout clears authentication",
        not memory.is_authenticated(),
    )
    check(
        "Logout clears selected loan",
        memory.selected_loan_id is None,
    )
    check(
        "Logout clears intent context",
        memory.current_intent is None,
    )
    memory.end_session()
    check(
        "Explicit session termination supported",
        not memory.active and memory.state == "ENDED",
    )
    check(
        "Ended session rejects activity",
        not memory.touch(),
    )
    total = len(results)
    passed = sum(item["passed"] for item in results)
    report = {
        "project": "FinVoice AI",
        "task": "06.7",
        "component": "Session Memory and Conversation State",
        "version": "1.0",
        "configuration": {
            "session_timeout_seconds": 300,
            "maximum_history": 20,
            "persistent_memory": False,
            "authentication_required_for_account_data": True,
            "raw_conversation_logging": False,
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
            "safe_session_context": safe_context_example,
            "ended_session": memory.get_context(),
        },
        "results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / "session_memory_report.json"
    path.write_text(
        json.dumps(report, indent=4, allow_nan=False),
        encoding="utf-8",
    )
    print("\nTEST SUMMARY")
    print(json.dumps(report["summary"], indent=4))
    print(f"\nReport saved: {path}")
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
