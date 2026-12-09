import json
import time
from pathlib import Path

from business_orchestrator import BusinessOrchestrator

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "business"


def main():
    start = time.perf_counter()
    results = []
    simulated_time = [1000.0]
    orchestrator = BusinessOrchestrator(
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

    health = orchestrator.get_health_status()
    check(
        "Database initialized",
        health["database_initialized"],
    )
    check(
        "Shared database across services",
        health["shared_database"],
    )
    check(
        "Shared authentication across services",
        health["shared_authentication"],
    )
    check(
        "Session initialized",
        health["session_active"],
    )
    check(
        "Three supported languages",
        health["supported_languages"] == ["bn", "en", "hi"],
    )
    check(
        "Six supported business intents",
        len(health["business_intents"]) == 6,
    )
    check(
        "Financial transactions disabled",
        health["financial_transactions_enabled"] is False,
    )
    context = orchestrator.get_context()
    check(
        "Initial state IDLE",
        context["state"] == "IDLE",
    )
    check(
        "Initial authentication disabled",
        not context["authenticated"],
    )
    check(
        "No initial pending operation",
        context["pending_operation"] is None,
    )
    check(
        "No initial pending confirmation",
        not context["confirmation_pending"],
    )
    auth = orchestrator.verification.verify("C1001", "4821")
    check(
        "Demo customer verified",
        auth["verified"],
    )
    check(
        "Authentication bound to session",
        orchestrator.memory.bind_authentication(auth),
    )
    authorization = orchestrator.memory.get_authorization()
    check(
        "Payment service recognizes shared authentication",
        orchestrator.payment_service.get_emi_status(
            authorization["customer_id"],
            authorization["session_token"],
        )["status"]
        == "success",
    )
    check(
        "Loan service recognizes shared authentication",
        orchestrator.loan_service.get_loan_status(
            authorization["customer_id"],
            authorization["session_token"],
        )["status"]
        == "success",
    )
    check(
        "Complaint service recognizes shared authentication",
        orchestrator.complaint_service.get_complaints(
            authorization["customer_id"],
            authorization["session_token"],
        )["status"]
        == "success",
    )
    check(
        "Cross-customer access rejected",
        orchestrator.payment_service.get_emi_status(
            "C1002",
            authorization["session_token"],
        )["status"]
        == "rejected",
    )
    safe_context = orchestrator.get_context()
    serialized = json.dumps(safe_context)
    check(
        "Authentication token excluded from context",
        auth["session_token"] not in serialized,
    )
    check(
        "Customer PIN excluded from context",
        "4821" not in serialized,
    )
    check(
        "Customer ID excluded from context",
        "C1001" not in serialized,
    )
    slots = {
        "principal": 100000,
        "annual_interest": 12,
        "tenure_months": 24,
    }
    prepared = orchestrator.confirmation.prepare_emi(
        orchestrator.memory.session_id,
        slots,
    )
    check(
        "EMI confirmation prepared",
        prepared["status"] == "confirmation_required",
    )
    orchestrator._confirmation_token = prepared["data"]["confirmation_token"]
    orchestrator._pending_operation = "emi_calculation"
    check(
        "Pending confirmation represented safely",
        orchestrator.get_context()["confirmation_pending"],
    )
    check(
        "Confirmation token excluded from context",
        orchestrator._confirmation_token not in json.dumps(orchestrator.get_context()),
    )
    result = orchestrator.cancel_current_request()
    check(
        "Cancellation successful",
        result["status"] == "cancelled",
    )
    check(
        "Cancellation clears confirmation engine",
        orchestrator.confirmation.pending is None,
    )
    check(
        "Cancellation clears complaint preparation",
        orchestrator.complaint_service.pending is None,
    )
    check(
        "Cancellation clears orchestration context",
        orchestrator._pending_operation is None
        and orchestrator._confirmation_token is None,
    )
    check(
        "Cancellation preserves valid authentication",
        orchestrator.memory.is_authenticated(),
    )
    prepared = orchestrator.confirmation.prepare_emi(
        orchestrator.memory.session_id,
        slots,
    )
    orchestrator._confirmation_token = prepared["data"]["confirmation_token"]
    orchestrator.logout()
    check(
        "Logout clears authentication",
        not orchestrator.memory.is_authenticated(),
    )
    check(
        "Logout clears pending confirmation",
        orchestrator.confirmation.pending is None,
    )
    check(
        "Old token rejected after logout",
        not orchestrator.verification.authorize(
            auth["session_token"],
            "C1001",
        ),
    )
    old_session_id = orchestrator.memory.session_id
    orchestrator.reset_session()
    check(
        "Reset creates new session",
        orchestrator.memory.session_id != old_session_id,
    )
    check(
        "Reset restores IDLE state",
        orchestrator.memory.state == "IDLE",
    )
    prepared = orchestrator.confirmation.prepare_emi(
        orchestrator.memory.session_id,
        slots,
    )
    orchestrator._confirmation_token = prepared["data"]["confirmation_token"]
    simulated_time[0] += 300
    check(
        "Inactive session expires",
        not orchestrator.ensure_active(),
    )
    check(
        "Expiry clears pending confirmation",
        orchestrator.confirmation.pending is None,
    )
    check(
        "Expiry clears orchestration token",
        orchestrator._confirmation_token is None,
    )
    orchestrator.reset_session()
    result = orchestrator.end_session()
    check(
        "Explicit termination successful",
        result["status"] == "ended",
    )
    check(
        "Terminated session inactive",
        not orchestrator.ensure_active(),
    )
    check(
        "Terminated session cannot retain pending data",
        orchestrator.get_context()["pending_operation"] is None,
    )
    total = len(results)
    passed = sum(item["passed"] for item in results)
    report = {
        "project": "FinVoice AI",
        "task": "06.9.1",
        "component": "Business Orchestrator Initialization",
        "version": "1.0",
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "success_rate": round(passed / total * 100, 2),
            "execution_time_seconds": round(time.perf_counter() - start, 6),
            "approved": passed == total,
        },
        "health": health,
        "examples": {
            "authenticated_context": safe_context,
            "ended_context": orchestrator.get_context(),
        },
        "results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / "business_orchestrator_init_report.json"
    path.write_text(
        json.dumps(
            report,
            indent=4,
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
