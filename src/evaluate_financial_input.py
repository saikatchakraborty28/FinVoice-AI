import json
import time
from pathlib import Path

from confirmation_engine import ConfirmationEngine
from financial_input_handler import FinancialInputHandler

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "business"


def main():
    start = time.perf_counter()
    results = []
    handler = FinancialInputHandler()
    simulated_time = [1000.0]
    engine = ConfirmationEngine(clock=lambda: simulated_time[0])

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

    amount_cases = [
        ("100000", 100000),
        ("1,00,000", 100000),
        ("100,000", 100000),
        ("1 lakh", 100000),
        ("2.5 lakhs", 250000),
        ("50 thousand", 50000),
        ("50k", 50000),
        ("1 crore", 10000000),
        ("INR 100000", 100000),
        ("Rs. 100000", 100000),
        ("\u20b9100000", 100000),
        ("\u0967\u0966\u0966\u0966\u0966\u0966", 100000),
        ("\u09e7\u09e6\u09e6\u09e6\u09e6\u09e6", 100000),
        ("2 \u0932\u093e\u0916", 200000),
        ("2 \u09b2\u09be\u0996", 200000),
        ("1000.50", 1000.50),
        ("1000", 1000),
        ("100000000", 100000000),
    ]
    for text, expected in amount_cases:
        result = handler.parse_amount(text)
        check(
            f"Valid amount: {text}",
            result["valid"] and result["value"] == expected,
        )
    invalid_amounts = [
        "",
        "-100000",
        "999",
        "100000001",
        "NaN",
        "Infinity",
        "1,2,3,4",
        "1000.001",
        "100000 or 200000",
        "100000 dollars",
        "abc",
        None,
        True,
    ]
    for text in invalid_amounts:
        check(
            f"Invalid amount: {text!r}",
            not handler.parse_amount(text)["valid"],
        )
    interest_cases = [
        ("12", 12),
        ("12%", 12),
        ("12.5 percent", 12.5),
        ("0", 0),
        ("60", 60),
        ("\u0967\u0968%", 12),
        ("\u09e7\u09e8%", 12),
        ("12 \u092a\u094d\u0930\u0924\u093f\u0936\u0924", 12),
        ("12 \u09b6\u09a4\u09be\u0982\u09b6", 12),
    ]
    for text, expected in interest_cases:
        result = handler.parse_interest(text)
        check(
            f"Valid interest: {text}",
            result["valid"] and result["value"] == expected,
        )
    for text in [
        "-1",
        "60.01",
        "100%",
        "NaN",
        "12 or 15",
        "",
    ]:
        check(
            f"Invalid interest: {text!r}",
            not handler.parse_interest(text)["valid"],
        )
    tenure_cases = [
        ("24", 24),
        ("24 months", 24),
        ("2 years", 24),
        ("1.5 years", 18),
        ("1 month", 1),
        ("30 years", 360),
        ("\u0968\u096a", 24),
        ("\u09e8\u09ea", 24),
        ("2 \u0938\u093e\u0932", 24),
        ("2 \u09ac\u099b\u09b0", 24),
        ("24 \u09ae\u09be\u09b8", 24),
    ]
    for text, expected in tenure_cases:
        result = handler.parse_tenure(text)
        check(
            f"Valid tenure: {text}",
            result["valid"] and result["value"] == expected,
        )
    for text in [
        "0",
        "-12",
        "361 months",
        "31 years",
        "12.5 months",
        "2 decades",
        "",
    ]:
        check(
            f"Invalid tenure: {text!r}",
            not handler.parse_tenure(text)["valid"],
        )
    for text in [
        "yes",
        "YES",
        "confirm",
        "yes!",
        "\u0939\u093e\u0901",
        "\u09b9\u09cd\u09af\u09be\u0981",
    ]:
        check(
            f"Affirmative confirmation: {text}",
            engine.interpret(text) == "confirmed",
        )
    for text in [
        "no",
        "cancel",
        "stop",
        "\u0928\u0939\u0940\u0902",
        "\u09a8\u09be",
    ]:
        check(
            f"Cancellation: {text}",
            engine.interpret(text) == "cancelled",
        )
    for text in [
        "maybe",
        "yes but no",
        "do not confirm",
        "not sure",
        "",
    ]:
        check(
            f"Ambiguous confirmation: {text!r}",
            engine.interpret(text) == "unclear",
        )
    session_id = "test-session-001"
    slots = {
        "principal": 100000,
        "annual_interest": 12,
        "tenure_months": 24,
    }
    result = engine.prepare_emi(session_id, {})
    check(
        "Missing parameters detected",
        result["status"] == "collecting_input"
        and len(result["data"]["missing_fields"]) == 3,
    )
    result = engine.prepare_emi(session_id, {"principal": 100000})
    check(
        "Partial parameters retained",
        result["data"]["missing_fields"] == ["annual_interest", "tenure_months"],
    )
    check(
        "Unsupported field rejected",
        not handler.parse("pin", "4821")["valid"],
    )
    check(
        "Invalid session rejected",
        engine.prepare_emi("", slots)["status"] == "rejected",
    )
    check(
        "Invalid financial parameters rejected",
        engine.prepare_emi(
            session_id,
            {**slots, "principal": -100000},
        )["status"]
        == "rejected",
    )
    check(
        "Confirmation without preparation rejected",
        engine.confirm(session_id, "fake", "yes")["status"] == "rejected",
    )
    prepared = engine.prepare_emi(session_id, slots)
    check(
        "Explicit confirmation required",
        prepared["status"] == "confirmation_required",
    )
    check(
        "Preparation does not calculate EMI",
        "monthly_emi" not in prepared["data"],
    )
    token = prepared["data"]["confirmation_token"]
    check(
        "Invalid token rejected",
        engine.confirm(session_id, "fake", "yes")["reason"]
        == "invalid_confirmation_token",
    )
    check(
        "Cross-session confirmation rejected",
        engine.confirm("another-session", token, "yes")["reason"] == "session_mismatch",
    )
    check(
        "Unclear confirmation does not calculate",
        engine.confirm(session_id, token, "maybe")["status"] == "confirmation_required",
    )
    calculation = engine.confirm(session_id, token, "yes")
    check(
        "Confirmed EMI calculation successful",
        calculation["status"] == "success",
    )
    check(
        "Correct monthly EMI",
        calculation["data"]["monthly_emi"] == 4707.35,
    )
    check(
        "Financial transaction remains disabled",
        calculation["can_execute_financial_action"] is False,
    )
    check(
        "Confirmation replay rejected",
        engine.confirm(session_id, token, "yes")["status"] == "rejected",
    )
    prepared = engine.prepare_emi(session_id, slots)
    token = prepared["data"]["confirmation_token"]
    check(
        "Customer cancellation accepted",
        engine.confirm(session_id, token, "no")["status"] == "cancelled",
    )
    check(
        "Cancelled request cannot execute",
        engine.confirm(session_id, token, "yes")["status"] == "rejected",
    )
    prepared = engine.prepare_emi(session_id, slots)
    token = prepared["data"]["confirmation_token"]
    simulated_time[0] += 120
    check(
        "Expired confirmation rejected",
        engine.confirm(session_id, token, "yes")["reason"] == "confirmation_expired",
    )
    prepared = engine.prepare_emi(session_id, slots)
    old_token = prepared["data"]["confirmation_token"]
    prepared = engine.prepare_emi(session_id, slots)
    new_token = prepared["data"]["confirmation_token"]
    check(
        "New request creates new token",
        old_token != new_token,
    )
    check(
        "Superseded confirmation rejected",
        engine.confirm(session_id, old_token, "yes")["status"] == "rejected",
    )
    engine.cancel()
    check(
        "Explicit reset clears pending confirmation",
        engine.pending is None,
    )
    prepared = engine.prepare_emi(session_id, slots)
    token = prepared["data"]["confirmation_token"]
    prepared["data"]["parameters"]["principal"] = 1
    protected_result = engine.confirm(session_id, token, "yes")
    check(
        "Prepared parameters protected from mutation",
        protected_result["status"] == "success"
        and protected_result["data"]["principal"] == 100000,
    )
    total = len(results)
    passed = sum(item["passed"] for item in results)
    report = {
        "project": "FinVoice AI",
        "task": "06.8",
        "component": "Financial Input and Confirmation",
        "version": "1.0",
        "configuration": {
            "supported_languages": ["en", "hi", "bn"],
            "confirmation_ttl_seconds": 120,
            "financial_transactions_enabled": False,
            "confirmation_required": True,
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
            "confirmed_emi": calculation,
            "multilingual_amount": handler.parse_amount("2 \u09b2\u09be\u0996"),
            "multilingual_tenure": handler.parse_tenure("2 \u0938\u093e\u0932"),
        },
        "results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / "financial_input_report.json"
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
