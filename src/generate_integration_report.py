import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports" / "integration"
XML_FILE = REPORT_DIR / "regression_report.xml"
JSON_FILE = REPORT_DIR / "integration_report.json"

EXPECTED_TESTS = 197


def generate_report():
    if not XML_FILE.is_file():
        raise FileNotFoundError(f"Regression report not found: {XML_FILE}")

    root = ET.parse(XML_FILE).getroot()

    test_cases = root.findall(".//testcase")

    if not test_cases:
        raise ValueError("No test cases found.")

    modules = defaultdict(
        lambda: {
            "total": 0,
            "passed": 0,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
            "execution_time": 0.0,
        }
    )

    for case in test_cases:
        module = case.get("classname", "unknown").split(".")[-1]

        stats = modules[module]

        stats["total"] += 1

        stats["execution_time"] += float(case.get("time", 0))

        if case.find("failure") is not None:
            stats["failed"] += 1

        elif case.find("error") is not None:
            stats["errors"] += 1

        elif case.find("skipped") is not None:
            stats["skipped"] += 1

        else:
            stats["passed"] += 1

    total = len(test_cases)

    passed = sum(item["passed"] for item in modules.values())

    failed = sum(item["failed"] for item in modules.values())

    errors = sum(item["errors"] for item in modules.values())

    skipped = sum(item["skipped"] for item in modules.values())

    success_rate = round(passed / total * 100, 2)

    for stats in modules.values():
        stats["execution_time"] = round(stats["execution_time"], 4)

        stats["success_rate"] = round(
            stats["passed"] / stats["total"] * 100,
            2,
        )

    suite = root if root.tag == "testsuite" else root.find("testsuite")

    execution_time = float(suite.get("time", 0)) if suite is not None else None

    regression_passed = (
        total == EXPECTED_TESTS
        and passed == total
        and failed == 0
        and errors == 0
        and skipped == 0
    )

    report = {
        "project": "FinVoice AI",
        "report_version": "1.0",
        "task_id": "04.7.8",
        "generated_at": datetime.now(UTC).isoformat(),
        "component_versions": {
            "intent_classifier": "2.2",
            "speech_to_text": "1.3.1",
            "stt_safety": "1.3",
            "input_handler": "1.0",
            "input_pipeline": "1.0",
        },
        "regression_summary": {
            "expected_tests": EXPECTED_TESTS,
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "skipped": skipped,
            "success_rate": success_rate,
            "execution_time_seconds": execution_time,
        },
        "module_results": dict(modules),
        "supported_languages": [
            "English",
            "Hindi",
            "Bengali",
        ],
        "supported_input_modes": [
            "voice",
            "text",
        ],
        "verified_capabilities": [
            "Text validation and normalization",
            "Multilingual typed input",
            "Simulated confirmed voice input",
            "Automatic typed fallback",
            "Intent classification",
            "Confidence-based routing",
            "Account verification routing",
            "Unconfirmed input rejection",
            "Unsupported action restriction",
            "Session termination",
        ]
        if regression_passed
        else [],
        "known_limitations": [
            "Multilingual STT accuracy requires improvement.",
            "Voice integration tests use simulated recordings.",
            "Regression success does not equal ML accuracy.",
            "Customer authentication is not implemented.",
            "Financial execution remains disabled.",
            "Production readiness has not been established.",
        ],
        "approval": {
            "regression_passed": regression_passed,
            "prototype_integration_approved": (regression_passed),
            "production_approved": False,
            "ready_for_task_05": regression_passed,
        },
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    JSON_FILE.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("=" * 65)
    print("FINVOICE AI - FINAL INTEGRATION REPORT")
    print("=" * 65)

    print(f"Total tests       : {total}")
    print(f"Passed tests      : {passed}")
    print(f"Failed tests      : {failed}")
    print(f"Errors            : {errors}")
    print(f"Skipped tests     : {skipped}")
    print(f"Success rate      : {success_rate:.2f}%")
    print(f"Execution time    : {execution_time}s")

    print("\nMODULE RESULTS")

    for name, stats in sorted(modules.items()):
        print(f"{name}: {stats['passed']}/{stats['total']} passed")

    print("\nAPPROVAL STATUS")

    print(
        "Prototype integration:",
        "APPROVED" if regression_passed else "REJECTED",
    )

    print("Production deployment: NOT APPROVED")

    print(
        "Ready for Task 05:",
        "YES" if regression_passed else "NO",
    )

    print(f"\nReport saved: {JSON_FILE}")

    return report


if __name__ == "__main__":
    result = generate_report()

    if not result["approval"]["regression_passed"]:
        raise SystemExit(1)
