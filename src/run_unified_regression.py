import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "finvoice.db"
REPORT_PATH = ROOT / "reports" / "regression" / "unified_regression_report.json"
EXPECTED_PYTEST_COUNT = 255
TIMEOUT_SECONDS = 300
BUSINESS_SUITES = [
    ("database_service", 14),
    ("customer_verification", 22),
    ("emi_calculator", 39),
    ("payment_service", 34),
    ("loan_service", 40),
    ("complaint_service", 41),
    ("session_memory", 75),
    ("financial_input", 102),
    ("business_orchestrator_init", 39),
    ("account_intent_router", 61),
    ("financial_workflow_router", 61),
    ("integrated_assistant", 42),
    ("business_edge_cases", 42),
]


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_workspace(workspace):
    directories = (
        "src",
        "tests",
        "data",
        "models",
        "knowledge_base",
        "audio",
        "config",
    )
    for name in directories:
        source = ROOT / name
        if not source.is_dir():
            continue
        destination = workspace / name
        shutil.copytree(
            source,
            destination,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc",
                "finvoice.db",
                "finvoice.db-wal",
                "finvoice.db-shm",
                "finvoice.db-journal",
            ),
        )
    for name in (
        "pyproject.toml",
        "pytest.ini",
        "conftest.py",
    ):
        source = ROOT / name
        if source.is_file():
            shutil.copy2(
                source,
                workspace / name,
            )
    database = workspace / "data" / "finvoice.db"
    database.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    with (
        closing(
            sqlite3.connect(
                DB_PATH.as_uri() + "?mode=ro",
                uri=True,
            )
        ) as source,
        closing(sqlite3.connect(database)) as target,
    ):
        source.backup(target)
    for directory in (
        "business",
        "integration",
        "regression",
        "assistant",
        "knowledge",
        "stt",
    ):
        (workspace / "reports" / directory).mkdir(
            parents=True,
            exist_ok=True,
        )
    return database


def find_evaluator(workspace, suite):
    source_dir = workspace / "src"
    if suite == "business_edge_cases":
        path = source_dir / "run_business_edge_cases.py"
        if path.is_file():
            return path
        return None
    report_name = f"{suite}_report.json"
    preferred_names = (
        f"evaluate_{suite}.py",
        f"{suite}.py",
        f"test_{suite}.py",
    )
    if suite == "business_orchestrator_init":
        preferred_names += (
            "evaluate_business_orchestrator.py",
            "business_orchestrator.py",
        )
    for name in preferred_names:
        path = source_dir / name
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8-sig")
        if report_name in source and "__main__" in source:
            return path
    matches = []
    for path in sorted(source_dir.glob("*.py")):
        source = path.read_text(encoding="utf-8-sig")
        if report_name in source and "__main__" in source:
            matches.append(path)
    if len(matches) == 1:
        return matches[0]
    return None


def run_command(workspace, arguments):
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUTF8"] = "1"
    environment["PYTHONPATH"] = str(workspace / "src")
    started = time.perf_counter()
    try:
        result = subprocess.run(
            [sys.executable, *arguments],
            cwd=workspace,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
        return {
            "return_code": result.returncode,
            "timed_out": False,
            "execution_time_seconds": round(
                time.perf_counter() - started,
                6,
            ),
        }
    except subprocess.TimeoutExpired:
        return {
            "return_code": None,
            "timed_out": True,
            "execution_time_seconds": round(
                time.perf_counter() - started,
                6,
            ),
        }


def empty_result(name, expected, reason):
    return {
        "suite": name,
        "expected_tests": expected,
        "total_tests": 0,
        "passed": 0,
        "failed": 0,
        "skipped": 0,
        "approved": False,
        "reason": reason,
    }


def normalize_report(report):
    summary = report.get(
        "summary",
        report,
    )
    total = summary.get(
        "total_tests",
        summary.get("total"),
    )
    passed = summary.get(
        "passed",
        summary.get("passed_tests"),
    )
    failed = summary.get(
        "failed",
        summary.get("failed_tests"),
    )
    skipped = summary.get(
        "skipped",
        summary.get("skipped_tests", 0),
    )
    results = report.get("results")
    if isinstance(results, list) and results:
        flags = [item.get("passed") for item in results if isinstance(item, dict)]
        if len(flags) == len(results) and all(isinstance(flag, bool) for flag in flags):
            total = len(flags)
            passed = sum(flags)
            failed = total - passed
            skipped = 0
    if not all(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0
        for value in (total, passed, failed, skipped)
    ):
        raise ValueError("Report does not contain valid test counts.")
    approved = (
        total > 0
        and passed == total
        and failed == 0
        and skipped == 0
        and summary.get("approved") is not False
    )
    return {
        "total_tests": total,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "approved": approved,
    }


def run_pytest_suite(workspace):
    xml_path = workspace / "reports" / "regression" / "pytest_regression.xml"
    command = run_command(
        workspace,
        [
            "-m",
            "pytest",
            "tests",
            "-q",
            "--tb=short",
            f"--junitxml={xml_path}",
        ],
    )
    if not xml_path.is_file():
        result = empty_result(
            "pytest_regression",
            EXPECTED_PYTEST_COUNT,
            "pytest_report_missing",
        )
        result.update(command)
        return result
    root = ET.parse(xml_path).getroot()
    cases = list(root.iter("testcase"))
    total = len(cases)
    failed = sum(
        (case.find("failure") is not None or case.find("error") is not None)
        for case in cases
    )
    skipped = sum(case.find("skipped") is not None for case in cases)
    passed = total - failed - skipped
    approved = (
        command["return_code"] == 0
        and total >= EXPECTED_PYTEST_COUNT
        and failed == 0
        and skipped == 0
    )
    return {
        "suite": "pytest_regression",
        "expected_tests": EXPECTED_PYTEST_COUNT,
        "total_tests": total,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "approved": approved,
        **command,
    }


def run_business_suite(workspace, suite, expected):
    evaluator = find_evaluator(
        workspace,
        suite,
    )
    if evaluator is None:
        return empty_result(
            suite,
            expected,
            "evaluator_not_found_or_ambiguous",
        )
    report_name = f"{suite}_report.json"
    reports_dir = workspace / "reports"
    for old_report in reports_dir.rglob(report_name):
        old_report.unlink()
    command = run_command(
        workspace,
        ["-u", str(evaluator)],
    )
    matches = list(reports_dir.rglob(report_name))
    if len(matches) != 1:
        result = empty_result(
            suite,
            expected,
            "fresh_report_missing_or_ambiguous",
        )
        result["evaluator"] = evaluator.name
        result.update(command)
        return result
    try:
        report = json.loads(matches[0].read_text(encoding="utf-8-sig"))
        statistics = normalize_report(report)
    except (OSError, ValueError, TypeError):
        result = empty_result(
            suite,
            expected,
            "invalid_report",
        )
        result["evaluator"] = evaluator.name
        result.update(command)
        return result
    approved = (
        statistics["approved"]
        and statistics["total_tests"] >= expected
        and command["return_code"] == 0
    )
    return {
        "suite": suite,
        "evaluator": evaluator.name,
        "expected_tests": expected,
        **statistics,
        **command,
        "approved": approved,
    }


def display_result(result):
    status = "PASS" if result["approved"] else "FAIL"
    print(f"[{status}] {result['suite']}: {result['passed']}/{result['total_tests']}")
    if not result["approved"]:
        print(
            "  Reason:",
            result.get(
                "reason",
                "Test failure or incomplete coverage",
            ),
        )
        print(
            "  Return code:",
            result.get("return_code"),
        )


def build_report(
    results,
    original_unchanged,
    test_database_unchanged,
    elapsed,
):
    total = sum(item["total_tests"] for item in results)
    passed = sum(item["passed"] for item in results)
    failed = sum(item["failed"] for item in results)
    skipped = sum(item["skipped"] for item in results)
    expected = sum(item["expected_tests"] for item in results)
    approved_suites = sum(item["approved"] for item in results)
    approved = (
        approved_suites == len(results)
        and total >= expected
        and passed == total
        and failed == 0
        and skipped == 0
        and original_unchanged
        and test_database_unchanged
    )
    return {
        "project": "FinVoice AI",
        "task": "06.10",
        "component": "Unified Regression Testing",
        "version": "1.0",
        "configuration": {
            "isolated_workspace_used": True,
            "model_retraining": False,
            "financial_transactions_enabled": False,
        },
        "summary": {
            "total_suites": len(results),
            "approved_suites": approved_suites,
            "failed_suites": (len(results) - approved_suites),
            "expected_test_executions": expected,
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "success_rate": round(
                passed / total * 100,
                2,
            )
            if total
            else 0.0,
            "execution_time_seconds": round(
                elapsed,
                6,
            ),
            "approved": approved,
        },
        "database_validation": {
            "original_database_unchanged": (original_unchanged),
            "isolated_baseline_database_unchanged": (test_database_unchanged),
        },
        "results": results,
    }


def main():
    print("=" * 65)
    print("FINVOICE AI - UNIFIED REGRESSION TESTING V1.0")
    print("=" * 65)
    if not DB_PATH.is_file():
        raise FileNotFoundError(DB_PATH)
    started = time.perf_counter()
    original_hash = checksum(DB_PATH)
    results = []
    print("\nCreating isolated test workspace...")
    with tempfile.TemporaryDirectory(
        prefix="finvoice_regression_",
        dir=ROOT,
    ) as directory:
        workspace = Path(directory)
        test_database = prepare_workspace(workspace)
        test_database_hash = checksum(test_database)
        print("[PASS] Isolated workspace created")
        print("[PASS] Synthetic database copied")
        print("\nPHASE 1 - PYTEST REGRESSION")
        result = run_pytest_suite(workspace)
        results.append(result)
        display_result(result)
        print("\nPHASE 2 - BUSINESS REGRESSION")
        for suite, expected in BUSINESS_SUITES:
            print(f"\nEvaluating: {suite}")
            result = run_business_suite(
                workspace,
                suite,
                expected,
            )
            results.append(result)
            display_result(result)
        test_database_unchanged = checksum(test_database) == test_database_hash
    original_unchanged = checksum(DB_PATH) == original_hash
    report = build_report(
        results,
        original_unchanged,
        test_database_unchanged,
        time.perf_counter() - started,
    )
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
    print("FINAL UNIFIED REGRESSION REPORT")
    print("=" * 65)
    for key, value in report["summary"].items():
        print(f"{key}: {value}")
    print("\nDATABASE VALIDATION")
    for key, value in report["database_validation"].items():
        print(f"{key}: {value}")
    print(f"\nReport saved: {REPORT_PATH}")
    if not report["summary"]["approved"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
