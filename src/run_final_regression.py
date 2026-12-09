import argparse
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

# =========================================================
# FINVOICE AI - FINAL UNIFIED REGRESSION V1.0
# =========================================================

VERSION = "1.0"

ROOT = Path(__file__).resolve().parents[1]

DATABASE = ROOT / "data" / "finvoice.db"

REPORT_DIR = ROOT / "reports" / "application"

FINAL_REPORT = REPORT_DIR / "final_unified_regression_report.json"

LIVE_REPORT = REPORT_DIR / "final_live_benchmark_report.json"

APPLICATION_TESTS = (
    "tests/test_application_config.py",
    "tests/test_finvoice_application.py",
    "tests/test_conversation_manager.py",
    "tests/test_interactive_assistant.py",
    "tests/test_optimized_assistant.py",
)

EXPECTED_LEGACY_TESTS = 949

EXPECTED_APPLICATION_TESTS = 103

TIMEOUT = 600


# =========================================================
# DATABASE INTEGRITY
# =========================================================


def database_fingerprint(path):
    uri = f"{path.resolve().as_uri()}?mode=ro"

    digest = hashlib.sha256()

    with closing(sqlite3.connect(uri, uri=True)) as connection:
        for statement in connection.iterdump():
            digest.update(statement.encode("utf-8"))
            digest.update(b"\n")

    return digest.hexdigest()


def copy_database(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)

    uri = f"{source.resolve().as_uri()}?mode=ro"

    with (
        closing(sqlite3.connect(uri, uri=True)) as original,
        closing(sqlite3.connect(destination)) as copied,
    ):
        original.backup(copied)


# =========================================================
# ISOLATED TEST WORKSPACE
# =========================================================


def prepare_workspace(workspace):
    workspace.mkdir(parents=True, exist_ok=True)

    directories = (
        "src",
        "tests",
        "models",
        "knowledge_base",
        "data",
    )

    for name in directories:
        source = ROOT / name
        destination = workspace / name

        if not source.is_dir():
            raise FileNotFoundError(f"Required directory missing: {source}")

        shutil.copytree(
            source,
            destination,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc",
                ".pytest_cache",
                "finvoice.db",
                "finvoice.db-wal",
                "finvoice.db-shm",
                "finvoice.db-journal",
            ),
        )

    for name in ("pyproject.toml", "uv.lock"):
        source = ROOT / name

        if source.is_file():
            shutil.copy2(source, workspace / name)

    copy_database(
        DATABASE,
        workspace / "data" / "finvoice.db",
    )

    for name in (
        "reports/application",
        "reports/business",
        "reports/stt",
        "reports/knowledge",
        "reports/integration",
        "audio/tts_runtime",
        "audio/public_tts_cache",
        "runtime_temp",
    ):
        (workspace / name).mkdir(
            parents=True,
            exist_ok=True,
        )


# =========================================================
# PROCESS EXECUTION
# =========================================================


def run_process(workspace, arguments):
    started = time.perf_counter()

    environment = os.environ.copy()

    temporary = str(workspace / "runtime_temp")

    environment["TEMP"] = temporary
    environment["TMP"] = temporary
    environment["TMPDIR"] = temporary
    environment["PYTHONUTF8"] = "1"

    command = [
        sys.executable,
        *arguments,
    ]

    try:
        completed = subprocess.run(
            command,
            cwd=workspace,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=TIMEOUT,
            check=False,
        )

        return {
            "return_code": completed.returncode,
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


# =========================================================
# RESULT MANAGEMENT
# =========================================================


def empty_result(name, expected, execution, reason):
    return {
        "suite": name,
        "expected_tests": expected,
        "total_tests": 0,
        "passed": 0,
        "failed": 0,
        "skipped": 0,
        "approved": False,
        "reason": reason,
        **execution,
    }


def validate_report(name, report_path, expected, execution):
    if not report_path.is_file():
        return empty_result(
            name,
            expected,
            execution,
            "report_missing",
        )

    try:
        report = json.loads(report_path.read_text(encoding="utf-8-sig"))

        summary = report["summary"]

        total = int(summary["total_tests"])
        passed = int(summary["passed"])
        failed = int(summary["failed"])
        skipped = int(summary.get("skipped", 0))

        approved = (
            execution["return_code"] == 0
            and not execution["timed_out"]
            and total == expected
            and passed == total
            and failed == 0
            and skipped == 0
            and summary.get("approved") is True
        )

        return {
            "suite": name,
            "expected_tests": expected,
            "total_tests": total,
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "approved": approved,
            "reason": (
                "all_checks_passed" if approved else "approval_criteria_not_met"
            ),
            **execution,
        }

    except (OSError, ValueError, TypeError, KeyError):
        return empty_result(
            name,
            expected,
            execution,
            "invalid_report",
        )


def print_result(result):
    status = "[PASS]" if result["approved"] else "[FAIL]"

    print(f"{status} {result['suite']}: {result['passed']}/{result['total_tests']}")

    print(
        "Execution time:",
        result["execution_time_seconds"],
        "seconds",
    )

    if not result["approved"]:
        print("Reason:", result["reason"])


# =========================================================
# LEGACY BACKEND REGRESSION
# =========================================================


def find_legacy_report(workspace):
    for path in (workspace / "reports").rglob("*.json"):
        try:
            report = json.loads(path.read_text(encoding="utf-8-sig"))

        except (OSError, ValueError):
            continue

        if (
            isinstance(report, dict)
            and report.get("task") == "06.10"
            and report.get("component") == "Unified Regression Testing"
        ):
            return path

    return None


def run_legacy_regression(workspace):
    print("\nLEGACY BACKEND REGRESSION")

    holding_directory = workspace.parent / "held_tests"

    holding_directory.mkdir(exist_ok=True)

    moved_files = []

    try:
        # Preserve the original backend regression test count.
        # Only files inside the isolated copy are moved.

        for relative in APPLICATION_TESTS:
            source = workspace / relative

            if source.exists():
                destination = holding_directory / source.name

                source.rename(destination)

                moved_files.append((source, destination))

        execution = run_process(
            workspace,
            ["-u", "src/run_unified_regression.py"],
        )

        path = find_legacy_report(workspace)

        if path is None:
            return empty_result(
                "legacy_backend_regression",
                EXPECTED_LEGACY_TESTS,
                execution,
                "legacy_report_missing",
            )

        return validate_report(
            "legacy_backend_regression",
            path,
            EXPECTED_LEGACY_TESTS,
            execution,
        )

    finally:
        for source, destination in moved_files:
            destination.rename(source)


# =========================================================
# APPLICATION UNIT TESTS
# =========================================================


def run_application_tests(workspace):
    print("\nAPPLICATION UNIT TESTS")

    xml_path = workspace / "reports" / "application" / "application_regression.xml"

    execution = run_process(
        workspace,
        [
            "-m",
            "pytest",
            *APPLICATION_TESTS,
            "-q",
            "--tb=short",
            f"--junitxml={xml_path}",
        ],
    )

    if not xml_path.is_file():
        return empty_result(
            "application_unit_tests",
            EXPECTED_APPLICATION_TESTS,
            execution,
            "pytest_report_missing",
        )

    try:
        # This XML is generated locally by our pytest subprocess.
        root = ET.parse(xml_path).getroot()

    except (ET.ParseError, OSError):
        return empty_result(
            "application_unit_tests",
            EXPECTED_APPLICATION_TESTS,
            execution,
            "invalid_pytest_report",
        )

    cases = list(root.iter("testcase"))

    total = len(cases)

    failed = sum(
        case.find("failure") is not None or case.find("error") is not None
        for case in cases
    )

    skipped = sum(case.find("skipped") is not None for case in cases)

    passed = total - failed - skipped

    module_counts = {Path(name).stem: 0 for name in APPLICATION_TESTS}

    for case in cases:
        classname = case.get("classname", "")

        module = classname.split(".")[-1]

        if module in module_counts:
            module_counts[module] += 1

    approved = (
        execution["return_code"] == 0
        and not execution["timed_out"]
        and total == EXPECTED_APPLICATION_TESTS
        and passed == total
        and failed == 0
        and skipped == 0
        and all(module_counts.values())
    )

    return {
        "suite": "application_unit_tests",
        "expected_tests": EXPECTED_APPLICATION_TESTS,
        "total_tests": total,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "module_counts": module_counts,
        "approved": approved,
        "reason": ("all_checks_passed" if approved else "approval_criteria_not_met"),
        **execution,
    }


# =========================================================
# APPLICATION EVALUATION
# =========================================================


def run_evaluation(
    workspace,
    name,
    script,
    report_name,
    expected,
    arguments=(),
):
    print(f"\nEVALUATING: {name}")

    path = workspace / "reports" / "application" / report_name

    # A stale report must never be counted as a fresh result.
    path.unlink(missing_ok=True)

    execution = run_process(
        workspace,
        [
            "-u",
            f"src/{script}",
            *arguments,
        ],
    )

    return validate_report(
        name,
        path,
        expected,
        execution,
    )


# =========================================================
# FINAL REGRESSION
# =========================================================


def main():
    parser = argparse.ArgumentParser(description="FinVoice AI final unified regression")

    parser.add_argument(
        "--live",
        action="store_true",
        help="Include live multilingual neural TTS evaluation",
    )

    args = parser.parse_args()

    started = time.perf_counter()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("FINVOICE AI - FINAL UNIFIED REGRESSION V1.0")
    print("=" * 70)

    print("Live evaluation:", args.live)
    print("Financial transactions: Disabled")
    print("Synthetic demo only: True")

    original_before = database_fingerprint(DATABASE)

    results = []

    # The temporary workspace is created on the same drive
    # as FinVoice AI, rather than filling the C drive.

    with tempfile.TemporaryDirectory(
        prefix="finvoice_final_",
        dir=ROOT.parent,
    ) as directory:
        workspace = Path(directory) / "project"

        print("\nPreparing isolated workspace...")

        prepare_workspace(workspace)

        isolated_database = workspace / "data" / "finvoice.db"

        isolated_before = database_fingerprint(isolated_database)

        print("[PASS] Isolated workspace prepared")

        result = run_legacy_regression(workspace)

        results.append(result)
        print_result(result)

        result = run_application_tests(workspace)

        results.append(result)
        print_result(result)

        evaluations = (
            (
                "multilingual_conversation_management",
                "conversation_manager.py",
                "conversation_manager_report_muted.json",
                6,
                ("--mute",),
            ),
            (
                "interactive_assistant",
                "evaluate_interactive_assistant.py",
                "interactive_assistant_report.json",
                12,
                (),
            ),
            (
                "muted_performance_optimization",
                "evaluate_optimized_assistant.py",
                "performance_optimization_report.json",
                12,
                (),
            ),
            (
                "end_to_end_evaluation",
                "evaluate_end_to_end.py",
                "end_to_end_evaluation_report.json",
                106,
                (),
            ),
        )

        for (
            name,
            script,
            report_name,
            expected,
            arguments,
        ) in evaluations:
            result = run_evaluation(
                workspace,
                name,
                script,
                report_name,
                expected,
                arguments,
            )

            results.append(result)
            print_result(result)

        if args.live:
            result = run_evaluation(
                workspace,
                "live_performance_optimization",
                "evaluate_optimized_assistant.py",
                "performance_optimization_live_report.json",
                18,
                ("--live",),
            )

            results.append(result)
            print_result(result)

            fresh_live_report = (
                workspace
                / "reports"
                / "application"
                / "performance_optimization_live_report.json"
            )

            if fresh_live_report.is_file():
                shutil.copy2(
                    fresh_live_report,
                    LIVE_REPORT,
                )

        isolated_after = database_fingerprint(isolated_database)

    original_after = database_fingerprint(DATABASE)

    original_unchanged = original_before == original_after

    isolated_unchanged = isolated_before == isolated_after

    total = sum(result["total_tests"] for result in results)

    passed = sum(result["passed"] for result in results)

    failed = sum(result["failed"] for result in results)

    skipped = sum(result["skipped"] for result in results)

    expected_total = sum(result["expected_tests"] for result in results)

    approved_suites = sum(result["approved"] for result in results)

    automated_approved = (
        bool(results)
        and approved_suites == len(results)
        and original_unchanged
        and isolated_unchanged
        and passed == expected_total
        and total == expected_total
        and failed == 0
        and skipped == 0
    )

    approved = automated_approved and args.live

    summary = {
        "total_suites": len(results),
        "approved_suites": approved_suites,
        "failed_suites": len(results) - approved_suites,
        "expected_test_executions": expected_total,
        "total_tests": total,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "success_rate": (round(passed / total * 100, 2) if total else 0.0),
        "execution_time_seconds": round(
            time.perf_counter() - started,
            6,
        ),
        "automated_approved": automated_approved,
        "approved": approved,
    }

    report = {
        "project": "FinVoice AI",
        "task": "08.7",
        "component": "Final Unified Regression",
        "version": VERSION,
        "configuration": {
            "isolated_workspace_used": True,
            "live_evaluation_enabled": args.live,
            "synthetic_demo_only": True,
            "financial_transactions_enabled": False,
            "model_retraining": False,
        },
        "summary": summary,
        "database_validation": {
            "original_database_unchanged": (original_unchanged),
            "isolated_baseline_database_unchanged": (isolated_unchanged),
        },
        "results": results,
        "approval": {
            "prototype_approved": approved,
            "production_approved": False,
            "ready_for_task_09": approved,
        },
    }

    FINAL_REPORT.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("FINAL UNIFIED REGRESSION SUMMARY")
    print("=" * 70)

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nDATABASE VALIDATION")
    print("Original database unchanged:", original_unchanged)
    print("Isolated database unchanged:", isolated_unchanged)

    print("\nAPPROVAL STATUS")

    print(
        "Prototype:",
        "APPROVED" if approved else "NOT APPROVED",
    )

    print("Production deployment: NOT APPROVED")

    print(
        "Ready for Task 09:",
        "YES" if approved else "NO",
    )

    print(f"\nReport saved: {FINAL_REPORT}")

    if not automated_approved:
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
