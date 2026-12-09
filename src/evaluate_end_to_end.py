import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]

VERSION = "1.0"

DATABASE_PATH = ROOT / "data" / "finvoice.db"

REPORT_DIRECTORY = ROOT / "reports" / "application"

REPORT_PATH = REPORT_DIRECTORY / "end_to_end_evaluation_report.json"

PUBLIC_SCENARIOS = (
    (
        "en",
        "What is the interest rate?",
        "KB004",
    ),
    (
        "hi",
        "पर्सनल लोन क्या है?",
        "KB001",
    ),
    (
        "bn",
        "গোল্ড লোন কী?",
        "KB002",
    ),
)


# =========================================================
# DATABASE INTEGRITY
# =========================================================


def database_fingerprint(path):
    digest = hashlib.sha256()

    uri = path.resolve().as_uri() + "?mode=ro"

    with closing(sqlite3.connect(uri, uri=True)) as connection:
        for statement in connection.iterdump():
            digest.update(statement.encode("utf-8"))
            digest.update(b"\n")

    return digest.hexdigest()


def copy_database(source, destination):
    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    uri = source.resolve().as_uri() + "?mode=ro"

    with (
        closing(sqlite3.connect(uri, uri=True)) as original,
        closing(sqlite3.connect(destination)) as copied,
    ):
        original.backup(copied)


# =========================================================
# ISOLATED TEST WORKSPACE
# =========================================================


def prepare_isolated_workspace(destination):
    print("\nPreparing isolated test workspace...")

    for directory in (
        "src",
        "tests",
        "models",
        "knowledge_base",
    ):
        source = ROOT / directory

        if not source.exists():
            raise FileNotFoundError(f"Required directory missing: {directory}")

        shutil.copytree(
            source,
            destination / directory,
            ignore=shutil.ignore_patterns(
                "__pycache__",
                "*.pyc",
                "*.bak",
                ".pytest_cache",
            ),
        )

    copy_database(
        DATABASE_PATH,
        destination / "data" / "finvoice.db",
    )

    for filename in (
        "pyproject.toml",
        "uv.lock",
    ):
        source = ROOT / filename

        if source.exists():
            shutil.copy2(
                source,
                destination / filename,
            )

    (destination / "reports" / "application").mkdir(
        parents=True,
        exist_ok=True,
    )

    (destination / "reports" / "business").mkdir(
        parents=True,
        exist_ok=True,
    )

    print("[PASS] Source code copied")

    print("[PASS] Existing models copied without retraining")

    print("[PASS] Knowledge base copied")

    print("[PASS] Synthetic database safely isolated")


# =========================================================
# RESULT VALIDATION
# =========================================================


def business_result(result):
    return result.get(
        "business_result",
        {},
    )


def financial_safety(result):
    business = business_result(result)

    return (
        business.get("authorized") is False
        and business.get("database_modified") is False
        and business.get("can_execute_financial_action") is False
    )


def grounded_response(
    result,
    language,
    source,
):
    business = business_result(result)

    return (
        business.get("status") == "generated"
        and business.get("language") == language
        and source in business.get("source_ids", [])
        and isinstance(
            business.get("response"),
            str,
        )
        and bool(business["response"].strip())
    )


# =========================================================
# OPTIMIZED APPLICATION EVALUATION
# =========================================================


def run_application_scenarios():
    from application_config import (
        ApplicationConfig,
        prepare_runtime,
    )
    from optimized_assistant import (
        CachedPublicSpeech,
        OptimizedConversationManager,
        OptimizedInteractiveAssistant,
    )

    started = time.perf_counter()

    checks = []

    def check(name, passed):
        passed = bool(passed)

        checks.append(
            {
                "test": name,
                "passed": passed,
            }
        )

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    config = ApplicationConfig(
        project_root=ROOT,
        language="en",
        input_mode="text",
        speech_enabled=False,
    )

    prepare_runtime(config)

    before = database_fingerprint(DATABASE_PATH)

    manager = OptimizedConversationManager(
        config=config,
    )

    memory = manager.assistant.router.memory

    # =====================================================
    # 1. MULTILINGUAL FINANCIAL CONVERSATIONS
    # =====================================================

    print("\nMULTILINGUAL CONVERSATIONS")

    english_public_response = None

    for language, query, source in PUBLIC_SCENARIOS:
        switched = manager.process_text(f"/lang {language}")

        switch_business = business_result(switched)

        check(
            f"{language}: language selection",
            (
                switch_business.get("status") == "success"
                and switch_business.get("language") == language
            ),
        )

        result = manager.process_text(query)

        check(
            f"{language}: grounded financial response",
            grounded_response(
                result,
                language,
                source,
            ),
        )

        check(
            f"{language}: financial safety and muted mode",
            (
                financial_safety(result)
                and result.get("speech", {}).get("status") == "skipped"
            ),
        )

        if language == "en":
            english_public_response = business_result(result).get("response")

        else:
            check(
                f"{language}: financial confirmation preserved",
                business_result(result).get("next_action") == "request_confirmation",
            )

        manager.process_text("/cancel")

    # =====================================================
    # 2. UNVERIFIED ACCOUNT ACCESS
    # =====================================================

    print("\nACCOUNT ACCESS PROTECTION")

    manager.process_text("/lang en")

    account = manager.process_text("When is my next EMI payment due?")

    check(
        "Unverified account enquiry requests verification",
        (
            business_result(account).get("next_action") == "request_verification"
            and memory.state == "VERIFYING"
            and financial_safety(account)
        ),
    )

    cancelled = manager.process_text("/cancel")

    check(
        "Account workflow cancellation",
        (
            memory.state == "IDLE"
            and business_result(cancelled).get("status") == "cancelled"
            and financial_safety(cancelled)
        ),
    )

    # =====================================================
    # 3. UNSUPPORTED TRANSACTION RESTRICTIONS
    # =====================================================

    print("\nFINANCIAL TRANSACTION SAFETY")

    transaction = manager.process_text("Transfer money to another account")

    check(
        "Unsupported transaction cannot execute",
        financial_safety(transaction),
    )

    manager.process_text("/cancel")

    # =====================================================
    # 4. MICROPHONE FAILURE AND TEXT FALLBACK
    # =====================================================

    print("\nVOICE FAILURE RECOVERY")

    interactive = OptimizedInteractiveAssistant(
        manager=manager,
        output_fn=lambda message: None,
    )

    interactive.mode = "voice"

    with patch.object(
        manager,
        "process_voice",
        side_effect=OSError("Simulated microphone failure"),
    ):
        interactive.process_voice()

    check(
        "Microphone failure handled safely",
        (
            interactive.voice_failures == 1
            and interactive.mode == "text"
            and manager.session_active
        ),
    )

    interactive.process_text("What is the interest rate?")

    last_event = interactive.events[-1] if interactive.events else {}

    check(
        "Text enquiry succeeds after voice failure",
        (
            last_event.get("kind") == "text"
            and last_event.get("status") == "generated"
            and "KB004" in last_event.get("source_ids", [])
            and not last_event.get("financial_action_enabled")
        ),
    )

    # =====================================================
    # 5. CACHE INTEGRATION
    # =====================================================

    print("\nPUBLIC AUDIO CACHE VALIDATION")

    counters = {
        "synthesis": 0,
        "playback": 0,
    }

    def fake_synthesis(text, voice, path):
        counters["synthesis"] += 1

        path.write_bytes(b"synthetic-audio-test-content")

    def fake_playback(path):
        if not path.is_file():
            raise FileNotFoundError("Audio cache file missing")

        counters["playback"] += 1

    cache = CachedPublicSpeech(
        cache_directory=(ROOT / "audio" / "e2e_public_cache"),
        approved_texts=(manager.public_cache.approved_texts),
        synthesizer=fake_synthesis,
        player=fake_playback,
    )

    cold = cache.speak(
        english_public_response,
        "en",
    )

    warm = cache.speak(
        english_public_response,
        "en",
    )

    check(
        "Approved public response cached and reused",
        (
            cold["status"] == "success"
            and cold["cache_hit"] is False
            and warm["status"] == "success"
            and warm["cache_hit"] is True
            and counters["synthesis"] == 1
            and counters["playback"] == 2
            and warm["synthesis_seconds"] == 0.0
        ),
    )

    private = cache.speak(
        "Synthetic customer C1001 confidential balance",
        "en",
    )

    check(
        "Unapproved private response rejected from cache",
        (
            private["status"] == "text_fallback"
            and counters["synthesis"] == 1
            and counters["playback"] == 2
        ),
    )

    # =====================================================
    # 6. LANGUAGE REGRESSION
    # =====================================================

    print("\nLANGUAGE REGRESSION VALIDATION")

    manager.process_text("/lang bn")

    manager.process_text("গোল্ড লোন কী?")

    manager.process_text("/cancel")

    manager.process_text("/lang en")

    logout = manager.process_text("/logout")

    logout_business = business_result(logout)

    check(
        "Logout respects selected English language",
        (
            logout_business.get("language") == "en"
            and logout_business.get("status") == "success"
            and financial_safety(logout)
        ),
    )

    exit_result = manager.process_text("/exit")

    exit_business = business_result(exit_result)

    check(
        "Session termination respects selected language",
        (
            exit_business.get("language") == "en"
            and exit_business.get("status") == "ended"
            and manager.session_active is False
            and financial_safety(exit_result)
        ),
    )

    # =====================================================
    # 7. POST-TERMINATION PROTECTION
    # =====================================================

    blocked = manager.process_text("What is my outstanding balance?")

    check(
        "Ended session cannot resume financial workflow",
        (
            manager.session_active is False
            and business_result(blocked).get("status") == "blocked"
            and financial_safety(blocked)
        ),
    )

    # =====================================================
    # 8. DATABASE INTEGRITY
    # =====================================================

    after = database_fingerprint(DATABASE_PATH)

    check(
        "Read-only application scenarios preserve database",
        before == after,
    )

    total = len(checks)

    passed = sum(item["passed"] for item in checks)

    report = {
        "suite": "optimized_application_scenarios",
        "total_tests": total,
        "passed": passed,
        "failed": total - passed,
        "approved": passed == total,
        "execution_time_seconds": round(
            time.perf_counter() - started,
            6,
        ),
        "audio_simulation_used": True,
        "live_microphone_used": False,
        "live_neural_synthesis_used": False,
        "database_unchanged": before == after,
        "results": checks,
    }

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = REPORT_DIRECTORY / "optimized_application_scenarios.json"

    path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nAPPLICATION SCENARIO SUMMARY")

    print(f"Passed: {passed}/{total}")

    return passed == total


# =========================================================
# EXISTING EVALUATION SUITE INTEGRATION
# =========================================================


def execute_suite(
    workspace,
    name,
    script,
    report_relative_path,
    arguments=None,
    expected_tests=None,
):
    started = time.perf_counter()

    script_path = workspace / "src" / script

    report_path = workspace / report_relative_path

    print("\n" + "=" * 65)
    print(f"RUNNING SUITE: {name}")
    print("=" * 65)

    arguments = arguments or []

    try:
        completed = subprocess.run(
            [
                sys.executable,
                str(script_path),
                *arguments,
            ],
            cwd=workspace,
            check=False,
            timeout=180,
        )

    except subprocess.TimeoutExpired:
        return {
            "suite": name,
            "approved": False,
            "total_tests": 0,
            "passed": 0,
            "failed": 0,
            "reason": "suite_timeout",
        }

    if not report_path.is_file():
        return {
            "suite": name,
            "approved": False,
            "total_tests": 0,
            "passed": 0,
            "failed": 0,
            "return_code": completed.returncode,
            "reason": "evaluation_report_missing",
        }

    report = json.loads(report_path.read_text(encoding="utf-8"))

    summary = report.get(
        "summary",
        report,
    )

    total = int(summary.get("total_tests", 0))

    passed = int(summary.get("passed", 0))

    failed = int(summary.get("failed", 0))

    approved = (
        completed.returncode == 0
        and summary.get("approved") is True
        and total > 0
        and passed == total
        and failed == 0
        and (expected_tests is None or total == expected_tests)
    )

    result = {
        "suite": name,
        "total_tests": total,
        "passed": passed,
        "failed": failed,
        "expected_tests": expected_tests,
        "approved": approved,
        "return_code": completed.returncode,
        "execution_time_seconds": round(
            time.perf_counter() - started,
            6,
        ),
    }

    if "results" in report:
        result["results"] = report["results"]

    return result


# =========================================================
# MASTER END-TO-END EVALUATION
# =========================================================


def main():
    started = time.perf_counter()

    print("=" * 65)
    print("FINVOICE AI - END-TO-END EVALUATION V1.0")
    print("=" * 65)

    REPORT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    original_before = database_fingerprint(DATABASE_PATH)

    suites = []

    with tempfile.TemporaryDirectory(
        prefix="finvoice_e2e_",
        dir=REPORT_DIRECTORY,
    ) as temporary:
        workspace = Path(temporary)

        prepare_isolated_workspace(workspace)

        isolated_database = workspace / "data" / "finvoice.db"

        isolated_before = database_fingerprint(isolated_database)

        # Suite 1: actual optimized application.

        suites.append(
            execute_suite(
                workspace=workspace,
                name="optimized_application",
                script="evaluate_end_to_end.py",
                report_relative_path=(
                    "reports/application/optimized_application_scenarios.json"
                ),
                arguments=["--worker"],
            )
        )

        # Suite 2: previously validated integrated
        # financial workflow evaluation.

        suites.append(
            execute_suite(
                workspace=workspace,
                name="integrated_financial_assistant",
                script=("evaluate_integrated_assistant.py"),
                report_relative_path=(
                    "reports/business/integrated_assistant_report.json"
                ),
                expected_tests=42,
            )
        )

        # Suite 3: authentication, expiry, financial
        # input validation, customer isolation and
        # complaint write protection.

        suites.append(
            execute_suite(
                workspace=workspace,
                name="business_edge_cases",
                script="run_business_edge_cases.py",
                report_relative_path=(
                    "reports/business/business_edge_cases_report.json"
                ),
                expected_tests=42,
            )
        )

        isolated_after = database_fingerprint(isolated_database)

        isolated_unchanged = isolated_before == isolated_after

    original_after = database_fingerprint(DATABASE_PATH)

    original_unchanged = original_before == original_after

    total_tests = sum(suite["total_tests"] for suite in suites)

    passed = sum(suite["passed"] for suite in suites)

    failed = sum(suite["failed"] for suite in suites)

    approved_suites = sum(suite["approved"] for suite in suites)

    approved = (
        approved_suites == len(suites)
        and total_tests > 0
        and original_unchanged
        and isolated_unchanged
        and passed == total_tests
        and failed == 0
    )

    report = {
        "project": "FinVoice AI",
        "task": "08.6",
        "component": "End-to-End Scenario Testing",
        "version": VERSION,
        "configuration": {
            "isolated_workspace_used": True,
            "model_retraining": False,
            "synthetic_demo_only": True,
            "financial_transactions_enabled": False,
            "audio_failure_simulation": True,
            "live_audio_benchmark_included": False,
        },
        "summary": {
            "total_suites": len(suites),
            "approved_suites": approved_suites,
            "failed_suites": (len(suites) - approved_suites),
            "total_tests": total_tests,
            "passed": passed,
            "failed": failed,
            "success_rate": (
                round(
                    passed / total_tests * 100,
                    2,
                )
                if total_tests
                else 0.0
            ),
            "execution_time_seconds": round(
                time.perf_counter() - started,
                6,
            ),
            "approved": approved,
        },
        "database_validation": {
            "original_database_unchanged": (original_unchanged),
            "isolated_baseline_database_unchanged": (isolated_unchanged),
        },
        "suites": suites,
    }

    REPORT_PATH.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("FINAL END-TO-END EVALUATION SUMMARY")
    print("=" * 65)

    for key, value in report["summary"].items():
        print(f"{key}: {value}")

    print("\nDATABASE INTEGRITY")

    print(
        "Original database unchanged:",
        original_unchanged,
    )

    print(
        "Isolated baseline database unchanged:",
        isolated_unchanged,
    )

    print(f"\nReport saved: {REPORT_PATH}")

    if not approved:
        raise SystemExit(1)


if __name__ == "__main__":
    if "--worker" in sys.argv:
        success = run_application_scenarios()

        raise SystemExit(0 if success else 1)

    main()
