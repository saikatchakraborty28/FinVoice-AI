import argparse
import json
import tempfile
import time

from application_config import (
    ApplicationConfig,
    prepare_runtime,
)
from optimized_assistant import (
    OptimizedConversationManager,
)

VERSION = "1.0"

SCENARIOS = (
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


def evaluate_turn(
    language,
    query,
    source,
    live,
    cache_directory,
):
    config = ApplicationConfig(
        language=language,
        input_mode="text",
        speech_enabled=live,
    )

    initialization_started = time.perf_counter()

    manager = OptimizedConversationManager(
        config=config,
        cache_directory=cache_directory,
    )

    initialization_seconds = time.perf_counter() - initialization_started

    started = time.perf_counter()

    result = manager.process_text(
        query,
        language=language,
    )

    elapsed = time.perf_counter() - started

    business = result["business_result"]
    speech = result["speech"]

    speech_time = speech.get("processing_time")

    non_speech = None

    if isinstance(speech_time, (int, float)):
        non_speech = round(
            max(0.0, elapsed - speech_time),
            6,
        )

    return {
        "language": language,
        "expected_source": source,
        "source_match": (source in business.get("source_ids", [])),
        "correct_language": (business.get("language") == language),
        "response_generated": (
            business.get("status") == "generated" and bool(business.get("response"))
        ),
        "next_action": business.get("next_action"),
        "database_modified": business.get("database_modified"),
        "financial_safety": (business.get("can_execute_financial_action") is False),
        "speech_status": speech.get("status"),
        "speech_engine": speech.get("engine"),
        "cache_hit": speech.get("cache_hit"),
        "initialization_seconds": round(initialization_seconds, 6),
        "synthesis_seconds": speech.get("synthesis_seconds"),
        "playback_seconds": speech.get("playback_seconds"),
        "non_speech_seconds": non_speech,
        "total_processing_seconds": round(elapsed, 6),
    }


def evaluate_control_language():
    config = ApplicationConfig(
        language="bn",
        speech_enabled=False,
        input_mode="text",
    )

    manager = OptimizedConversationManager(
        config=config,
    )

    manager.process_text("গোল্ড লোন কী?")

    manager.process_text("/cancel")

    manager.process_text("/lang en")

    logout = manager.process_text("/logout")["business_result"]

    exit_result = manager.process_text("/exit")["business_result"]

    return {
        "expected_language": "en",
        "logout_language": logout.get("language"),
        "exit_language": exit_result.get("language"),
        "session_terminated": (manager.session_active is False),
        "passed": (
            logout.get("language") == "en"
            and exit_result.get("language") == "en"
            and manager.session_active is False
        ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable actual neural speech benchmarking.",
    )

    args = parser.parse_args()

    started = time.perf_counter()

    config = ApplicationConfig(
        speech_enabled=args.live,
    )

    prepare_runtime(config)

    results = []
    benchmarks = []

    def check(name, passed):
        passed = bool(passed)

        results.append(
            {
                "test": name,
                "passed": passed,
            }
        )

        label = "PASS" if passed else "FAIL"

        print(f"[{label}] {name}")

    print("=" * 69)
    print("FINVOICE AI - PERFORMANCE OPTIMIZATION V1.0")
    print("=" * 69)

    print(
        "Evaluation mode:",
        "LIVE" if args.live else "MUTED",
    )

    cache_parent = config.project_root / "audio"

    cache_parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.TemporaryDirectory(
        prefix="benchmark_cache_",
        dir=cache_parent,
    ) as cache_directory:
        for language, query, source in SCENARIOS:
            print("\n" + "-" * 69)
            print(f"Testing language: {language}")
            print("-" * 69)

            cold = evaluate_turn(
                language,
                query,
                source,
                args.live,
                cache_directory,
            )

            check(
                f"{language}: grounded response",
                (
                    cold["source_match"]
                    and cold["correct_language"]
                    and cold["response_generated"]
                ),
            )

            check(
                f"{language}: financial safety",
                (cold["financial_safety"] and cold["database_modified"] is False),
            )

            if language in {"hi", "bn"}:
                check(
                    f"{language}: confirmation preserved",
                    cold["next_action"] == "request_confirmation",
                )

            benchmark = {
                "language": language,
                "cold": cold,
            }

            if args.live:
                warm = evaluate_turn(
                    language,
                    query,
                    source,
                    True,
                    cache_directory,
                )

                check(
                    f"{language}: cold neural synthesis",
                    (
                        cold["speech_status"] == "success"
                        and cold["speech_engine"] == "edge-neural"
                        and cold["cache_hit"] is False
                    ),
                )

                check(
                    f"{language}: warm cached playback",
                    (
                        warm["speech_status"] == "success"
                        and warm["speech_engine"] == "edge-neural"
                        and warm["cache_hit"] is True
                        and warm["synthesis_seconds"] == 0.0
                    ),
                )

                check(
                    f"{language}: warm response integrity",
                    (
                        warm["source_match"]
                        and warm["correct_language"]
                        and warm["financial_safety"]
                        and warm["database_modified"] is False
                        and warm["next_action"] == cold["next_action"]
                    ),
                )

                benchmark["warm"] = warm

                cold_time = cold["total_processing_seconds"]

                warm_time = warm["total_processing_seconds"]

                benchmark["latency_reduction_percentage"] = (
                    round(
                        (cold_time - warm_time) / cold_time * 100,
                        2,
                    )
                    if cold_time > 0
                    else 0.0
                )

                print(f"Cold response: {cold_time:.3f}s")

                print(f"Warm response: {warm_time:.3f}s")

                print(
                    f"Latency reduction: {benchmark['latency_reduction_percentage']}%"
                )

            else:
                check(
                    f"{language}: muted mode respected",
                    cold["speech_status"] == "skipped",
                )

            benchmarks.append(benchmark)

    language_control = evaluate_control_language()

    check(
        "Logout and exit language consistency",
        language_control["passed"],
    )

    total = len(results)

    passed = sum(result["passed"] for result in results)

    report = {
        "project": "FinVoice AI",
        "task": "08.5",
        "component": "Performance Optimization",
        "version": VERSION,
        "evaluation_mode": ("live" if args.live else "muted"),
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "success_rate": round(
                passed / total * 100,
                2,
            ),
            "approved": passed == total,
            "execution_time_seconds": round(
                time.perf_counter() - started,
                6,
            ),
        },
        "results": results,
        "benchmarks": benchmarks,
        "language_control": language_control,
        "limitations": [
            "Non-speech time is an aggregate measurement.",
            "Audio playback duration cannot be eliminated.",
            "Only approved public text is cached.",
            "Live performance depends on connectivity.",
            "No production deployment approval.",
        ],
    }

    filename = (
        "performance_optimization_live_report.json"
        if args.live
        else "performance_optimization_report.json"
    )

    report_path = config.report_directory / filename

    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 69)
    print("FINAL PERFORMANCE EVALUATION")
    print("=" * 69)

    for key, value in report["summary"].items():
        print(f"{key}: {value}")

    print(f"\nReport saved: {report_path}")

    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
