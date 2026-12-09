import json
import time

from application_config import (
    ApplicationConfig,
    prepare_runtime,
)
from conversation_manager import ConversationManager
from interactive_assistant import InteractiveAssistant

VERSION = "1.0"


def main():
    started = time.perf_counter()

    print("=" * 69)
    print("FINVOICE AI - INTERACTIVE ASSISTANT EVALUATION")
    print("=" * 69)

    config = ApplicationConfig(
        speech_enabled=False,
        input_mode="text",
    )

    prepare_runtime(config)

    manager = ConversationManager(
        config=config,
    )

    inputs = iter(
        [
            "/lang en",
            "What is the interest rate?",
            "/lang hi",
            "पर्सनल लोन क्या है?",
            "/cancel",
            "/lang bn",
            "গোল্ড লোন কী?",
            "/cancel",
            "/lang en",
            "/logout",
            "/exit",
        ]
    )

    def scripted_input(prompt):
        return next(inputs, "/exit")

    application = InteractiveAssistant(
        manager=manager,
        input_fn=scripted_input,
    )

    summary = application.run()

    events = application.events

    text_events = [event for event in events if event["kind"] == "text"]

    command_events = [event for event in events if event["kind"] == "command"]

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

    print("\n" + "=" * 69)
    print("INTERACTIVE VALIDATION RESULTS")
    print("=" * 69)

    check(
        "Interactive application initialized",
        application.manager is manager,
    )

    check(
        "Welcome response generated",
        any(event["kind"] == "welcome" for event in events),
    )

    check(
        "English financial enquiry",
        any(
            event["language"] == "en"
            and event["status"] == "generated"
            and "KB004" in event["source_ids"]
            for event in text_events
        ),
    )

    check(
        "Hindi financial enquiry",
        any(
            event["language"] == "hi"
            and event["status"] == "generated"
            and "KB001" in event["source_ids"]
            for event in text_events
        ),
    )

    check(
        "Bengali financial enquiry",
        any(
            event["language"] == "bn"
            and event["status"] == "generated"
            and "KB002" in event["source_ids"]
            for event in text_events
        ),
    )

    check(
        "Exactly three financial enquiries processed",
        len(text_events) == 3,
    )

    check(
        "All three languages processed",
        {event["language"] for event in text_events} == {"en", "hi", "bn"},
    )

    check(
        "Multilingual commands processed",
        len(command_events) == 8,
    )

    check(
        "Speech disabled during automated evaluation",
        all(event["speech_status"] == "skipped" for event in text_events),
    )

    check(
        "No financial database modification reported",
        all(not event["database_modified"] for event in events),
    )

    check(
        "Financial transactions disabled",
        not summary["financial_action_enabled"],
    )

    check(
        "Session terminated safely",
        summary["session_active"] is False,
    )

    total = len(results)

    passed = sum(result["passed"] for result in results)

    report = {
        "project": "FinVoice AI",
        "task": "08.4",
        "component": "Interactive Assistant",
        "version": VERSION,
        "configuration": config.to_dict(),
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "success_rate": round(
                passed / total * 100,
                2,
            ),
            "execution_time_seconds": round(
                time.perf_counter() - started,
                6,
            ),
            "approved": passed == total,
        },
        "session_summary": summary,
        "results": results,
        "events": events,
    }

    directory = config.report_directory

    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = directory / "interactive_assistant_report.json"

    path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 69)
    print("FINAL INTERACTIVE EVALUATION SUMMARY")
    print("=" * 69)

    for key, value in report["summary"].items():
        print(f"{key}: {value}")

    print(f"\nReport saved: {path}")

    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
