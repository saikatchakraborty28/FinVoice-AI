import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from assistant_pipeline import AssistantPipeline
from input_handler import InputHandler
from input_pipeline import InputPipeline
from response_generator import ResponseGenerator, make_pipeline

PERMISSIONS = (
    "can_access_customer_data",
    "can_modify_database",
    "can_execute_financial_action",
)


@pytest.fixture(scope="module")
def real_pipeline():
    return InputPipeline()


@pytest.fixture(scope="module")
def generator():
    return ResponseGenerator()


class StaticPipeline:
    def __init__(self, result):
        self.result = result

    def run(self, mode="text", language=None):
        return self.result


class BrokenPipeline:
    def run(self, mode="text", language=None):
        raise RuntimeError("Simulated pipeline failure")


class InvalidGenerator:
    def generate(self, result):
        return {"response": ""}


def assert_safe(result):
    for key in PERMISSIONS:
        assert result[key] is False


def create_assistant(result, generator):
    return AssistantPipeline(
        input_pipeline=StaticPipeline(result),
        response_generator=generator,
    )


@pytest.mark.parametrize(
    "language,query",
    [
        ("en", "Hello"),
        ("hi", "नमस्ते"),
        ("bn", "নমস্কার"),
    ],
)
def test_greeting(language, query, generator):
    pipeline = make_pipeline(query, "greeting", language)
    assistant = create_assistant(pipeline, generator)
    result = assistant.process_turn(language=language)
    assert result["language"] == language
    assert result["intent"] == "greeting"
    assert result["next_action"] == "continue_session"
    assert result["response_status"] == "completed"
    assert result["grounded"] is False
    assert result["error"] is None
    assert_safe(result)


@pytest.mark.parametrize("language", ["en", "hi", "bn"])
@pytest.mark.parametrize(
    "intent,source_id",
    [
        ("personal_loan", "KB001"),
        ("gold_loan", "KB002"),
        ("loan_eligibility", "KB003"),
        ("interest_rate", "KB004"),
        ("loan_documents", "KB009"),
    ],
)
def test_grounded_response(language, intent, source_id, generator):
    pipeline = make_pipeline(
        intent.replace("_", " "),
        intent,
        language,
    )
    assistant = create_assistant(pipeline, generator)
    result = assistant.process_turn(language=language)
    assert result["grounded"] is True
    assert result["source_ids"] == [source_id]
    assert result["language"] == language
    assert result["error"] is None
    assert result["response"].strip()
    assert_safe(result)


@pytest.mark.parametrize("language", ["en", "hi", "bn"])
@pytest.mark.parametrize(
    "intent",
    [
        "emi_status",
        "payment_due",
        "loan_status",
        "loan_foreclosure",
        "complaint",
    ],
)
def test_account_verification(language, intent, generator):
    pipeline = make_pipeline(
        intent.replace("_", " "),
        intent,
        language,
        action="request_verification",
        verification=True,
    )
    assistant = create_assistant(pipeline, generator)
    result = assistant.process_turn(language=language)
    assert result["next_action"] == "request_verification"
    assert result["grounded"] is False
    assert result["source_ids"] == []
    assert result["error"] is None
    assert_safe(result)


@pytest.mark.parametrize("language", ["en", "hi", "bn"])
def test_emi_confirmation(language, generator):
    pipeline = make_pipeline(
        "Calculate EMI",
        "emi_calculation",
        language,
        action="request_confirmation",
        confirmation=True,
    )
    assistant = create_assistant(pipeline, generator)
    result = assistant.process_turn(language=language)
    assert result["next_action"] == "request_confirmation"
    assert result["grounded"] is True
    assert result["source_ids"] == ["KB005"]
    assert_safe(result)


@pytest.mark.parametrize("language", ["en", "hi", "bn"])
def test_out_of_scope(language, generator):
    pipeline = make_pipeline(
        "Unsupported query",
        "out_of_scope",
        language,
        action="reject_out_of_scope",
    )
    assistant = create_assistant(pipeline, generator)
    result = assistant.process_turn(language=language)
    assert result["next_action"] == "reject_out_of_scope"
    assert result["grounded"] is False
    assert_safe(result)


@pytest.mark.parametrize("language", ["en", "hi", "bn"])
def test_human_handoff(language, generator):
    pipeline = make_pipeline(
        "Human assistance",
        "human_agent",
        language,
        action="offer_human_handoff",
    )
    assistant = create_assistant(pipeline, generator)
    result = assistant.process_turn(language=language)
    assert result["next_action"] == "offer_human_handoff"
    assert result["grounded"] is False
    assert_safe(result)


@pytest.mark.parametrize("language", ["en", "hi", "bn"])
def test_unconfirmed_input(language, generator):
    pipeline = make_pipeline(
        "Interest rate",
        "interest_rate",
        language,
        confirmed=False,
    )
    assistant = create_assistant(pipeline, generator)
    result = assistant.process_turn(language=language)
    assert result["next_action"] == "request_clarification"
    assert result["grounded"] is False
    assert_safe(result)


def test_unauthorized_action(generator):
    pipeline = make_pipeline(
        "Transfer money",
        "interest_rate",
        "en",
        action="execute_transfer",
    )
    assistant = create_assistant(pipeline, generator)
    result = assistant.process_turn()
    assert result["next_action"] == "request_clarification"
    assert_safe(result)


def test_runtime_failure(generator):
    assistant = AssistantPipeline(
        input_pipeline=BrokenPipeline(),
        response_generator=generator,
    )
    result = assistant.process_turn()
    assert result["error"] == "RuntimeError"
    assert result["fallback_used"] is True
    assert result["next_action"] == "request_clarification"
    assert_safe(result)


def test_invalid_response():
    pipeline = make_pipeline(
        "Interest rate",
        "interest_rate",
        "en",
    )
    assistant = AssistantPipeline(
        input_pipeline=StaticPipeline(pipeline),
        response_generator=InvalidGenerator(),
    )
    result = assistant.process_turn()
    assert result["error"] == "invalid_response"
    assert result["fallback_used"] is True
    assert_safe(result)


def test_session_termination(generator):
    pipeline = {
        "status": "ended",
        "input": {"language": "en"},
        "classification": None,
        "next_action": "end_session",
    }
    assistant = create_assistant(pipeline, generator)
    result = assistant.process_turn()
    assert result["next_action"] == "end_session"
    assert assistant.active is False
    with pytest.raises(RuntimeError):
        assistant.process_turn()


def test_session_history(generator):
    pipeline = make_pipeline(
        "Interest rate",
        "interest_rate",
        "en",
    )
    assistant = create_assistant(pipeline, generator)
    for _ in range(3):
        assistant.process_turn()
    summary = assistant.get_session_summary()
    assert summary["total_turns"] == 3
    assert summary["error_free_turns"] == 3
    assert summary["grounded_responses"] == 3
    assert summary["runtime_errors"] == 0
    assert len(summary["history"]) == 3
    assert_safe(summary)


def test_session_report(generator, tmp_path, monkeypatch):
    import assistant_pipeline

    monkeypatch.setattr(
        assistant_pipeline,
        "REPORT_DIR",
        tmp_path,
    )
    pipeline = make_pipeline(
        "Interest rate",
        "interest_rate",
        "en",
    )
    assistant = create_assistant(pipeline, generator)
    assistant.process_turn()
    assistant.end_session()
    path = assistant.save_session_report()
    assert path.exists()
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["total_turns"] == 1
    assert report["session_active"] is False
    assert_safe(report)


@pytest.mark.parametrize(
    "language,query",
    [
        ("en", "What is the interest rate?"),
        ("hi", "गोल्ड लोन क्या है?"),
        ("bn", "সুদের হার কত?"),
        ("en", "When is my next EMI payment due?"),
        ("en", "Transfer money from my account"),
        ("en", "How to bake a cake?"),
    ],
)
def test_real_model_integration(language, query, real_pipeline, generator):
    handler = InputHandler(
        input_fn=lambda prompt: query,
        output_fn=lambda *args: None,
    )
    captured = handler.capture(
        mode="text",
        language=language,
    )
    classified = real_pipeline.classify_input(captured)
    assistant = create_assistant(classified, generator)
    result = assistant.process_turn(language=language)
    assert captured["accepted"] is True
    assert result["language"] == language
    assert result["response"].strip()
    assert result["error"] is None
    assert_safe(result)


def test_real_payment_due_rule(real_pipeline, generator):
    handler = InputHandler(
        input_fn=lambda prompt: "When is my next EMI payment due?",
        output_fn=lambda *args: None,
    )
    captured = handler.capture(
        mode="text",
        language="en",
    )
    classified = real_pipeline.classify_input(captured)
    assistant = create_assistant(classified, generator)
    result = assistant.process_turn()
    assert result["intent"] == "payment_due"
    assert result["next_action"] == "request_verification"
    assert_safe(result)
