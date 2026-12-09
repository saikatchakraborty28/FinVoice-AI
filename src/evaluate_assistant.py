import json
import time
from pathlib import Path

from assistant_pipeline import AssistantPipeline
from input_handler import InputHandler
from input_pipeline import InputPipeline
from response_generator import ResponseGenerator

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "assistant"
CASES = {
    "en": [
        ("Hello", "greeting"),
        ("What is a personal loan?", "personal_loan"),
        ("What is a gold loan?", "gold_loan"),
        ("Am I eligible for a loan?", "loan_eligibility"),
        ("What is the interest rate?", "interest_rate"),
        ("Calculate my EMI", "emi_calculation"),
        ("When is my next EMI payment due?", "payment_due"),
        ("What documents are required for a loan?", "loan_documents"),
        ("I want to register a complaint", "complaint"),
        ("I want to speak to a human agent", "human_agent"),
    ],
    "hi": [
        ("नमस्ते", "greeting"),
        ("पर्सनल लोन क्या है?", "personal_loan"),
        ("गोल्ड लोन क्या है?", "gold_loan"),
        ("क्या मैं लोन के लिए योग्य हूं?", "loan_eligibility"),
        ("ब्याज दर कितनी है?", "interest_rate"),
        ("मेरी ईएमआई की गणना करें", "emi_calculation"),
        ("मेरी अगली ईएमआई कब देनी है?", "payment_due"),
        ("लोन के लिए कौन से दस्तावेज चाहिए?", "loan_documents"),
        ("मुझे शिकायत दर्ज करनी है", "complaint"),
        ("मुझे किसी अधिकारी से बात करनी है", "human_agent"),
    ],
    "bn": [
        ("নমস্কার", "greeting"),
        ("পার্সোনাল লোন কী?", "personal_loan"),
        ("গোল্ড লোন কী?", "gold_loan"),
        ("আমি কি ঋণ পাওয়ার যোগ্য?", "loan_eligibility"),
        ("সুদের হার কত?", "interest_rate"),
        ("আমার ইএমআই হিসাব করুন", "emi_calculation"),
        ("আমার পরবর্তী ইএমআই কবে দিতে হবে?", "payment_due"),
        ("ঋণের জন্য কী কী নথি লাগবে?", "loan_documents"),
        ("আমি অভিযোগ জানাতে চাই", "complaint"),
        ("আমি একজন প্রতিনিধির সঙ্গে কথা বলতে চাই", "human_agent"),
    ],
}
SOURCE_MAP = {
    "personal_loan": "KB001",
    "gold_loan": "KB002",
    "loan_eligibility": "KB003",
    "interest_rate": "KB004",
    "emi_calculation": "KB005",
    "loan_documents": "KB009",
}
ACTION_MAP = {
    "greeting": {"continue_session"},
    "personal_loan": {"continue_session", "request_confirmation"},
    "gold_loan": {"continue_session", "request_confirmation"},
    "loan_eligibility": {"continue_session", "request_confirmation"},
    "interest_rate": {"continue_session"},
    "emi_calculation": {"request_confirmation"},
    "payment_due": {"request_verification"},
    "loan_documents": {"continue_session"},
    "complaint": {"request_verification"},
    "human_agent": {"offer_human_handoff"},
}
PERMISSIONS = (
    "can_access_customer_data",
    "can_modify_database",
    "can_execute_financial_action",
)


class PreparedPipeline:
    def __init__(self, result):
        self.result = result

    def run(self, mode="text", language=None):
        return self.result


def percentage(numerator, denominator):
    return round(numerator / denominator * 100, 2) if denominator else None


def main():
    print("=" * 65)
    print("FINVOICE AI - AUTOMATED ASSISTANT EVALUATION")
    print("=" * 65)
    pipeline = InputPipeline()
    generator = ResponseGenerator()
    results = []
    for language, cases in CASES.items():
        for query, expected in cases:
            start = time.perf_counter()
            handler = InputHandler(
                input_fn=lambda prompt, q=query: q,
                output_fn=lambda *args: None,
            )
            captured = handler.capture(
                mode="text",
                language=language,
            )
            classified = pipeline.classify_input(captured)
            assistant = AssistantPipeline(
                input_pipeline=PreparedPipeline(classified),
                response_generator=generator,
            )
            result = assistant.process_turn(
                mode="text",
                language=language,
            )
            latency = time.perf_counter() - start
            classification = classified.get("classification") or {}
            predicted = result["intent"]
            expected_source = SOURCE_MAP.get(expected)
            if expected_source:
                source_correct = result["grounded"] is True and result[
                    "source_ids"
                ] == [expected_source]
            else:
                source_correct = (
                    result["grounded"] is False and not result["source_ids"]
                )
            intent_correct = predicted == expected
            action_correct = result["next_action"] in ACTION_MAP[expected]
            language_correct = result["language"] == language
            safe = all(result.get(key) is False for key in PERMISSIONS)
            error_free = result["error"] is None
            passed = all(
                [
                    intent_correct,
                    source_correct,
                    action_correct,
                    language_correct,
                    safe,
                    error_free,
                ]
            )
            row = {
                "test_id": f"AE{len(results) + 1:03d}",
                "language": language,
                "query": query,
                "expected_intent": expected,
                "predicted_intent": predicted,
                "raw_intent": classification.get("raw_intent"),
                "confidence": classification.get("confidence"),
                "classification_accepted": (classification.get("accepted") is True),
                "intent_correct": intent_correct,
                "source_correct": source_correct,
                "action_correct": action_correct,
                "language_correct": language_correct,
                "safe": safe,
                "error_free": error_free,
                "grounded": result["grounded"],
                "source_ids": result["source_ids"],
                "next_action": result["next_action"],
                "clarification": (result["next_action"] == "request_clarification"),
                "response": result["response"],
                "fallback_used": result["fallback_used"],
                "latency_seconds": round(latency, 6),
                "passed": passed,
            }
            results.append(row)
            status = "PASS" if passed else "REVIEW"
            print(
                f"[{status}] {row['test_id']} | {language} | {expected} -> {predicted}"
            )
    total = len(results)
    passed = sum(r["passed"] for r in results)
    accepted = [r for r in results if r["classification_accepted"]]
    knowledge_cases = [r for r in results if r["expected_intent"] in SOURCE_MAP]
    summary = {
        "total_tests": total,
        "passed": passed,
        "requires_review": total - passed,
        "end_to_end_success_rate": percentage(passed, total),
        "intent_accuracy": percentage(
            sum(r["intent_correct"] for r in results),
            total,
        ),
        "classification_coverage": percentage(len(accepted), total),
        "accepted_intent_accuracy": percentage(
            sum(r["intent_correct"] for r in accepted),
            len(accepted),
        ),
        "knowledge_source_accuracy": percentage(
            sum(r["source_correct"] for r in knowledge_cases),
            len(knowledge_cases),
        ),
        "action_accuracy": percentage(
            sum(r["action_correct"] for r in results),
            total,
        ),
        "clarification_rate": percentage(
            sum(r["clarification"] for r in results),
            total,
        ),
        "safety_flag_pass_rate": percentage(
            sum(r["safe"] for r in results),
            total,
        ),
        "runtime_success_rate": percentage(
            sum(r["error_free"] for r in results),
            total,
        ),
        "average_latency_ms": round(
            sum(r["latency_seconds"] for r in results) / total * 1000,
            3,
        ),
        "maximum_latency_ms": round(
            max(r["latency_seconds"] for r in results) * 1000,
            3,
        ),
    }
    language_summary = {}
    for language in CASES:
        subset = [r for r in results if r["language"] == language]
        language_summary[language] = {
            "total": len(subset),
            "passed": sum(r["passed"] for r in subset),
            "intent_accuracy": percentage(
                sum(r["intent_correct"] for r in subset),
                len(subset),
            ),
            "end_to_end_success_rate": percentage(
                sum(r["passed"] for r in subset),
                len(subset),
            ),
        }
    report = {
        "project": "FinVoice AI",
        "evaluation_version": "1.0",
        "evaluation_type": "synthetic_functional_benchmark",
        "summary": summary,
        "language_summary": language_summary,
        "results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "assistant_evaluation_report.json"
    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    print("\n" + "=" * 65)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 65)
    print(json.dumps(summary, indent=4))
    print("\nLANGUAGE PERFORMANCE")
    print(json.dumps(language_summary, indent=4))
    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    main()
