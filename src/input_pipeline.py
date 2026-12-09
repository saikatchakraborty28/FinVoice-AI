import inspect
import json
import time

from input_handler import (
    SUPPORTED_LANGUAGES,
    InputHandler,
    validate_text,
)

VERSION = "1.0"

ALLOWED_ACTIONS = {
    "provide_information",
    "request_verification",
    "request_confirmation",
    "request_clarification",
    "reject_out_of_scope",
    "offer_human_handoff",
    "end_session",
}

RESTRICTED_ACTIONS = {
    "request_clarification",
    "reject_out_of_scope",
    "offer_human_handoff",
}


class InputPipeline:
    def __init__(
        self,
        input_handler=None,
        classifier=None,
    ):
        self.input_handler = (
            input_handler if input_handler is not None else InputHandler()
        )

        self.classifier = classifier

    def get_classifier(self):

        # Load the classifier only when required.
        if self.classifier is None:
            from intent_classifier import IntentClassifier

            self.classifier = IntentClassifier()

        return self.classifier

    @staticmethod
    def build_result(
        input_result,
        classification=None,
        status="rejected",
        reason="",
        next_action="request_clarification",
        classification_time=0.0,
    ):
        return {
            "pipeline_version": VERSION,
            "status": status,
            "reason": reason,
            "input": input_result,
            "classification": classification,
            "next_action": next_action,
            "classification_time": round(classification_time, 6),
            "can_access_customer_data": False,
            "can_modify_database": False,
            "can_execute_financial_action": False,
        }

    def classify_input(self, input_result):

        # -------------------------------------------------
        # 1. Validate input structure
        # -------------------------------------------------

        if not isinstance(input_result, dict):
            raise TypeError("Input result must be a dictionary.")

        # -------------------------------------------------
        # 2. Handle session termination
        # -------------------------------------------------

        if input_result.get("next_action") == "end_session":
            return self.build_result(
                input_result,
                status="ended",
                reason="session_ended",
                next_action="end_session",
            )

        # -------------------------------------------------
        # 3. Reject unsuccessful input
        # -------------------------------------------------

        if input_result.get("accepted") is not True:
            return self.build_result(
                input_result,
                reason="input_not_accepted",
            )

        # -------------------------------------------------
        # 4. Enforce customer confirmation
        # -------------------------------------------------

        if input_result.get("customer_confirmed") is not True:
            return self.build_result(
                input_result,
                reason="input_not_confirmed",
            )

        # -------------------------------------------------
        # 5. Validate requested action
        # -------------------------------------------------

        if input_result.get("next_action") != "classify_intent":
            return self.build_result(
                input_result,
                reason="invalid_input_action",
            )

        # -------------------------------------------------
        # 6. Validate input source
        # -------------------------------------------------

        if input_result.get("source") not in ("voice", "text"):
            return self.build_result(
                input_result,
                reason="invalid_input_source",
            )

        # -------------------------------------------------
        # 7. Validate language
        # -------------------------------------------------

        language = input_result.get("language")

        if not isinstance(language, str) or language not in SUPPORTED_LANGUAGES:
            return self.build_result(
                input_result,
                reason="unsupported_language",
            )

        # -------------------------------------------------
        # 8. Validate input text
        # -------------------------------------------------

        validation = validate_text(input_result.get("text", ""))

        if not validation["valid"]:
            return self.build_result(
                input_result,
                reason=validation["reason"],
            )

        text = validation["text"]

        # -------------------------------------------------
        # 9. Intent classification
        # -------------------------------------------------

        start = time.perf_counter()

        try:
            classifier = self.get_classifier()

            predict = classifier.predict

            parameters = inspect.signature(predict).parameters

            if "language" in parameters:
                prediction = predict(
                    text,
                    language=language,
                )
            else:
                prediction = predict(text)

            # ---------------------------------------------
            # 10. Validate classifier output
            # ---------------------------------------------

            if not isinstance(prediction, dict):
                raise TypeError("Invalid classifier output.")

            required_fields = {
                "intent",
                "accepted",
                "next_action",
            }

            if not required_fields.issubset(prediction):
                raise ValueError("Incomplete classifier output.")

            prediction = dict(prediction)

            # ---------------------------------------------
            # 11. Enforce financial safety permissions
            # ---------------------------------------------

            prediction.update(
                {
                    "can_access_customer_data": False,
                    "can_modify_database": False,
                    "can_execute_financial_action": False,
                }
            )

            # ---------------------------------------------
            # 12. Validate classifier routing action
            # ---------------------------------------------

            next_action = prediction["next_action"]

            if not isinstance(next_action, str) or next_action not in ALLOWED_ACTIONS:
                return self.build_result(
                    input_result,
                    reason="unsupported_classifier_action",
                    classification_time=(time.perf_counter() - start),
                )

            accepted = prediction["accepted"] is True

            # ---------------------------------------------
            # 13. Restrict rejected classifications
            # SIM102 corrected: combined conditional
            # ---------------------------------------------

            if not accepted and next_action not in RESTRICTED_ACTIONS:
                next_action = "request_clarification"

            prediction["next_action"] = next_action

            # ---------------------------------------------
            # 14. Return standardized pipeline result
            # ---------------------------------------------

            return self.build_result(
                input_result,
                classification=prediction,
                status=("classified" if accepted else "restricted"),
                reason=prediction.get(
                    "reason",
                    "classification_completed",
                ),
                next_action=next_action,
                classification_time=(time.perf_counter() - start),
            )

        except (
            ImportError,
            AttributeError,
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
        ) as error:
            return self.build_result(
                input_result,
                status="error",
                reason=(f"classifier_error:{type(error).__name__}"),
                classification_time=(time.perf_counter() - start),
            )

    def run(self, mode="text", language=None):

        input_result = self.input_handler.capture(
            mode=mode,
            language=language,
        )

        return self.classify_input(input_result)


def main():

    print("=" * 65)
    print("FINVOICE AI - INPUT PIPELINE V1.0")
    print("=" * 65)

    print("1. Voice input")
    print("2. Text input")
    print("3. Exit")

    modes = {
        "1": "voice",
        "2": "text",
        "3": "exit",
    }

    try:
        choice = input("\nSelect input mode: ").strip()

        if choice not in modes:
            print("Invalid input mode.")
            return

        mode = modes[choice]

        language = None

        if mode != "exit":
            language = input("Language (auto/en/hi/bn): ").strip().lower()

            if language in ("", "auto"):
                language = None

        pipeline = InputPipeline()

        result = pipeline.run(
            mode=mode,
            language=language,
        )

        print("\n" + "=" * 65)
        print("FINVOICE AI - PIPELINE RESULT")
        print("=" * 65)

        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=4,
                allow_nan=False,
            )
        )

    except (KeyboardInterrupt, EOFError):
        print("\nSession ended.")

    except (TypeError, ValueError) as error:
        print(f"Pipeline error: {error}")


if __name__ == "__main__":
    main()
