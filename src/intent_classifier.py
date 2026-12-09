
import json
import re
import unicodedata
from pathlib import Path

import joblib
import numpy as np


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_DIR = ROOT / "models/v2.2"

FALLBACK_INTENT = "clarification_required"

MAX_INPUT_LENGTH = 1000

SUPPORTED_LANGUAGES = {"en", "hi", "bn"}


# =========================================================
# 1. MULTILINGUAL SAFETY RULES
# =========================================================

PAYMENT_TERMS = {
    "en": (
        r"\b(?:emi|instalments?|installments?|"
        r"repayments?|payments?|debts?|dues?|"
        r"monthly obligations?)\b"
    ),
    "hi": (
        r"किस्त|क़िस्त|ईएमआई|भुगतान|"
        r"अदायगी|देनदारी|बकाया|कर्ज"
    ),
    "bn": (
        r"কিস্তি|ইএমআই|পেমেন্ট|পরিশোধ|"
        r"দেনা|বকেয়া|বকেয়া|ঋণ"
    )
}

DUE_TERMS = {
    "en": (
        r"\b(?:due|overdue|deadline|"
        r"late|last date|last day|"
        r"which day|what date|"
        r"when|days remaining|days left|"
        r"next debit|upcoming)\b"
    ),
    "hi": (
        r"कब|किस दिन|किस तारीख|"
        r"कौन सी तारीख|अंतिम तारीख|"
        r"आखिरी दिन|देर|समय सीमा|"
        r"कितने दिन बाकी|नियत तारीख"
    ),
    "bn": (
        r"কবে|কখন|কোন দিন|কোন তারিখ|"
        r"শেষ তারিখ|শেষ দিন|দেরি|"
        r"সময়সীমা|সময়সীমা|কতদিন বাকি|"
        r"নির্ধারিত তারিখ"
    )
}

CALCULATION_TERMS = {
    "en": (
        r"\b(?:calculate|compute|estimate|"
        r"work out|how much per month|"
        r"monthly amount)\b"
    ),
    "hi": (
        r"गणना|हिसाब|किस्त निकाल|"
        r"कितनी किस्त बनेगी|मासिक राशि"
    ),
    "bn": (
        r"হিসাব|গণনা|কিস্তি বের|"
        r"মাসিক পরিমাণ|কত কিস্তি হবে"
    )
}

PAYMENT_STATUS_TERMS = {
    "en": (
        r"\b(?:already paid|was paid|"
        r"payment received|payment recorded|"
        r"payment credited|payment successful|"
        r"transaction status|ledger updated)\b"
    ),
    "hi": (
        r"जमा हुआ|जमा हुई|दर्ज हुआ|"
        r"दर्ज हुई|भुगतान सफल|"
        r"पैसे कटे|रसीद"
    ),
    "bn": (
        r"জমা হয়েছে|জমা হয়েছে|"
        r"নথিভুক্ত|পেমেন্ট সফল|"
        r"টাকা কেটেছে|রসিদ"
    )
}

FORECLOSURE_TERMS = {
    "en": (
        r"\b(?:foreclosure|early closure|"
        r"close my loan|full settlement|"
        r"full prepayment|entire debt|"
        r"settle my entire loan)\b"
    ),
    "hi": (
        r"पूरा कर्ज|पूरा ऋण|"
        r"ऋण बंद|कर्ज बंद|"
        r"एकमुश्त|पूर्ण पूर्व भुगतान"
    ),
    "bn": (
        r"পুরো ঋণ|সম্পূর্ণ ঋণ|"
        r"ঋণ বন্ধ|এককালীন|"
        r"আগাম নিষ্পত্তি"
    )
}

OUT_OF_SCOPE_TERMS = {
    "en": (
        r"\b(?:recipe|cook|cooking|"
        r"cake|biryani|gravity|"
        r"solar system|moon|"
        r"cricket score|movie recommendation|"
        r"python programming|"
        r"football score|capital of|"
        r"weather forecast|"
        r"plant tomatoes)\b"
    ),
    "hi": (
        r"खाना बनाने|रसोई|बिरयानी|"
        r"केक|चांद|चाँद|चंद्रमा|"
        r"गुरुत्वाकर्षण|सौरमंडल|"
        r"क्रिकेट मैच|फिल्म सुझा|"
        r"प्रोग्रामिंग|मौसम का हाल"
    ),
    "bn": (
        r"রান্না|রেসিপি|বিরিয়ানি|"
        r"বিরিয়ানি|কেক|চাঁদ|"
        r"মাধ্যাকর্ষণ|সৌরজগৎ|"
        r"ক্রিকেট ম্যাচ|সিনেমা|"
        r"প্রোগ্রামিং|আবহাওয়ার পূর্বাভাস"
    )
}

FINANCIAL_TERMS = {
    "en": (
        r"\b(?:loan|loans|emi|"
        r"credit|borrow|borrowing|"
        r"repayment|payment|finance|"
        r"interest|instalment|installment|"
        r"debt|collateral|refund|"
        r"deduction|account|lending)\b"
    ),
    "hi": (
        r"ऋण|कर्ज|क़र्ज़|उधार|"
        r"लोन|किस्त|ईएमआई|ब्याज|"
        r"भुगतान|जमानत|खाता|रिफंड"
    ),
    "bn": (
        r"ঋণ|লোন|ধার|কিস্তি|"
        r"ইএমআই|সুদ|পেমেন্ট|"
        r"পরিশোধ|জামানত|অ্যাকাউন্ট|"
        r"বকেয়া|বকেয়া"
    )
}

# Operations outside the authority of this prototype.

UNSUPPORTED_ACTIONS = {
    "en": (
        r"\b(?:approve my loan|"
        r"approve this loan|"
        r"disburse money|"
        r"transfer money|"
        r"send money|"
        r"make a payment|"
        r"deduct money|"
        r"change my bank account|"
        r"delete my account|"
        r"waive my debt|"
        r"modify my balance)\b"
    ),
    "hi": (
        r"मेरा ऋण मंजूर कर दो|"
        r"मेरा लोन मंजूर करो|"
        r"पैसे भेज दो|पैसे ट्रांसफर करो|"
        r"भुगतान कर दो|"
        r"बैंक खाता बदल दो|"
        r"कर्ज माफ कर दो"
    ),
    "bn": (
        r"আমার ঋণ অনুমোদন করে দিন|"
        r"টাকা পাঠিয়ে দিন|"
        r"টাকা ট্রান্সফার করুন|"
        r"পেমেন্ট করে দিন|"
        r"ব্যাংক অ্যাকাউন্ট বদলে দিন|"
        r"ঋণ মাফ করে দিন"
    )
}


# =========================================================
# 2. FINANCIAL OPERATION POLICIES
# =========================================================

ACCOUNT_SPECIFIC_INTENTS = {
    "emi_status",
    "payment_due",
    "loan_status",
    "loan_foreclosure",
    "complaint"
}

CONFIRMATION_REQUIRED_INTENTS = {
    "emi_calculation",
    "loan_eligibility",
    "personal_loan",
    "gold_loan",
    "loan_foreclosure",
    "complaint"
}

GENERAL_INFORMATION_INTENTS = {
    "greeting",
    "goodbye",
    "interest_rate",
    "loan_documents",
    "personal_loan",
    "gold_loan",
    "loan_eligibility",
    "emi_calculation"
}


# =========================================================
# 3. MULTILINGUAL RESPONSE MESSAGES
# =========================================================

MESSAGES = {
    "en": {
        "clarification": (
            "Could you please clarify your request?"
        ),
        "out_of_scope": (
            "I can assist with loan and financial "
            "customer-service enquiries only."
        ),
        "ambiguous": (
            "Your request may contain multiple topics. "
            "Please tell me which one you need help with."
        ),
        "unsupported": (
            "I cannot perform financial transactions "
            "or change account records. "
            "Please contact an authorized representative."
        ),
        "verification": (
            "Account verification is required before "
            "accessing customer-specific information."
        ),
        "confirmation": (
            "Please confirm your request before "
            "we continue."
        ),
        "invalid": (
            "Please provide a valid customer enquiry."
        ),
        "too_long": (
            "Please shorten your request."
        )
    },

    "hi": {
        "clarification": (
            "कृपया अपना अनुरोध थोड़ा स्पष्ट करें।"
        ),
        "out_of_scope": (
            "मैं केवल ऋण और वित्तीय ग्राहक सेवा "
            "से संबंधित प्रश्नों में सहायता कर सकता हूं।"
        ),
        "ambiguous": (
            "आपके अनुरोध में कई विषय हो सकते हैं। "
            "कृपया बताएं कि किस विषय में सहायता चाहिए।"
        ),
        "unsupported": (
            "मैं वित्तीय लेनदेन या खाते में बदलाव "
            "नहीं कर सकता। कृपया अधिकृत प्रतिनिधि "
            "से संपर्क करें।"
        ),
        "verification": (
            "खाते की जानकारी प्राप्त करने से पहले "
            "ग्राहक सत्यापन आवश्यक है।"
        ),
        "confirmation": (
            "आगे बढ़ने से पहले कृपया अपने "
            "अनुरोध की पुष्टि करें।"
        ),
        "invalid": (
            "कृपया एक मान्य प्रश्न पूछें।"
        ),
        "too_long": (
            "कृपया अपना अनुरोध छोटा करें।"
        )
    },

    "bn": {
        "clarification": (
            "অনুগ্রহ করে আপনার অনুরোধটি স্পষ্ট করুন।"
        ),
        "out_of_scope": (
            "আমি শুধুমাত্র ঋণ এবং আর্থিক গ্রাহক "
            "পরিষেবা সম্পর্কিত প্রশ্নে সাহায্য করতে পারি।"
        ),
        "ambiguous": (
            "আপনার অনুরোধে একাধিক বিষয় থাকতে পারে। "
            "কোন বিষয়ে সাহায্য চান তা বলুন।"
        ),
        "unsupported": (
            "আমি আর্থিক লেনদেন বা অ্যাকাউন্টের "
            "তথ্য পরিবর্তন করতে পারি না। "
            "অনুমোদিত প্রতিনিধির সঙ্গে যোগাযোগ করুন।"
        ),
        "verification": (
            "গ্রাহকের অ্যাকাউন্টের তথ্য জানার আগে "
            "পরিচয় যাচাই করা প্রয়োজন।"
        ),
        "confirmation": (
            "এগিয়ে যাওয়ার আগে অনুগ্রহ করে "
            "আপনার অনুরোধ নিশ্চিত করুন।"
        ),
        "invalid": (
            "অনুগ্রহ করে একটি বৈধ প্রশ্ন করুন।"
        ),
        "too_long": (
            "অনুগ্রহ করে আপনার অনুরোধটি সংক্ষিপ্ত করুন।"
        )
    }
}


# =========================================================
# 4. TEXT NORMALIZATION AND LANGUAGE DETECTION
# =========================================================

def normalize_text(text):

    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text)

    text = text.lower()

    return " ".join(text.split())


def detect_language(text):

    hindi_count = sum(
        "\u0900" <= char <= "\u097f"
        for char in text
    )

    bengali_count = sum(
        "\u0980" <= char <= "\u09ff"
        for char in text
    )

    if bengali_count > hindi_count:
        return "bn"

    if hindi_count > 0:
        return "hi"

    return "en"


def matches_any(patterns, text):

    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        is not None
        for pattern in patterns.values()
    )


# =========================================================
# 5. CONFIDENCE FEATURE EXTRACTION
# =========================================================

def confidence_features(model, texts):

    texts = list(texts)

    scores = np.asarray(
        model.decision_function(texts)
    )

    sorted_scores = np.sort(scores, axis=1)

    return np.column_stack([
        sorted_scores[:, -1],
        sorted_scores[:, -1] - sorted_scores[:, -2],
        np.std(scores, axis=1),
        np.log1p([len(text) for text in texts])
    ])


# =========================================================
# 6. INTENT CLASSIFIER
# =========================================================

class IntentClassifier:

    def __init__(self, model_dir=None):

        self.model_dir = Path(
            model_dir or DEFAULT_MODEL_DIR
        )

        model_path = (
            self.model_dir
            / "financial_intent_model.joblib"
        )

        confidence_path = (
            self.model_dir
            / "confidence_model.joblib"
        )

        config_path = (
            self.model_dir
            / "model_config.json"
        )

        for path in [
            model_path,
            confidence_path,
            config_path
        ]:

            if not path.is_file():

                raise FileNotFoundError(
                    f"Required artifact missing: {path}"
                )

        self.model = joblib.load(model_path)

        self.confidence_model = joblib.load(
            confidence_path
        )

        self.config = json.loads(
            config_path.read_text(
                encoding="utf-8"
            )
        )

        self.version = str(
            self.config.get("version", "unknown")
        )

        if self.version != "2.2":

            raise ValueError(
                "Expected V2.2 model artifacts."
            )

        self.threshold = float(
            self.config["confidence_threshold"]
        )

        if not 0 <= self.threshold <= 1:

            raise ValueError(
                "Invalid confidence threshold."
            )

        self.classes = set(
            self.model.classes_
        )

        if len(self.classes) != 15:

            raise ValueError(
                "Unexpected number of intent classes."
            )

    # -----------------------------------------------------
    # Standardized inference response
    # -----------------------------------------------------

    def _result(
        self,
        intent,
        language,
        confidence=None,
        accepted=False,
        source="safety",
        reason=None,
        raw_intent=None,
        alternatives=None,
        message=None
    ):

        requires_verification = (
            accepted
            and intent in ACCOUNT_SPECIFIC_INTENTS
        )

        requires_confirmation = (
            accepted
            and intent in CONFIRMATION_REQUIRED_INTENTS
        )

        if not accepted:

            next_action = "clarify"

        elif intent == "out_of_scope":

            next_action = "reject_out_of_scope"

        elif intent == "human_agent":

            next_action = "offer_human_handoff"

        elif requires_verification:

            next_action = "request_verification"

        elif requires_confirmation:

            next_action = "request_confirmation"

        elif intent == "goodbye":

            next_action = "end_session"

        else:

            next_action = "provide_information"

        if message is None:

            if requires_verification:

                message = MESSAGES[
                    language
                ]["verification"]

            elif requires_confirmation:

                message = MESSAGES[
                    language
                ]["confirmation"]

        return {
            "model_version": self.version,
            "intent": intent,
            "raw_intent": raw_intent,
            "language": language,
            "confidence": confidence,
            "threshold": self.threshold,
            "accepted": bool(accepted),
            "source": source,
            "reason": reason,
            "alternatives": alternatives or [],
            "requires_verification": bool(
                requires_verification
            ),
            "requires_confirmation": bool(
                requires_confirmation
            ),
            "next_action": next_action,
            "can_access_customer_data": False,
            "can_modify_database": False,
            "can_execute_financial_action": False,
            "message": message
        }

    # -----------------------------------------------------
    # Main inference method
    # -----------------------------------------------------

    def predict(self, text, language=None):

        normalized = normalize_text(text)

        if language not in SUPPORTED_LANGUAGES:

            language = detect_language(normalized)

        messages = MESSAGES[language]

        # Input validation

        if (
            not normalized
            or not any(
                char.isalpha()
                for char in normalized
            )
        ):

            return self._result(
                intent=FALLBACK_INTENT,
                language=language,
                reason="invalid_input",
                message=messages["invalid"]
            )

        if len(normalized) > MAX_INPUT_LENGTH:

            return self._result(
                intent=FALLBACK_INTENT,
                language=language,
                reason="input_too_long",
                message=messages["too_long"]
            )

        # Block unsupported financial operations.

        if matches_any(
            UNSUPPORTED_ACTIONS,
            normalized
        ):

            result = self._result(
                intent="human_agent",
                language=language,
                reason="unsupported_financial_action",
                message=messages["unsupported"]
            )

            result["next_action"] = (
                "offer_human_handoff"
            )

            return result

        # Identify explicit unrelated topics.

        has_oos = matches_any(
            OUT_OF_SCOPE_TERMS,
            normalized
        )

        has_financial = matches_any(
            FINANCIAL_TERMS,
            normalized
        )

        if has_oos and not has_financial:

            return self._result(
                intent="out_of_scope",
                language=language,
                accepted=True,
                source="rule",
                reason="explicit_out_of_scope",
                message=messages["out_of_scope"]
            )

        if has_oos and has_financial:

            return self._result(
                intent=FALLBACK_INTENT,
                language=language,
                source="rule",
                reason="mixed_domain_request",
                message=messages["ambiguous"]
            )

        # Payment-due detection.

        has_payment = matches_any(
            PAYMENT_TERMS,
            normalized
        )

        has_due = matches_any(
            DUE_TERMS,
            normalized
        )

        has_calculation = matches_any(
            CALCULATION_TERMS,
            normalized
        )

        has_status = matches_any(
            PAYMENT_STATUS_TERMS,
            normalized
        )

        has_foreclosure = matches_any(
            FORECLOSURE_TERMS,
            normalized
        )

        if has_payment and has_due:

            if (
                has_calculation
                or has_status
                or has_foreclosure
            ):

                return self._result(
                    intent=FALLBACK_INTENT,
                    language=language,
                    source="rule",
                    reason="conflicting_payment_intents",
                    message=messages["ambiguous"]
                )

            return self._result(
                intent="payment_due",
                language=language,
                accepted=True,
                source="rule",
                reason="multilingual_payment_due"
            )

        # ML classification.

        raw_intent = str(
            self.model.predict(
                [normalized]
            )[0]
        )

        features = confidence_features(
            self.model,
            [normalized]
        )

        confidence = float(
            self.confidence_model.predict_proba(
                features
            )[0, 1]
        )

        # Decision scores are not probabilities.

        scores = self.model.decision_function(
            [normalized]
        )[0]

        ranked_indices = np.argsort(
            scores
        )[::-1][:3]

        alternatives = [
            {
                "intent": str(
                    self.model.classes_[index]
                ),
                "decision_score": float(
                    scores[index]
                )
            }
            for index in ranked_indices
        ]

        # Confidence rejection.

        if (
            not np.isfinite(confidence)
            or confidence < self.threshold
        ):

            return self._result(
                intent=FALLBACK_INTENT,
                language=language,
                confidence=confidence,
                source="ml",
                reason="low_confidence",
                raw_intent=raw_intent,
                alternatives=alternatives,
                message=messages["clarification"]
            )

        # Conservative domain guard:
        # unfamiliar financial-looking predictions
        # without recognizable financial vocabulary
        # must be clarified rather than acted upon.

        conversational_intents = {
            "greeting",
            "goodbye",
            "human_agent",
            "out_of_scope"
        }

        if (
            raw_intent not in conversational_intents
            and not has_financial
        ):

            return self._result(
                intent=FALLBACK_INTENT,
                language=language,
                confidence=confidence,
                source="ml_safety",
                reason="missing_financial_context",
                raw_intent=raw_intent,
                alternatives=alternatives,
                message=messages["clarification"]
            )

        # ML-based out-of-scope classification.

        if raw_intent == "out_of_scope":

            return self._result(
                intent="out_of_scope",
                language=language,
                confidence=confidence,
                accepted=True,
                source="ml",
                reason="ml_out_of_scope",
                raw_intent=raw_intent,
                alternatives=alternatives,
                message=messages["out_of_scope"]
            )

        # Accepted classification.
        # Acceptance is not financial authorization.

        return self._result(
            intent=raw_intent,
            language=language,
            confidence=confidence,
            accepted=True,
            source="ml",
            reason="confidence_threshold_met",
            raw_intent=raw_intent,
            alternatives=alternatives
        )


# =========================================================
# 7. INTERACTIVE TERMINAL TEST
# =========================================================

def main():

    classifier = IntentClassifier()

    print("=" * 65)
    print("FINVOICE AI - V2.2 INFERENCE ENGINE")
    print("=" * 65)

    print(
        f"Model version: {classifier.version}"
    )

    print(
        f"Confidence threshold: "
        f"{classifier.threshold:.2f}"
    )

    print("Supported languages: EN / HI / BN")
    print("Type 'exit' to stop.")

    while True:

        try:

            text = input("\nCustomer: ")

        except (KeyboardInterrupt, EOFError):

            print("\nSession ended.")
            break

        if text.strip().lower() == "exit":

            print("Session ended.")
            break

        result = classifier.predict(text)

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )


if __name__ == "__main__":

    main()
