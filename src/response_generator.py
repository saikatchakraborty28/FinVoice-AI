import json
import time
from pathlib import Path

from knowledge_retriever import KnowledgeRetriever

VERSION = "1.0"
ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "response"
SUPPORTED_LANGUAGES = {"en", "hi", "bn"}
ACCOUNT_INTENTS = {
    "emi_status",
    "payment_due",
    "loan_status",
    "loan_foreclosure",
    "complaint",
}
PERMISSIONS = {
    "can_access_customer_data": False,
    "can_modify_database": False,
    "can_execute_financial_action": False,
}
# =========================================================
# MULTILINGUAL CONTROLLED RESPONSES
# =========================================================
MESSAGES = {
    "en": {
        "greeting": (
            "Hello! Welcome to FinVoice AI. "
            "How can I assist you with your loan or payment enquiry?"
        ),
        "goodbye": ("Thank you for using FinVoice AI. Have a wonderful day!"),
        "request_clarification": (
            "I could not confidently understand your request. "
            "Could you please explain it again?"
        ),
        "request_verification": (
            "Identity verification is required before accessing "
            "your account information. Verification is not yet "
            "available in this prototype."
        ),
        "request_confirmation": (
            "Please confirm whether you would like to proceed. "
            "No financial action has been performed."
        ),
        "reject_out_of_scope": (
            "I can assist with loan enquiries, payment information "
            "and financial customer service only."
        ),
        "offer_human_handoff": (
            "Your request may require human assistance. "
            "Please contact the official customer support team. "
            "Live transfer is not available in this prototype."
        ),
        "no_knowledge": (
            "I do not have sufficient verified information "
            "to answer this question. Please contact customer support."
        ),
        "emi_inputs": (
            "An EMI calculation requires the loan amount, annual "
            "interest rate and repayment period in months."
        ),
    },
    "hi": {
        "greeting": (
            "नमस्कार! FinVoice AI में आपका स्वागत है। "
            "मैं आपके ऋण या भुगतान संबंधी प्रश्न में कैसे सहायता कर सकता हूँ?"
        ),
        "goodbye": ("FinVoice AI का उपयोग करने के लिए धन्यवाद। आपका दिन शुभ हो!"),
        "request_clarification": (
            "मैं आपके अनुरोध को स्पष्ट रूप से समझ नहीं पाया। कृपया अपना प्रश्न दोबारा बताएं।"
        ),
        "request_verification": (
            "आपके खाते की जानकारी प्राप्त करने से पहले पहचान "
            "सत्यापन आवश्यक है। इस प्रोटोटाइप में सत्यापन अभी उपलब्ध नहीं है।"
        ),
        "request_confirmation": (
            "कृपया पुष्टि करें कि आप आगे बढ़ना चाहते हैं या नहीं। "
            "अभी कोई वित्तीय कार्रवाई नहीं की गई है।"
        ),
        "reject_out_of_scope": (
            "मैं केवल ऋण, भुगतान और वित्तीय ग्राहक सेवा से संबंधित प्रश्नों में सहायता कर सकता हूँ।"
        ),
        "offer_human_handoff": (
            "आपके अनुरोध के लिए मानव सहायता आवश्यक हो सकती है। "
            "कृपया आधिकारिक ग्राहक सेवा से संपर्क करें। "
            "इस प्रोटोटाइप में सीधे कॉल स्थानांतरण की सुविधा उपलब्ध नहीं है।"
        ),
        "no_knowledge": (
            "इस प्रश्न का उत्तर देने के लिए मेरे पास पर्याप्त "
            "सत्यापित जानकारी नहीं है। कृपया ग्राहक सेवा से संपर्क करें।"
        ),
        "emi_inputs": (
            "ईएमआई की गणना के लिए ऋण राशि, वार्षिक ब्याज दर "
            "और महीनों में पुनर्भुगतान अवधि आवश्यक है।"
        ),
    },
    "bn": {
        "greeting": (
            "নমস্কার! FinVoice AI-তে আপনাকে স্বাগতম। "
            "ঋণ বা পেমেন্ট সংক্রান্ত কোন বিষয়ে আপনাকে সাহায্য করতে পারি?"
        ),
        "goodbye": ("FinVoice AI ব্যবহার করার জন্য ধন্যবাদ। আপনার দিন শুভ হোক!"),
        "request_clarification": (
            "আমি আপনার অনুরোধটি স্পষ্টভাবে বুঝতে পারিনি। অনুগ্রহ করে প্রশ্নটি আবার বলুন।"
        ),
        "request_verification": (
            "আপনার অ্যাকাউন্টের তথ্য জানার আগে পরিচয় যাচাই প্রয়োজন। "
            "এই প্রোটোটাইপে পরিচয় যাচাই এখনও উপলব্ধ নয়।"
        ),
        "request_confirmation": (
            "অনুগ্রহ করে নিশ্চিত করুন আপনি এগিয়ে যেতে চান কি না। "
            "এখনও কোনো আর্থিক কার্যক্রম সম্পন্ন করা হয়নি।"
        ),
        "reject_out_of_scope": (
            "আমি শুধুমাত্র ঋণ, পেমেন্ট এবং আর্থিক গ্রাহক পরিষেবা সংক্রান্ত প্রশ্নে সাহায্য করতে পারি।"
        ),
        "offer_human_handoff": (
            "আপনার অনুরোধের জন্য মানব প্রতিনিধির সহায়তা প্রয়োজন হতে পারে। "
            "অনুগ্রহ করে অফিসিয়াল গ্রাহক পরিষেবার সঙ্গে যোগাযোগ করুন। "
            "এই প্রোটোটাইপে সরাসরি কল স্থানান্তর উপলব্ধ নয়।"
        ),
        "no_knowledge": (
            "এই প্রশ্নের উত্তর দেওয়ার জন্য আমার কাছে পর্যাপ্ত "
            "যাচাইকৃত তথ্য নেই। অনুগ্রহ করে গ্রাহক পরিষেবার সঙ্গে যোগাযোগ করুন।"
        ),
        "emi_inputs": (
            "ইএমআই গণনার জন্য ঋণের পরিমাণ, বার্ষিক সুদের হার "
            "এবং মাসের হিসাবে ঋণ পরিশোধের মেয়াদ প্রয়োজন।"
        ),
    },
}
# =========================================================
# KNOWLEDGE-GROUNDED TRANSLATIONS
# =========================================================
TRANSLATIONS = {
    "KB001": {
        "hi": (
            "व्यक्तिगत ऋण निजी खर्चों के लिए दिया जाने वाला "
            "बिना जमानत का ऋण है। इसकी स्वीकृति आय, क्रेडिट इतिहास "
            "और पुनर्भुगतान क्षमता पर निर्भर करती है।"
        ),
        "bn": (
            "ব্যক্তিগত ঋণ ব্যক্তিগত খরচের জন্য দেওয়া জামানতবিহীন ঋণ। "
            "ঋণের অনুমোদন আয়, ঋণ পরিশোধের ইতিহাস এবং "
            "পরিশোধের ক্ষমতার উপর নির্ভর করে।"
        ),
    },
    "KB002": {
        "hi": (
            "गोल्ड लोन पात्र सोने के आभूषणों के बदले दिया जाने वाला "
            "सुरक्षित ऋण है। ऋण राशि सोने की शुद्धता, मूल्यांकन "
            "और लागू ऋण नीतियों पर निर्भर करती है।"
        ),
        "bn": (
            "গোল্ড লোন হলো যোগ্য সোনার গয়না জামানত রেখে নেওয়া ঋণ। "
            "ঋণের পরিমাণ সোনার বিশুদ্ধতা, মূল্যায়ন এবং "
            "প্রযোজ্য ঋণ নীতির উপর নির্ভর করে।"
        ),
    },
    "KB003": {
        "hi": (
            "ऋण पात्रता आयु, आय, रोजगार की स्थिति, क्रेडिट प्रोफाइल "
            "और पुनर्भुगतान क्षमता पर निर्भर करती है। "
            "अंतिम पात्रता के लिए ऋणदाता द्वारा सत्यापन आवश्यक है।"
        ),
        "bn": (
            "ঋণের যোগ্যতা বয়স, আয়, কর্মসংস্থানের অবস্থা, "
            "ক্রেডিট প্রোফাইল এবং পরিশোধের ক্ষমতার উপর নির্ভর করে। "
            "চূড়ান্ত যোগ্যতার জন্য ঋণদাতার যাচাই প্রয়োজন।"
        ),
    },
    "KB004": {
        "hi": (
            "ब्याज दर ऋण के प्रकार, उधारकर्ता की प्रोफाइल "
            "और लागू शर्तों पर निर्भर करती है। "
            "वास्तविक ब्याज दर की पुष्टि स्वीकृत ऋण प्रस्ताव से करें।"
        ),
        "bn": (
            "সুদের হার ঋণের ধরন, ঋণগ্রহীতার প্রোফাইল "
            "এবং প্রযোজ্য শর্তের উপর নির্ভর করে। "
            "অনুমোদিত ঋণের কোটেশন থেকে প্রকৃত সুদের হার নিশ্চিত করুন।"
        ),
    },
    "KB005": {
        "hi": (
            "ईएमआई समान मासिक किस्त है, जिसकी गणना मूलधन, "
            "वार्षिक ब्याज दर और महीनों में ऋण अवधि से की जाती है।"
        ),
        "bn": (
            "ইএমআই হলো সমান মাসিক কিস্তি, যা মূল ঋণের পরিমাণ, "
            "বার্ষিক সুদের হার এবং মাসের হিসাবে ঋণের মেয়াদ "
            "ব্যবহার করে গণনা করা হয়।"
        ),
    },
    "KB006": {
        "hi": ("सफल पहचान सत्यापन के बाद ग्राहक अपनी किस्त के भुगतान की स्थिति देख सकते हैं।"),
        "bn": ("সফল পরিচয় যাচাইয়ের পরে গ্রাহক কিস্তির পেমেন্টের অবস্থা জানতে পারেন।"),
    },
    "KB007": {
        "hi": (
            "अगली भुगतान तिथि और बकाया किस्त की जानकारी "
            "सत्यापित ग्राहक ऋण रिकॉर्ड से प्राप्त की जा सकती है।"
        ),
        "bn": (
            "পরবর্তী পেমেন্টের তারিখ এবং বকেয়া কিস্তির তথ্য "
            "যাচাইকৃত গ্রাহকের ঋণ রেকর্ড থেকে পাওয়া যায়।"
        ),
    },
    "KB008": {
        "hi": (
            "ऋण आवेदन लंबित, समीक्षाधीन, स्वीकृत, अस्वीकृत "
            "या वितरित हो सकता है। जानकारी देने से पहले "
            "ग्राहक का सत्यापन आवश्यक है।"
        ),
        "bn": (
            "ঋণের আবেদন অপেক্ষমাণ, পর্যালোচনাধীন, অনুমোদিত, "
            "প্রত্যাখ্যাত অথবা বিতরণ করা হয়ে থাকতে পারে। "
            "তথ্য প্রকাশের আগে গ্রাহকের পরিচয় যাচাই প্রয়োজন।"
        ),
    },
    "KB009": {
        "hi": (
            "ऋण आवेदन के लिए पहचान प्रमाण, पते का प्रमाण, "
            "आय संबंधी दस्तावेज और ऋण उत्पाद से संबंधित "
            "अन्य दस्तावेज आवश्यक हो सकते हैं।"
        ),
        "bn": (
            "ঋণের আবেদনের জন্য পরিচয়পত্র, ঠিকানার প্রমাণ, "
            "আয়ের নথি এবং ঋণের ধরন অনুযায়ী "
            "অন্যান্য নথির প্রয়োজন হতে পারে।"
        ),
    },
    "KB010": {
        "hi": (
            "ऋण फोरक्लोजर का अर्थ निर्धारित अवधि समाप्त होने "
            "से पहले बकाया ऋण का भुगतान करना है। लागू शुल्क "
            "ऋण समझौते और नियमों पर निर्भर करते हैं।"
        ),
        "bn": (
            "ঋণ ফোরক্লোজার অর্থ নির্ধারিত মেয়াদ শেষ হওয়ার "
            "আগে বকেয়া ঋণ পরিশোধ করা। প্রযোজ্য চার্জ "
            "ঋণের চুক্তি এবং নিয়মাবলির উপর নির্ভর করে।"
        ),
    },
    "KB011": {
        "hi": (
            "ग्राहक शिकायत दर्ज करके संदर्भ संख्या प्राप्त कर सकते हैं। "
            "अनसुलझी शिकायतें उचित सहायता टीम को भेजी जानी चाहिए।"
        ),
        "bn": (
            "গ্রাহক অভিযোগ নথিভুক্ত করে একটি রেফারেন্স নম্বর পেতে পারেন। "
            "অমীমাংসিত অভিযোগ সংশ্লিষ্ট সহায়তা দলের কাছে পাঠানো উচিত।"
        ),
    },
    "KB012": {
        "hi": (
            "ग्राहक अनसुलझे, संवेदनशील या जटिल वित्तीय प्रश्नों "
            "के लिए मानव प्रतिनिधि की सहायता मांग सकते हैं।"
        ),
        "bn": (
            "গ্রাহক অমীমাংসিত, সংবেদনশীল অথবা জটিল আর্থিক "
            "প্রশ্নের জন্য মানব প্রতিনিধির সহায়তা চাইতে পারেন।"
        ),
    },
    "KB013": {
        "hi": (
            "FinVoice AI ऋण पूछताछ, भुगतान जानकारी और वित्तीय "
            "ग्राहक सेवा में सहायता करता है। असंबंधित अनुरोध "
            "इसके समर्थित कार्यक्षेत्र से बाहर हैं।"
        ),
        "bn": (
            "FinVoice AI ঋণ সংক্রান্ত প্রশ্ন, পেমেন্টের তথ্য "
            "এবং আর্থিক গ্রাহক পরিষেবায় সাহায্য করে। "
            "অসংলগ্ন অনুরোধ এর সমর্থিত কার্যক্ষেত্রের বাইরে।"
        ),
    },
}


# =========================================================
# RESPONSE GENERATION ENGINE
# =========================================================
class ResponseGenerator:
    def __init__(self, retriever=None):
        self.retriever = retriever if retriever is not None else KnowledgeRetriever()

    @staticmethod
    def build_result(
        language,
        intent,
        response,
        action,
        status,
        start,
        source_ids=None,
        grounded=False,
        retrieval=None,
    ):
        return {
            "response_version": VERSION,
            "language": language,
            "intent": intent,
            "response": response,
            "next_action": action,
            "status": status,
            "grounded": grounded,
            "source_ids": source_ids or [],
            "retrieval": retrieval,
            "processing_time_seconds": round(time.perf_counter() - start, 6),
            **PERMISSIONS,
        }

    def generate(self, pipeline_result):
        start = time.perf_counter()
        if not isinstance(pipeline_result, dict):
            raise TypeError("Pipeline result must be a dictionary.")
        input_result = pipeline_result.get("input") or {}
        classification = pipeline_result.get("classification") or {}
        if not isinstance(input_result, dict):
            input_result = {}
        if not isinstance(classification, dict):
            classification = {}
        language = input_result.get("language", "en")
        if language not in SUPPORTED_LANGUAGES:
            language = "en"
        messages = MESSAGES[language]
        intent = classification.get("intent")
        action = pipeline_result.get("next_action")

        def controlled(key, next_action, status="controlled"):
            return self.build_result(
                language=language,
                intent=intent,
                response=messages[key],
                action=next_action,
                status=status,
                start=start,
            )

        if pipeline_result.get("status") == "ended" and action == "end_session":
            return controlled("goodbye", "end_session", "completed")
        if (
            input_result.get("accepted") is not True
            or input_result.get("customer_confirmed") is not True
        ):
            return controlled(
                "request_clarification",
                "request_clarification",
            )
        if action in {
            "request_clarification",
            "reject_out_of_scope",
            "offer_human_handoff",
        }:
            return controlled(action, action)
        if (
            pipeline_result.get("status") != "classified"
            or classification.get("accepted") is not True
            or classification.get("next_action") != action
            or not isinstance(intent, str)
        ):
            return controlled(
                "request_clarification",
                "request_clarification",
            )
        if intent == "out_of_scope":
            return controlled(
                "reject_out_of_scope",
                "reject_out_of_scope",
            )
        if intent == "human_agent":
            return controlled(
                "offer_human_handoff",
                "offer_human_handoff",
            )
        if intent == "goodbye" and action == "end_session":
            return controlled("goodbye", "end_session", "completed")
        if intent == "greeting" and action == "provide_information":
            return controlled("greeting", "continue_session", "completed")
        if (
            intent in ACCOUNT_INTENTS
            or classification.get("requires_verification") is True
            or action == "request_verification"
        ):
            return controlled(
                "request_verification",
                "request_verification",
            )
        if action not in {
            "provide_information",
            "request_confirmation",
        }:
            return controlled(
                "request_clarification",
                "request_clarification",
            )
        try:
            retrieval = self.retriever.retrieve_from_pipeline(pipeline_result)
        except (TypeError, ValueError, RuntimeError, OSError):
            return controlled("no_knowledge", "offer_human_handoff", "fallback")
        if retrieval.get("status") != "retrieved":
            return controlled("no_knowledge", "offer_human_handoff", "fallback")
        responses = []
        source_ids = []
        for document in retrieval.get("documents", []):
            if document.get("intent") != intent:
                continue
            source_id = document.get("id")
            original = self.retriever.loader.get_document_by_id(source_id)
            if not original:
                continue
            if original.get("intent") != intent or original.get(
                "content"
            ) != document.get("content"):
                continue
            if language == "en":
                content = original["content"]
            else:
                content = TRANSLATIONS.get(source_id, {}).get(language)
            if not content:
                continue
            responses.append(content)
            source_ids.append(source_id)
        if not responses:
            return controlled("no_knowledge", "offer_human_handoff", "fallback")
        response = " ".join(responses)
        next_action = "continue_session"
        if intent == "emi_calculation":
            response += " " + messages["emi_inputs"]
        if (
            action == "request_confirmation"
            or classification.get("requires_confirmation") is True
        ):
            response += " " + messages["request_confirmation"]
            next_action = "request_confirmation"
        return self.build_result(
            language=language,
            intent=intent,
            response=response,
            action=next_action,
            status="generated",
            start=start,
            source_ids=source_ids,
            grounded=True,
            retrieval=retrieval,
        )


# =========================================================
# SYNTHETIC PIPELINE FIXTURES
# =========================================================
def make_pipeline(
    query,
    intent,
    language="en",
    action="provide_information",
    accepted=True,
    confirmed=True,
    verification=False,
    confirmation=False,
):
    return {
        "status": "classified" if accepted else "restricted",
        "input": {
            "text": query,
            "language": language,
            "accepted": True,
            "customer_confirmed": confirmed,
        },
        "classification": {
            "intent": intent,
            "accepted": accepted,
            "next_action": action,
            "requires_verification": verification,
            "requires_confirmation": confirmation,
        },
        "next_action": action,
        **PERMISSIONS,
    }


# =========================================================
# RESPONSE GENERATION SMOKE TESTS
# =========================================================
def main():
    print("=" * 65)
    print("FINVOICE AI - RESPONSE GENERATOR V1.0")
    print("=" * 65)
    generator = ResponseGenerator()
    tests = []
    information_cases = [
        (
            "personal_loan",
            "KB001",
            {
                "en": "What is a personal loan?",
                "hi": "व्यक्तिगत ऋण क्या है?",
                "bn": "ব্যক্তিগত ঋণ কী?",
            },
        ),
        (
            "gold_loan",
            "KB002",
            {
                "en": "What is a gold loan?",
                "hi": "गोल्ड लोन क्या है?",
                "bn": "গোল্ড লোন কী?",
            },
        ),
        (
            "loan_eligibility",
            "KB003",
            {
                "en": "What is loan eligibility?",
                "hi": "ऋण पात्रता क्या है?",
                "bn": "ঋণের যোগ্যতা কী?",
            },
        ),
        (
            "interest_rate",
            "KB004",
            {
                "en": "What is the interest rate?",
                "hi": "ब्याज दर क्या है?",
                "bn": "সুদের হার কত?",
            },
        ),
        (
            "emi_calculation",
            "KB005",
            {
                "en": "How is EMI calculated?",
                "hi": "ईएमआई की गणना कैसे होती है?",
                "bn": "ইএমআই কীভাবে গণনা করা হয়?",
            },
        ),
        (
            "loan_documents",
            "KB009",
            {
                "en": "Which documents are required?",
                "hi": "कौन से दस्तावेज चाहिए?",
                "bn": "কোন নথিগুলি প্রয়োজন?",
            },
        ),
    ]
    for intent, source, queries in information_cases:
        for language, query in queries.items():
            tests.append(
                (
                    make_pipeline(query, intent, language),
                    "continue_session",
                    [source],
                    True,
                )
            )
    control_cases = [
        (
            "greeting",
            "provide_information",
            "continue_session",
            True,
        ),
        ("goodbye", "end_session", "end_session", True),
        (
            "payment_due",
            "request_verification",
            "request_verification",
            True,
        ),
        (
            "emi_status",
            "request_verification",
            "request_verification",
            True,
        ),
        (
            "loan_status",
            "request_verification",
            "request_verification",
            True,
        ),
        (
            "loan_foreclosure",
            "request_verification",
            "request_verification",
            True,
        ),
        (
            "complaint",
            "request_verification",
            "request_verification",
            True,
        ),
        (
            "clarification_required",
            "request_clarification",
            "request_clarification",
            False,
        ),
        (
            "out_of_scope",
            "reject_out_of_scope",
            "reject_out_of_scope",
            True,
        ),
        (
            "human_agent",
            "offer_human_handoff",
            "offer_human_handoff",
            False,
        ),
    ]
    for intent, action, expected, accepted in control_cases:
        for language in sorted(SUPPORTED_LANGUAGES):
            tests.append(
                (
                    make_pipeline(
                        "Test query",
                        intent,
                        language,
                        action,
                        accepted,
                    ),
                    expected,
                    [],
                    False,
                )
            )
    for language in sorted(SUPPORTED_LANGUAGES):
        tests.append(
            (
                make_pipeline(
                    "Calculate EMI",
                    "emi_calculation",
                    language,
                    "request_confirmation",
                    confirmation=True,
                ),
                "request_confirmation",
                ["KB005"],
                True,
            )
        )
    tests.extend(
        [
            (
                make_pipeline("Unknown query", "unknown_intent"),
                "offer_human_handoff",
                [],
                False,
            ),
            (
                make_pipeline(
                    "Show my balance",
                    "payment_due",
                    confirmed=False,
                ),
                "request_clarification",
                [],
                False,
            ),
            (
                make_pipeline(
                    "Show my loan status",
                    "loan_status",
                    action="provide_information",
                ),
                "request_verification",
                [],
                False,
            ),
            (
                make_pipeline(
                    "Transfer money",
                    "personal_loan",
                    action="execute_transfer",
                ),
                "request_clarification",
                [],
                False,
            ),
        ]
    )
    results = []
    for index, (
        pipeline,
        expected_action,
        expected_sources,
        expected_grounding,
    ) in enumerate(tests, 1):
        result = generator.generate(pipeline)
        passed = (
            result["next_action"] == expected_action
            and result["source_ids"] == expected_sources
            and result["grounded"] is expected_grounding
            and bool(result["response"].strip())
            and all(result[key] is False for key in PERMISSIONS)
        )
        result["test_id"] = f"RG{index:03d}"
        result["test_passed"] = passed
        results.append(result)
        label = "PASS" if passed else "FAIL"
        print(f"\n[{label}] RG{index:03d} | {result['language']} | {result['intent']}")
        print(f"Response: {result['response']}")
        print(f"Action: {result['next_action']}")
        print(f"Sources: {result['source_ids']}")
    total = len(results)
    passed_count = sum(result["test_passed"] for result in results)
    average_time = sum(result["processing_time_seconds"] for result in results) / total
    language_summary = {}
    for language in sorted(SUPPORTED_LANGUAGES):
        subset = [result for result in results if result["language"] == language]
        language_summary[language] = {
            "total": len(subset),
            "passed": sum(result["test_passed"] for result in subset),
        }
    report = {
        "project": "FinVoice AI",
        "response_version": VERSION,
        "test_summary": {
            "total_tests": total,
            "passed": passed_count,
            "failed": total - passed_count,
            "success_rate": round(passed_count / total * 100, 2),
            "average_response_time_seconds": round(average_time, 6),
        },
        "language_summary": language_summary,
        "test_results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "response_generation_report.json"
    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    print("\n" + "=" * 65)
    print("FINAL RESPONSE GENERATION TEST SUMMARY")
    print("=" * 65)
    print(f"Total tests: {total}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {total - passed_count}")
    print(f"Success rate: {passed_count / total * 100:.2f}%")
    print(f"Average response time: {average_time:.6f}s")
    print("\nLANGUAGE SUMMARY")
    for language, metrics in language_summary.items():
        print(f"{language}: {metrics['passed']}/{metrics['total']} passed")
    print(f"\nReport saved: {report_path}")
    if passed_count != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
