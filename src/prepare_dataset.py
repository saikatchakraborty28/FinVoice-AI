
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

INTENTS = {
    "greeting": {
        "en": [
            "Hello", "Good morning", "Hi there",
            "Good evening", "How are you"
        ],
        "hi": [
            "नमस्ते", "सुप्रभात", "आप कैसे हैं",
            "हेलो", "नमस्कार"
        ],
        "bn": [
            "নমস্কার", "শুভ সকাল", "আপনি কেমন আছেন",
            "হ্যালো", "শুভ সন্ধ্যা"
        ]
    },
    "personal_loan": {
        "en": [
            "I need a personal loan",
            "How can I apply for a personal loan",
            "Tell me about unsecured loans",
            "I want to borrow money for personal expenses",
            "Do you provide personal loans"
        ],
        "hi": [
            "मुझे पर्सनल लोन चाहिए",
            "पर्सनल लोन कैसे मिलेगा",
            "व्यक्तिगत ऋण के बारे में बताइए",
            "मुझे निजी खर्च के लिए लोन चाहिए",
            "क्या आप पर्सनल लोन देते हैं"
        ],
        "bn": [
            "আমার ব্যক্তিগত ঋণ দরকার",
            "পার্সোনাল লোন কীভাবে পাব",
            "ব্যক্তিগত ঋণ সম্পর্কে বলুন",
            "ব্যক্তিগত খরচের জন্য ঋণ চাই",
            "আপনারা কি পার্সোনাল লোন দেন"
        ]
    },
    "gold_loan": {
        "en": [
            "I want a gold loan",
            "Can I borrow money against gold",
            "How does a gold loan work",
            "Can I pledge my jewellery",
            "Tell me about loans against gold"
        ],
        "hi": [
            "मुझे गोल्ड लोन चाहिए",
            "सोने पर लोन कैसे मिलेगा",
            "क्या गहने गिरवी रख सकते हैं",
            "गोल्ड लोन के बारे में बताइए",
            "सोने के बदले ऋण चाहिए"
        ],
        "bn": [
            "আমার গোল্ড লোন দরকার",
            "সোনা বন্ধক রেখে ঋণ পাব কি",
            "গোল্ড লোন কীভাবে কাজ করে",
            "গয়না বন্ধক রাখতে চাই",
            "সোনার বিপরীতে ঋণ সম্পর্কে বলুন"
        ]
    },
    "loan_eligibility": {
        "en": [
            "Am I eligible for a loan",
            "What are the eligibility criteria",
            "What is the minimum age for a loan",
            "Can a salaried employee get a loan",
            "What income is required to qualify"
        ],
        "hi": [
            "क्या मैं लोन के लिए पात्र हूं",
            "लोन की पात्रता क्या है",
            "लोन के लिए न्यूनतम उम्र क्या है",
            "क्या नौकरी करने वाले को लोन मिलेगा",
            "लोन के लिए कितनी आय चाहिए"
        ],
        "bn": [
            "আমি কি ঋণের জন্য যোগ্য",
            "ঋণের যোগ্যতার শর্ত কী",
            "ঋণের জন্য ন্যূনতম বয়স কত",
            "চাকরি করলে ঋণ পাওয়া যাবে কি",
            "ঋণের জন্য কত আয় দরকার"
        ]
    },
    "interest_rate": {
        "en": [
            "What is the interest rate",
            "How much interest do you charge",
            "Tell me the annual loan rate",
            "Is the interest fixed or floating",
            "What percentage of interest applies"
        ],
        "hi": [
            "ब्याज दर कितनी है",
            "लोन पर कितना ब्याज लगेगा",
            "वार्षिक ब्याज दर बताइए",
            "ब्याज दर फिक्स है या फ्लोटिंग",
            "कितने प्रतिशत ब्याज देना होगा"
        ],
        "bn": [
            "সুদের হার কত",
            "ঋণে কত সুদ দিতে হবে",
            "বার্ষিক সুদের হার বলুন",
            "সুদের হার স্থির না পরিবর্তনশীল",
            "কত শতাংশ সুদ লাগবে"
        ]
    },
    "emi_calculation": {
        "en": [
            "Calculate my monthly EMI",
            "How much will my installment be",
            "Calculate EMI for one lakh rupees",
            "I want to estimate monthly repayments",
            "Show me the EMI calculator"
        ],
        "hi": [
            "मेरी ईएमआई की गणना करें",
            "मासिक किस्त कितनी होगी",
            "एक लाख की ईएमआई निकालिए",
            "मासिक भुगतान का अनुमान बताइए",
            "ईएमआई कैलकुलेटर दिखाइए"
        ],
        "bn": [
            "আমার ইএমআই হিসাব করুন",
            "মাসিক কিস্তি কত হবে",
            "এক লক্ষ টাকার ইএমআই কত",
            "মাসিক পরিশোধের হিসাব দিন",
            "ইএমআই ক্যালকুলেটর দেখান"
        ]
    },
    "emi_status": {
        "en": [
            "Has my EMI been paid",
            "Check my installment payment status",
            "Did you receive my last payment",
            "Show my EMI payment history",
            "Was my monthly installment successful"
        ],
        "hi": [
            "क्या मेरी ईएमआई जमा हो गई",
            "मेरी किस्त का स्टेटस बताइए",
            "क्या पिछला भुगतान मिला",
            "ईएमआई भुगतान का इतिहास दिखाइए",
            "क्या मेरी किस्त सफल रही"
        ],
        "bn": [
            "আমার ইএমআই জমা হয়েছে কি",
            "কিস্তির পেমেন্ট স্ট্যাটাস দেখুন",
            "আমার শেষ পেমেন্ট পেয়েছেন কি",
            "কিস্তির পেমেন্ট ইতিহাস দেখান",
            "আমার মাসিক কিস্তি সফল হয়েছে কি"
        ]
    },
    "payment_due": {
        "en": [
            "When is my next payment due",
            "Tell me my EMI due date",
            "Do I have any overdue payments",
            "What is my outstanding installment",
            "When should I pay my next installment"
        ],
        "hi": [
            "अगली किस्त कब देनी है",
            "ईएमआई की अंतिम तारीख बताइए",
            "क्या मेरा कोई भुगतान बाकी है",
            "मेरी बकाया किस्त कितनी है",
            "अगला भुगतान कब करना है"
        ],
        "bn": [
            "পরবর্তী কিস্তি কবে দিতে হবে",
            "ইএমআই দেওয়ার শেষ তারিখ বলুন",
            "আমার কোনো বকেয়া আছে কি",
            "আমার বকেয়া কিস্তি কত",
            "পরবর্তী পেমেন্ট কবে করতে হবে"
        ]
    },
    "loan_status": {
        "en": [
            "Check my loan application status",
            "Has my loan been approved",
            "Track my loan application",
            "When will my loan be sanctioned",
            "Is my loan application pending"
        ],
        "hi": [
            "मेरे लोन का स्टेटस बताइए",
            "क्या मेरा लोन मंजूर हुआ",
            "लोन आवेदन ट्रैक करें",
            "मेरा लोन कब स्वीकृत होगा",
            "क्या मेरा आवेदन लंबित है"
        ],
        "bn": [
            "আমার ঋণের স্ট্যাটাস দেখুন",
            "আমার ঋণ অনুমোদিত হয়েছে কি",
            "ঋণের আবেদন ট্র্যাক করুন",
            "আমার ঋণ কবে অনুমোদিত হবে",
            "আমার আবেদন কি অপেক্ষায় আছে"
        ]
    },
    "loan_documents": {
        "en": [
            "What documents are required",
            "Do I need identity proof",
            "Which papers are needed for a loan",
            "Is income proof necessary",
            "Tell me the loan document checklist"
        ],
        "hi": [
            "लोन के लिए कौन से दस्तावेज चाहिए",
            "क्या पहचान पत्र जरूरी है",
            "ऋण के लिए कौन से कागज लगेंगे",
            "क्या आय प्रमाण जरूरी है",
            "लोन दस्तावेजों की सूची बताइए"
        ],
        "bn": [
            "ঋণের জন্য কী কী নথি দরকার",
            "পরিচয়পত্র কি প্রয়োজন",
            "ঋণের জন্য কোন কাগজ লাগবে",
            "আয়ের প্রমাণ কি দরকার",
            "ঋণের নথির তালিকা দিন"
        ]
    },
    "loan_foreclosure": {
        "en": [
            "Can I close my loan early",
            "How do I foreclose my loan",
            "What are the prepayment charges",
            "I want to repay the full loan",
            "Can I settle the remaining balance"
        ],
        "hi": [
            "क्या लोन जल्दी बंद कर सकता हूं",
            "लोन फोरक्लोजर कैसे करें",
            "प्रीपेमेंट शुल्क कितना है",
            "पूरा लोन चुकाना चाहता हूं",
            "बकाया राशि का भुगतान करना है"
        ],
        "bn": [
            "আমি কি ঋণ আগেই বন্ধ করতে পারি",
            "ঋণ ফোরক্লোজার কীভাবে করব",
            "আগাম পরিশোধের চার্জ কত",
            "পুরো ঋণ পরিশোধ করতে চাই",
            "বাকি টাকা মিটিয়ে দিতে চাই"
        ]
    },
    "complaint": {
        "en": [
            "I want to register a complaint",
            "I have a problem with my loan",
            "My payment was incorrectly recorded",
            "I was charged an incorrect fee",
            "I am unhappy with the service"
        ],
        "hi": [
            "मुझे शिकायत दर्ज करनी है",
            "मेरे लोन में समस्या है",
            "मेरा भुगतान गलत दर्ज हुआ",
            "मुझसे गलत शुल्क लिया गया",
            "मैं सेवा से संतुष्ट नहीं हूं"
        ],
        "bn": [
            "আমি অভিযোগ জানাতে চাই",
            "আমার ঋণে সমস্যা হয়েছে",
            "আমার পেমেন্ট ভুলভাবে নথিভুক্ত হয়েছে",
            "আমার থেকে ভুল চার্জ নেওয়া হয়েছে",
            "আমি পরিষেবায় সন্তুষ্ট নই"
        ]
    },
    "human_agent": {
        "en": [
            "Connect me to a human agent",
            "I want to speak to customer care",
            "Transfer me to a representative",
            "Let me talk to a real person",
            "Connect me to a support executive"
        ],
        "hi": [
            "मुझे किसी अधिकारी से बात करनी है",
            "कस्टमर केयर से जोड़िए",
            "किसी इंसान से बात कराइए",
            "सपोर्ट एजेंट से बात करनी है",
            "प्रतिनिधि से संपर्क कराइए"
        ],
        "bn": [
            "একজন প্রতিনিধির সঙ্গে কথা বলতে চাই",
            "কাস্টমার কেয়ারে সংযোগ করুন",
            "একজন মানুষের সঙ্গে কথা বলতে চাই",
            "সাপোর্ট এজেন্টের সঙ্গে কথা বলব",
            "আমাকে কর্মকর্তার সঙ্গে যুক্ত করুন"
        ]
    },
    "goodbye": {
        "en": [
            "Goodbye", "Thank you", "See you later",
            "Have a nice day", "End the conversation"
        ],
        "hi": [
            "अलविदा", "धन्यवाद", "फिर मिलेंगे",
            "आपका दिन शुभ हो", "बातचीत समाप्त करें"
        ],
        "bn": [
            "বিদায়", "ধন্যবাদ", "আবার দেখা হবে",
            "আপনার দিন ভালো কাটুক", "কথোপকথন শেষ করুন"
        ]
    },
    "out_of_scope": {
        "en": [
            "What is the cricket score",
            "Tell me a joke",
            "What is today's weather",
            "Book a movie ticket",
            "Play a song"
        ],
        "hi": [
            "क्रिकेट का स्कोर क्या है",
            "मुझे चुटकुला सुनाओ",
            "आज मौसम कैसा है",
            "फिल्म की टिकट बुक करो",
            "गाना चलाओ"
        ],
        "bn": [
            "ক্রিকেটের স্কোর কত",
            "একটি কৌতুক বলুন",
            "আজকের আবহাওয়া কেমন",
            "সিনেমার টিকিট বুক করুন",
            "একটি গান চালান"
        ]
    }
}

records = []

for intent, languages in INTENTS.items():
    for language, sentences in languages.items():
        for sentence in sentences:
            records.append({
                "text": sentence,
                "intent": intent,
                "language": language
            })

df = pd.DataFrame(records)

df = df.drop_duplicates(subset=["text"])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

output_path = DATA_DIR / "financial_intents.csv"
df.to_csv(output_path, index=False, encoding="utf-8-sig")

print("=" * 55)
print("FINVOICE AI - DATASET GENERATION")
print("=" * 55)
print("Total samples:", len(df))
print("Total intents:", df["intent"].nunique())
print("Total languages:", df["language"].nunique())
print("\nLanguage distribution:")
print(df["language"].value_counts())
print("\nIntent distribution:")
print(df["intent"].value_counts())
print("\nMissing values:", df.isnull().sum().sum())
print("Duplicate texts:", df["text"].duplicated().sum())
print("\nDataset saved:", output_path)
