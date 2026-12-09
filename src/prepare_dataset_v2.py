
from pathlib import Path
import unicodedata
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

# Preserve original dataset
df = pd.read_csv(DATA_DIR / "financial_intents_v1.csv")

# Additional multilingual vocabulary
# Format: intent, English, Hindi, Bengali

NEW_SAMPLES = [
    ("greeting",
     "Hey there",
     "हाय जी",
     "হাই"),

    ("greeting",
     "Greetings to you",
     "आपको प्रणाम",
     "আপনাকে প্রণাম"),

    ("greeting",
     "Hello customer support",
     "हेलो कस्टमर सपोर्ट",
     "হ্যালো কাস্টমার সাপোর্ট"),

    ("goodbye",
     "Bye for now",
     "अभी के लिए बाय",
     "এখনকার মতো বিদায়"),

    ("goodbye",
     "Thanks for your help",
     "मदद के लिए शुक्रिया",
     "সাহায্যের জন্য ধন্যবাদ"),

    ("goodbye",
     "Please disconnect the call",
     "कॉल बंद कर दीजिए",
     "কলটি শেষ করুন"),

    ("personal_loan",
     "I need an unsecured cash loan",
     "बिना गारंटी का पर्सनल लोन चाहिए",
     "জামানত ছাড়া ব্যক্তিগত ঋণ চাই"),

    ("personal_loan",
     "Can I apply for emergency personal finance",
     "आपातकालीन व्यक्तिगत ऋण चाहिए",
     "জরুরি ব্যক্তিগত ঋণ নিতে চাই"),

    ("personal_loan",
     "I want a personal loan for medical expenses",
     "इलाज के लिए पर्सनल लोन चाहिए",
     "চিকিৎসার জন্য পার্সোনাল লোন চাই"),

    ("gold_loan",
     "Can I get cash against my ornaments",
     "गहनों के बदले पैसे चाहिए",
     "গয়নার বিনিময়ে টাকা চাই"),

    ("gold_loan",
     "I want to mortgage my gold necklace",
     "सोने का हार गिरवी रखना है",
     "সোনার হার বন্ধক রাখতে চাই"),

    ("gold_loan",
     "How much loan can I get against jewellery",
     "गहनों पर कितना लोन मिलेगा",
     "গয়নার বিপরীতে কত ঋণ পাব"),

    ("loan_eligibility",
     "What credit score is needed to qualify",
     "लोन के लिए कितना क्रेडिट स्कोर चाहिए",
     "ঋণের জন্য কত ক্রেডিট স্কোর দরকার"),

    ("loan_eligibility",
     "Can an unemployed person qualify",
     "क्या बेरोजगार व्यक्ति लोन ले सकता है",
     "বেকার ব্যক্তি কি ঋণ পাওয়ার যোগ্য"),

    ("loan_eligibility",
     "Check whether I qualify for borrowing",
     "मेरी ऋण पात्रता जांचिए",
     "আমার ঋণের যোগ্যতা যাচাই করুন"),

    ("interest_rate",
     "Tell me the borrowing interest percentage",
     "ऋण का ब्याज प्रतिशत बताएं",
     "ঋণের সুদের শতাংশ বলুন"),

    ("interest_rate",
     "What is the yearly interest charged",
     "सालाना ब्याज कितना लगता है",
     "বাৎসরিক সুদ কত লাগে"),

    ("interest_rate",
     "Is there a lower interest rate available",
     "क्या कम ब्याज दर उपलब्ध है",
     "কম সুদের হার পাওয়া যাবে কি"),

    ("emi_calculation",
     "Compute installments for 50000 rupees",
     "50000 रुपये की किस्त की गणना करें",
     "50000 টাকার কিস্তি হিসাব করুন"),

    ("emi_calculation",
     "Estimate monthly EMI for two years",
     "दो साल की मासिक ईएमआई निकालिए",
     "দুই বছরের মাসিক ইএমআই হিসাব করুন"),

    ("emi_calculation",
     "How much would I repay every month",
     "हर महीने कितनी किस्त चुकानी होगी",
     "প্রতি মাসে কত কিস্তি দিতে হবে"),

    ("emi_status",
     "Was my EMI transaction successful",
     "क्या मेरी ईएमआई ट्रांजैक्शन सफल हुई",
     "আমার ইএমআই লেনদেন সফল হয়েছে কি"),

    ("emi_status",
     "Confirm receipt of my installment",
     "मेरी किस्त मिलने की पुष्टि करें",
     "আমার কিস্তি পাওয়ার বিষয়টি নিশ্চিত করুন"),

    ("emi_status",
     "Check whether my payment has cleared",
     "जांचें मेरा भुगतान पूरा हुआ या नहीं",
     "আমার পেমেন্ট সম্পন্ন হয়েছে কি দেখুন"),

    ("payment_due",
     "What is the deadline for my installment",
     "मेरी किस्त की अंतिम तारीख क्या है",
     "আমার কিস্তির শেষ তারিখ কী"),

    ("payment_due",
     "How much overdue EMI do I owe",
     "मेरी कितनी ईएमआई बकाया है",
     "আমার কত ইএমআই বকেয়া রয়েছে"),

    ("payment_due",
     "Show my upcoming repayment date",
     "आगामी भुगतान की तारीख दिखाएं",
     "আগামী পরিশোধের তারিখ দেখান"),

    ("loan_status",
     "Has my application been rejected",
     "क्या मेरा ऋण आवेदन अस्वीकार हुआ",
     "আমার ঋণের আবেদন বাতিল হয়েছে কি"),

    ("loan_status",
     "Is my application still under review",
     "क्या मेरा आवेदन अभी जांच में है",
     "আমার আবেদন কি এখনও পর্যালোচনাধীন"),

    ("loan_status",
     "Has the loan amount been disbursed",
     "क्या ऋण राशि जारी हो गई",
     "ঋণের টাকা বিতরণ হয়েছে কি"),

    ("loan_documents",
     "Is PAN card required for application",
     "क्या आवेदन के लिए पैन कार्ड चाहिए",
     "আবেদনের জন্য প্যান কার্ড লাগবে কি"),

    ("loan_documents",
     "Which KYC documents should I submit",
     "कौन से केवाईसी दस्तावेज जमा करूं",
     "কোন কেওয়াইসি নথি জমা দেব"),

    ("loan_documents",
     "Do you require bank statements",
     "क्या बैंक स्टेटमेंट जरूरी है",
     "ব্যাংক স্টেটমেন্ট কি প্রয়োজন"),

    ("loan_foreclosure",
     "I want to close my loan account permanently",
     "मेरा ऋण खाता पूरी तरह बंद करना है",
     "আমার ঋণ অ্যাকাউন্ট পুরোপুরি বন্ধ করতে চাই"),

    ("loan_foreclosure",
     "Can I repay everything before maturity",
     "समय से पहले पूरा ऋण चुका सकता हूं",
     "মেয়াদের আগে পুরো ঋণ শোধ করতে পারি কি"),

    ("loan_foreclosure",
     "Tell me the early settlement procedure",
     "समयपूर्व ऋण निपटान की प्रक्रिया बताएं",
     "আগাম ঋণ নিষ্পত্তির পদ্ধতি বলুন"),

    ("complaint",
     "I want to report a billing error",
     "बिलिंग की गलती की शिकायत करनी है",
     "বিলিংয়ের ভুলের অভিযোগ করতে চাই"),

    ("complaint",
     "My account was charged twice",
     "मेरे खाते से दो बार पैसे काटे गए",
     "আমার অ্যাকাউন্ট থেকে দুবার টাকা কাটা হয়েছে"),

    ("complaint",
     "Register a grievance about your service",
     "आपकी सेवा के खिलाफ शिकायत दर्ज करें",
     "আপনাদের পরিষেবার বিরুদ্ধে অভিযোগ নথিভুক্ত করুন"),

    ("human_agent",
     "I need to speak with a customer service officer",
     "ग्राहक सेवा अधिकारी से बात करनी है",
     "গ্রাহক পরিষেবা কর্মকর্তার সঙ্গে কথা বলতে চাই"),

    ("human_agent",
     "Transfer this call to your staff",
     "यह कॉल कर्मचारी को ट्रांसफर करें",
     "কলটি কর্মচারীর কাছে ট্রান্সফার করুন"),

    ("human_agent",
     "I do not want automated support",
     "मुझे ऑटोमेटेड सपोर्ट नहीं चाहिए",
     "আমি স্বয়ংক্রিয় পরিষেবা চাই না"),

    ("out_of_scope",
     "Recommend a restaurant",
     "एक रेस्तरां सुझाइए",
     "একটি রেস্তোরাঁর পরামর্শ দিন"),

    ("out_of_scope",
     "Who won the football match",
     "फुटबॉल मैच किसने जीता",
     "ফুটবল ম্যাচে কে জিতেছে"),

    ("out_of_scope",
     "Order a pizza for me",
     "मेरे लिए पिज्जा ऑर्डर करो",
     "আমার জন্য পিৎজা অর্ডার করুন")
]

records = []

for intent, en, hi, bn in NEW_SAMPLES:
    for language, text in zip(
        ["en", "hi", "bn"], [en, hi, bn]
    ):
        records.append({
            "text": text,
            "intent": intent,
            "language": language
        })

df = pd.concat(
    [df, pd.DataFrame(records)],
    ignore_index=True
)

def normalize(text):
    return " ".join(
        unicodedata.normalize("NFKC", text)
        .lower().split()
    )

df["text"] = df["text"].apply(normalize)

df = df.drop_duplicates(
    subset=["text"]
).reset_index(drop=True)

# Each original sentence receives a unique group ID.
# Augmented variants will inherit this ID.
df["group_id"] = [
    f"G{i:04d}" for i in range(len(df))
]

output = DATA_DIR / "financial_intents_v2.csv"

df.to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)

print("=" * 55)
print("FINVOICE AI - DATASET V2.0")
print("=" * 55)
print("Base samples:", len(df))
print("Intent classes:", df["intent"].nunique())
print("Languages:", df["language"].nunique())
print("Missing values:", df.isnull().sum().sum())
print("Duplicates:", df["text"].duplicated().sum())
print("\nLanguage distribution:")
print(df["language"].value_counts())
print("\nIntent distribution:")
print(df["intent"].value_counts())
print("\nSaved:", output)
