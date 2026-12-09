
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "data/financial_intents_v2.csv"
OUTPUT = ROOT / "data/financial_intents_v22.csv"

# Each intent contains 12 expressions in each language.
# Expressions are separated using "|".

DATA = {
    "greeting": {
        "en": "Good to speak with you|Is anybody on the line|Warm greetings|Hope you are doing well|Hello to the finance help desk|A very good afternoon|Can you hear my voice|Greetings to your team|Good day to everyone|Hello there representative|Nice connecting with you|Anybody available to talk",
        "hi": "आपसे बात करके अच्छा लगा|कोई लाइन पर है क्या|सादर नमस्कार|आशा है आप ठीक हैं|ग्राहक सेवा को नमस्ते|शुभ दोपहर|मेरी आवाज सुनाई दे रही है|आपकी टीम को प्रणाम|नमस्कार जी बातचीत शुरू करें|नमस्कार प्रतिनिधि जी|आपसे जुड़कर खुशी हुई|बात करने के लिए कोई उपलब्ध है",
        "bn": "আপনার সঙ্গে কথা বলে ভালো লাগছে|লাইনে কেউ আছেন কি|সাদর অভিবাদন|আশা করি ভালো আছেন|গ্রাহক পরিষেবাকে নমস্কার|শুভ অপরাহ্ণ|আমার আওয়াজ শুনতে পাচ্ছেন|আপনাদের দলকে প্রণাম|আপনার দিন শুভ হোক|নমস্কার প্রতিনিধি মহাশয়|যোগাযোগ করতে পেরে আনন্দিত|কথা বলার মতো কেউ আছেন"
    },

    "goodbye": {
        "en": "We can finish this conversation|Nothing further from my side|I will contact you another day|You may end this session|Our discussion is over|Have a pleasant evening|I am signing off now|That answers everything|Speak with you later|No more assistance needed|I should be leaving now|We are done talking",
        "hi": "अब बातचीत समाप्त कर सकते हैं|मेरी ओर से और कुछ नहीं|किसी और दिन संपर्क करूंगा|इस सत्र को समाप्त कर दीजिए|हमारी चर्चा पूरी हुई|आपकी शाम अच्छी हो|अब मैं विदा लेता हूं|मेरे सभी सवाल हल हो गए|फिर कभी बात करेंगे|अब और सहायता नहीं चाहिए|अब मुझे जाना होगा|हमारी बातचीत खत्म हुई",
        "bn": "এবার কথোপকথন শেষ করা যায়|আমার আর কিছু বলার নেই|অন্যদিন যোগাযোগ করব|এই সেশনটি শেষ করুন|আমাদের আলোচনা সম্পূর্ণ হয়েছে|আপনার সন্ধ্যা ভালো কাটুক|এবার বিদায় নিচ্ছি|সব প্রশ্নের উত্তর পেয়েছি|পরে আবার কথা হবে|আর সাহায্যের প্রয়োজন নেই|এবার আমাকে যেতে হবে|আমাদের কথা শেষ হয়েছে"
    },

    "personal_loan": {
        "en": "I need unsecured borrowing for medical expenses|Can I finance my family celebration|I require money for home renovation|Need emergency funds without pledging property|Can you finance my education expenses|I want credit for household purchases|Need cash for an unexpected hospital bill|Can I borrow for a vacation|I require an unsecured credit facility|Need funds for shifting my residence|Can I finance a family emergency|I want borrowing for private expenses",
        "hi": "इलाज के खर्च के लिए बिना जमानत ऋण चाहिए|पारिवारिक समारोह के लिए पैसे चाहिए|घर की मरम्मत के लिए उधार चाहिए|संपत्ति गिरवी रखे बिना आपातकालीन धन चाहिए|पढ़ाई के खर्च के लिए ऋण चाहिए|घरेलू सामान खरीदने के लिए उधार चाहिए|अस्पताल के अचानक खर्च के लिए पैसे चाहिए|यात्रा के लिए उधार मिल सकता है|बिना सुरक्षा वाला कर्ज चाहिए|घर बदलने के खर्च के लिए धन चाहिए|पारिवारिक आपात स्थिति के लिए ऋण चाहिए|निजी खर्च के लिए उधार लेना है",
        "bn": "চিকিৎসার জন্য জামানত ছাড়া ঋণ চাই|পারিবারিক অনুষ্ঠানের জন্য টাকা দরকার|বাড়ি মেরামতের জন্য ধার চাই|সম্পত্তি বন্ধক না দিয়ে জরুরি টাকা চাই|পড়াশোনার খরচের জন্য ঋণ চাই|গৃহস্থালির জিনিস কেনার জন্য ধার চাই|হাসপাতালের হঠাৎ খরচের জন্য টাকা দরকার|ভ্রমণের জন্য ধার নিতে চাই|জামানতবিহীন ঋণ সুবিধা চাই|বাসা বদলের খরচের জন্য টাকা চাই|পারিবারিক জরুরি অবস্থায় ঋণ দরকার|ব্যক্তিগত খরচের জন্য ধার নিতে চাই"
    },

    "gold_loan": {
        "en": "Can I pledge my gold earrings|Borrowing against twenty two carat jewellery|Can inherited ornaments be pledged|I have a gold bracelet to use as security|How does jewellery backed borrowing work|Can I get cash against a gold ring|I want to pledge my wedding jewellery|Do you accept gold chains as collateral|Need financing against family gold|Can I borrow using gold pendants|Is borrowing against gold coins available|I want a loan secured by ornaments",
        "hi": "क्या सोने की बालियां गिरवी रख सकता हूं|बाईस कैरेट के गहनों पर उधार चाहिए|विरासत में मिले आभूषण गिरवी रख सकते हैं|सोने का कंगन जमानत में देना है|गहनों के बदले ऋण कैसे मिलता है|सोने की अंगूठी पर पैसे मिलेंगे|शादी के गहने गिरवी रखने हैं|सोने की चेन जमानत में लेते हैं|परिवार के सोने पर वित्तीय सहायता चाहिए|सोने के लॉकेट पर उधार चाहिए|सोने के सिक्कों पर ऋण उपलब्ध है|आभूषणों की सुरक्षा पर कर्ज चाहिए",
        "bn": "সোনার দুল বন্ধক রাখতে পারি কি|বাইশ ক্যারেটের গয়নার বিপরীতে ধার চাই|উত্তরাধিকারসূত্রে পাওয়া গয়না বন্ধক রাখা যাবে|সোনার বালা জামানত দিতে চাই|গয়নার বিপরীতে ঋণ কীভাবে পাওয়া যায়|সোনার আংটির বিনিময়ে টাকা পাব কি|বিয়ের গয়না বন্ধক রাখতে চাই|সোনার চেন জামানত হিসেবে নেন কি|পারিবারিক সোনার বিপরীতে ঋণ চাই|সোনার লকেটের বিপরীতে ধার চাই|সোনার মুদ্রার বিপরীতে ঋণ পাওয়া যায়|অলংকার জামানত দিয়ে ঋণ চাই"
    },

    "loan_eligibility": {
        "en": "What income level is needed to qualify|Can a temporary employee qualify for credit|Does my credit history meet your requirements|Are pensioners eligible for borrowing|Can someone without a permanent job qualify|Is there an upper age restriction|Will existing debts affect my eligibility|Can a self employed applicant qualify|Do first time borrowers meet your criteria|Is a low credit rating acceptable|What employment duration is required|Can a recent graduate qualify for financing",
        "hi": "ऋण की पात्रता के लिए कितनी आमदनी चाहिए|अस्थायी कर्मचारी कर्ज के पात्र हैं क्या|मेरा क्रेडिट इतिहास आपकी शर्तों के अनुसार है क्या|पेंशन पाने वाले ऋण के पात्र हैं क्या|स्थायी नौकरी के बिना पात्रता मिलेगी|अधिकतम आयु सीमा क्या है|पुराने कर्ज से पात्रता प्रभावित होगी|स्वरोजगार करने वाले आवेदन कर सकते हैं|पहली बार उधार लेने वाले पात्र हैं क्या|कम क्रेडिट रेटिंग स्वीकार होगी|कितने समय की नौकरी आवश्यक है|नए स्नातक ऋण के पात्र हो सकते हैं",
        "bn": "ঋণের যোগ্যতার জন্য কত আয় দরকার|অস্থায়ী কর্মচারী ঋণের যোগ্য কি|আমার ঋণের ইতিহাস আপনাদের শর্ত পূরণ করে কি|পেনশনভোগীরা ঋণের যোগ্য কি|স্থায়ী চাকরি ছাড়া যোগ্যতা হবে কি|সর্বোচ্চ বয়সসীমা কত|পুরনো ঋণ যোগ্যতাকে প্রভাবিত করবে কি|স্বনিযুক্ত ব্যক্তি আবেদন করতে পারেন কি|প্রথমবার ঋণগ্রহীতারা যোগ্য কি|কম ক্রেডিট রেটিং গ্রহণযোগ্য কি|কতদিনের চাকরি প্রয়োজন|নতুন স্নাতক ঋণের যোগ্য হতে পারেন কি"
    },

    "interest_rate": {
        "en": "What is the cost of borrowing annually|Do you charge fixed or floating interest|What percentage is charged on principal|How expensive is the borrowing rate|Can the interest percentage change later|What is your annual lending rate|Explain the applicable rate of interest|Is interest charged on reducing balance|What rate applies to unsecured credit|Does the interest rate depend on tenure|Tell me the percentage cost of this loan|How much interest is charged each year",
        "hi": "सालाना उधार लेने की दर क्या है|ब्याज स्थिर है या परिवर्तनीय|मूलधन पर कितना प्रतिशत लगता है|कर्ज की ब्याज दर कितनी महंगी है|क्या ब्याज प्रतिशत बाद में बदल सकता है|आपकी वार्षिक ऋण दर क्या है|लागू ब्याज दर समझाइए|घटती शेष राशि पर ब्याज लगता है क्या|बिना जमानत ऋण की दर क्या है|अवधि के अनुसार ब्याज दर बदलती है क्या|इस कर्ज की प्रतिशत लागत बताइए|हर साल कितना ब्याज लगता है",
        "bn": "বার্ষিক ঋণ নেওয়ার হার কত|সুদ স্থির না পরিবর্তনশীল|মূলধনের উপর কত শতাংশ লাগে|ঋণের সুদের হার কত বেশি|সুদের শতাংশ পরে বদলাতে পারে কি|আপনাদের বার্ষিক ঋণের হার কত|প্রযোজ্য সুদের হার বুঝিয়ে দিন|কমতে থাকা বকেয়ার উপর সুদ লাগে কি|জামানতবিহীন ঋণের হার কত|মেয়াদ অনুযায়ী সুদের হার বদলায় কি|এই ঋণের শতাংশ খরচ বলুন|প্রতি বছর কত সুদ লাগে"
    },

    "emi_calculation": {
        "en": "Estimate monthly instalments for fifty thousand|Work out repayment for two years|What would monthly borrowing costs be|Calculate instalments using principal and tenure|Show repayment amount for eighteen months|Compute monthly payment at twelve percent|How much should I budget every month|Estimate instalments if I borrow three lakh|Calculate repayment for a five year term|Compare monthly instalments for different durations|What is the monthly amount for this principal|Help me work out an affordable instalment",
        "hi": "पचास हजार की मासिक किस्त निकालिए|दो साल की मासिक अदायगी की गणना करें|हर महीने कर्ज की कितनी किस्त बनेगी|मूलधन और अवधि से किस्त निकालिए|अठारह महीने की किस्त बताइए|बारह प्रतिशत पर मासिक भुगतान निकालिए|हर महीने कितना बजट रखना होगा|तीन लाख की मासिक किस्त का अनुमान दें|पांच साल की किस्त की गणना करें|अलग अवधियों की मासिक किस्त की तुलना करें|इस मूलधन की मासिक राशि कितनी होगी|मेरे लिए उचित किस्त की गणना करें",
        "bn": "পঞ্চাশ হাজারের মাসিক কিস্তি হিসাব করুন|দুই বছরের মাসিক পরিশোধ হিসাব করুন|প্রতি মাসে ঋণের কত কিস্তি হবে|মূলধন ও মেয়াদ দিয়ে কিস্তি বের করুন|আঠারো মাসের কিস্তি বলুন|বারো শতাংশে মাসিক পেমেন্ট হিসাব করুন|প্রতি মাসে কত বাজেট রাখতে হবে|তিন লাখের মাসিক কিস্তির অনুমান দিন|পাঁচ বছরের কিস্তি হিসাব করুন|বিভিন্ন মেয়াদের মাসিক কিস্তি তুলনা করুন|এই মূলধনের মাসিক পরিমাণ কত হবে|সাশ্রয়ী কিস্তি হিসাব করতে সাহায্য করুন"
    },

    "emi_status": {
        "en": "Has my recent repayment been recorded|Did the automatic debit go through|Verify my last instalment transaction|Is the previous payment reflected in your records|Has my bank transfer been credited|Confirm receipt of my monthly repayment|Was my instalment successfully processed|Can you verify my repayment receipt|Is my recent transaction settled|Has the amount paid been posted|Did my online instalment payment succeed|Check whether my previous instalment is marked paid",
        "hi": "क्या हाल की अदायगी दर्ज हुई है|स्वचालित कटौती सफल हुई क्या|पिछली किस्त का लेनदेन जांचिए|पिछला भुगतान आपके रिकॉर्ड में दिख रहा है|बैंक से भेजी राशि जमा हुई क्या|मासिक भुगतान की प्राप्ति की पुष्टि करें|मेरी किस्त सफलतापूर्वक जमा हुई क्या|अदायगी की रसीद सत्यापित करें|हाल का लेनदेन पूरा हुआ क्या|भुगतान की गई राशि दर्ज हुई क्या|ऑनलाइन किस्त का भुगतान सफल हुआ|पिछली किस्त चुकाई हुई दिख रही है क्या",
        "bn": "সাম্প্রতিক পরিশোধ নথিভুক্ত হয়েছে কি|স্বয়ংক্রিয় টাকা কাটা সফল হয়েছে কি|শেষ কিস্তির লেনদেন যাচাই করুন|আগের পেমেন্ট রেকর্ডে দেখা যাচ্ছে কি|ব্যাংক থেকে পাঠানো টাকা জমা হয়েছে কি|মাসিক পরিশোধ প্রাপ্তির নিশ্চয়তা দিন|আমার কিস্তি সফলভাবে জমা হয়েছে কি|পরিশোধের রসিদ যাচাই করুন|সাম্প্রতিক লেনদেন সম্পন্ন হয়েছে কি|পরিশোধ করা টাকা নথিভুক্ত হয়েছে কি|অনলাইন কিস্তির পেমেন্ট সফল হয়েছে কি|আগের কিস্তি পরিশোধিত দেখাচ্ছে কি"
    },

    "payment_due": {
        "en": "When must I make the next repayment|Tell me the upcoming instalment deadline|Is any repayment currently overdue|What is the last day to pay this month|Do I have an unpaid instalment|When will the next debit happen|How many days remain before payment|What date should I keep funds available|Is my repayment deadline approaching|Which instalment is currently outstanding|When does the payment window close|Tell me my upcoming repayment schedule",
        "hi": "अगली अदायगी कब करनी है|आने वाली किस्त की अंतिम तारीख बताइए|क्या कोई भुगतान समय से बाकी है|इस महीने भुगतान का आखिरी दिन क्या है|क्या मेरी कोई किस्त बकाया है|अगली कटौती कब होगी|भुगतान करने में कितने दिन बाकी हैं|किस तारीख तक खाते में पैसे रखने हैं|क्या अदायगी की अंतिम तारीख पास है|अभी कौन सी किस्त बकाया है|भुगतान की समय सीमा कब समाप्त होगी|आने वाली अदायगी का कार्यक्रम बताइए",
        "bn": "পরবর্তী পরিশোধ কখন করতে হবে|আসন্ন কিস্তির শেষ তারিখ বলুন|কোনো পরিশোধের সময় পেরিয়ে গেছে কি|এই মাসে পেমেন্টের শেষ দিন কোনটি|আমার কোনো কিস্তি বাকি আছে কি|পরবর্তী টাকা কাটা কখন হবে|পেমেন্ট করতে কতদিন বাকি|কোন তারিখে অ্যাকাউন্টে টাকা রাখতে হবে|পরিশোধের শেষ তারিখ কাছে এসেছে কি|বর্তমানে কোন কিস্তি বকেয়া|পেমেন্টের সময়সীমা কখন শেষ হবে|আসন্ন পরিশোধের সময়সূচি বলুন"
    },

    "loan_status": {
        "en": "Has the underwriting process finished|Is my credit request still being reviewed|Did you sanction my borrowing request|When will approved funds be released|Has the verification stage been completed|Track the progress of my credit request|Was my financing request rejected|Has the sanction letter been issued|Is my application awaiting a decision|What stage is my borrowing request at|Have the approved funds been transferred|Check the progress of my submitted application",
        "hi": "क्या ऋण मूल्यांकन की प्रक्रिया पूरी हुई|मेरा कर्ज आवेदन अभी जांच में है क्या|क्या मेरा उधार स्वीकृत हुआ|स्वीकृत धन कब जारी होगा|सत्यापन का चरण पूरा हुआ क्या|मेरे ऋण अनुरोध की प्रगति बताइए|क्या मेरा वित्तीय अनुरोध अस्वीकार हुआ|स्वीकृति पत्र जारी हुआ क्या|मेरे आवेदन पर निर्णय बाकी है क्या|मेरा कर्ज अनुरोध किस चरण में है|स्वीकृत राशि भेजी गई क्या|जमा किए आवेदन की प्रगति जांचिए",
        "bn": "ঋণ মূল্যায়নের প্রক্রিয়া শেষ হয়েছে কি|আমার ঋণের আবেদন এখনও পর্যালোচনায় আছে কি|আমার ধার অনুমোদিত হয়েছে কি|অনুমোদিত টাকা কখন ছাড়া হবে|যাচাইয়ের ধাপ শেষ হয়েছে কি|আমার ঋণের অনুরোধের অগ্রগতি বলুন|আমার অর্থায়নের আবেদন প্রত্যাখ্যাত হয়েছে কি|অনুমোদনপত্র জারি হয়েছে কি|আমার আবেদনের সিদ্ধান্ত বাকি আছে কি|আমার ঋণের অনুরোধ কোন পর্যায়ে আছে|অনুমোদিত টাকা পাঠানো হয়েছে কি|জমা দেওয়া আবেদনের অগ্রগতি যাচাই করুন"
    },

    "loan_documents": {
        "en": "Which identity proofs are acceptable|Do you require bank account statements|Should I submit employment certificates|Is address verification paperwork necessary|Do I need passport size photographs|Which income evidence should I provide|Are digital copies of documents accepted|Do you need tax return records|What paperwork must accompany my application|Is a residence certificate required|Should I provide my employer identification|List the supporting documents for borrowing",
        "hi": "कौन से पहचान प्रमाण स्वीकार हैं|बैंक खाते का विवरण देना जरूरी है क्या|रोजगार प्रमाणपत्र जमा करना होगा क्या|पते के सत्यापन का दस्तावेज जरूरी है|पासपोर्ट आकार की तस्वीरें चाहिए क्या|आमदनी का कौन सा प्रमाण देना है|दस्तावेजों की डिजिटल प्रतियां स्वीकार हैं|आयकर रिटर्न का रिकॉर्ड चाहिए क्या|आवेदन के साथ कौन से कागजात लगेंगे|निवास प्रमाणपत्र आवश्यक है क्या|नियोक्ता का पहचान पत्र देना होगा|ऋण के लिए जरूरी कागजात की सूची दें",
        "bn": "কোন পরিচয় প্রমাণ গ্রহণযোগ্য|ব্যাংক অ্যাকাউন্টের বিবরণ দিতে হবে কি|চাকরির শংসাপত্র জমা দিতে হবে কি|ঠিকানা যাচাইয়ের নথি প্রয়োজন কি|পাসপোর্ট মাপের ছবি লাগবে কি|আয়ের কোন প্রমাণ দিতে হবে|নথির ডিজিটাল কপি গ্রহণযোগ্য কি|আয়কর রিটার্নের রেকর্ড লাগবে কি|আবেদনের সঙ্গে কোন কাগজপত্র লাগবে|বাসস্থানের শংসাপত্র প্রয়োজন কি|নিয়োগকর্তার পরিচয়পত্র দিতে হবে কি|ঋণের সহায়ক নথির তালিকা দিন"
    },

    "loan_foreclosure": {
        "en": "I want to settle the loan before maturity|How can I terminate my borrowing early|Tell me the premature settlement procedure|Can I repay the outstanding principal in one transaction|What are the charges for early closure|I wish to clear all future instalments together|How do I obtain a closure statement|Can I finish repayment ahead of schedule|I want to discharge my remaining liability|Explain full prepayment of the loan|Can I end my credit agreement early|What amount is needed for complete loan settlement",
        "hi": "अवधि पूरी होने से पहले ऋण निपटाना है|कर्ज समय से पहले समाप्त कैसे करें|समयपूर्व निपटान की प्रक्रिया बताइए|बाकी मूलधन एक बार में चुका सकता हूं|जल्दी ऋण बंद करने का शुल्क क्या है|भविष्य की सभी किस्तें एक साथ चुकानी हैं|ऋण बंद करने का विवरण कैसे मिलेगा|निर्धारित समय से पहले अदायगी पूरी कर सकता हूं|बाकी देनदारी पूरी समाप्त करनी है|कर्ज के पूर्ण पूर्व भुगतान की प्रक्रिया समझाइए|ऋण समझौता जल्दी समाप्त कर सकता हूं|पूरे कर्ज के निपटान के लिए कितनी राशि चाहिए",
        "bn": "মেয়াদ শেষ হওয়ার আগে ঋণ মেটাতে চাই|সময়ের আগে ধার বন্ধ করব কীভাবে|আগাম নিষ্পত্তির পদ্ধতি বলুন|বাকি মূলধন একবারে শোধ করতে পারি কি|আগে ঋণ বন্ধ করার চার্জ কত|ভবিষ্যতের সব কিস্তি একসঙ্গে মেটাতে চাই|ঋণ বন্ধের বিবরণ কীভাবে পাব|নির্ধারিত সময়ের আগে পরিশোধ শেষ করতে পারি কি|বাকি দায় সম্পূর্ণ শেষ করতে চাই|ঋণের সম্পূর্ণ আগাম পরিশোধ বুঝিয়ে দিন|ঋণের চুক্তি আগে শেষ করতে পারি কি|সম্পূর্ণ ঋণ নিষ্পত্তির জন্য কত টাকা লাগবে"
    },

    "complaint": {
        "en": "An unauthorized debit appeared on my account|Your staff behaved disrespectfully|I was billed an incorrect processing fee|My refund has not arrived despite repeated requests|The repayment amount was wrongly recorded|I received misleading information from your employee|There is an unexplained charge on my statement|I am dissatisfied with your collection service|My account shows a transaction I never authorized|Your representative made an incorrect promise|I was penalized despite paying on time|Please investigate this incorrect deduction",
        "hi": "मेरे खाते से बिना अनुमति पैसे कटे|आपके कर्मचारी ने दुर्व्यवहार किया|मुझसे गलत प्रोसेसिंग शुल्क लिया गया|बार बार कहने पर भी रिफंड नहीं आया|अदायगी की राशि गलत दर्ज हुई|आपके कर्मचारी ने भ्रामक जानकारी दी|मेरे विवरण में अज्ञात शुल्क है|आपकी वसूली सेवा से असंतुष्ट हूं|मेरे खाते में अनधिकृत लेनदेन दिख रहा है|आपके प्रतिनिधि ने गलत वादा किया|समय पर भुगतान के बावजूद जुर्माना लगा|इस गलत कटौती की जांच कीजिए",
        "bn": "আমার অ্যাকাউন্ট থেকে অনুমতি ছাড়া টাকা কাটা হয়েছে|আপনাদের কর্মী খারাপ ব্যবহার করেছেন|আমার কাছ থেকে ভুল প্রসেসিং ফি নেওয়া হয়েছে|বারবার বলার পরেও টাকা ফেরত আসেনি|পরিশোধের পরিমাণ ভুল নথিভুক্ত হয়েছে|আপনাদের কর্মী বিভ্রান্তিকর তথ্য দিয়েছেন|আমার বিবরণে অজানা চার্জ আছে|আপনাদের আদায় পরিষেবায় অসন্তুষ্ট|অ্যাকাউন্টে অননুমোদিত লেনদেন দেখা যাচ্ছে|আপনাদের প্রতিনিধি ভুল প্রতিশ্রুতি দিয়েছেন|সময়ে পেমেন্ট করেও জরিমানা হয়েছে|এই ভুল টাকা কাটার তদন্ত করুন"
    },

    "human_agent": {
        "en": "Connect me with a real representative|I prefer speaking with an employee|Transfer this conversation to a supervisor|Can a person handle my request|I need assistance from the support desk|Arrange a conversation with a loan officer|Let me speak with someone from your office|I do not want automated assistance|Can you transfer me to customer care staff|I need to discuss this with an executive|Please escalate me to a senior representative|Get me a human customer service operator",
        "hi": "मुझे वास्तविक प्रतिनिधि से जोड़िए|मैं किसी कर्मचारी से बात करना चाहता हूं|बातचीत पर्यवेक्षक को भेजिए|कोई व्यक्ति मेरा अनुरोध संभाल सकता है|सहायता केंद्र के कर्मचारी की मदद चाहिए|ऋण अधिकारी से बातचीत कराइए|आपके कार्यालय के किसी व्यक्ति से बात कराएं|मुझे स्वचालित सहायता नहीं चाहिए|ग्राहक सेवा कर्मचारी से जोड़ सकते हैं|किसी अधिकारी से इस बारे में चर्चा करनी है|वरिष्ठ प्रतिनिधि से संपर्क कराइए|मानव ग्राहक सेवा ऑपरेटर से जोड़िए",
        "bn": "আমাকে একজন প্রকৃত প্রতিনিধির সঙ্গে যুক্ত করুন|আমি একজন কর্মীর সঙ্গে কথা বলতে চাই|কথোপকথনটি সুপারভাইজারের কাছে পাঠান|কোনো ব্যক্তি আমার অনুরোধ সামলাতে পারবেন কি|সহায়তা কেন্দ্রের কর্মীর সাহায্য চাই|ঋণ কর্মকর্তার সঙ্গে কথা বলার ব্যবস্থা করুন|আপনাদের অফিসের কারও সঙ্গে কথা বলান|স্বয়ংক্রিয় সহায়তা চাই না|গ্রাহক পরিষেবার কর্মীর সঙ্গে যুক্ত করবেন কি|একজন কর্মকর্তার সঙ্গে আলোচনা করতে চাই|সিনিয়র প্রতিনিধির সঙ্গে যোগাযোগ করান|মানব গ্রাহক পরিষেবা অপারেটরের সঙ্গে যুক্ত করুন"
    },

    "out_of_scope": {
        "en": "Recommend a vegetarian dinner recipe|Who discovered gravity|Teach me Python programming|What is the capital of Japan|Suggest a movie for tonight|Explain how plants grow|Find a cricket match result|How do I repair a bicycle|Translate this poem into French|Suggest exercises for beginners|Tell me about the solar system|How can I grow tomatoes",
        "hi": "शाकाहारी खाना बनाने की विधि बताइए|गुरुत्वाकर्षण की खोज किसने की|पाइथन प्रोग्रामिंग सिखाइए|जापान की राजधानी क्या है|आज रात देखने के लिए फिल्म सुझाइए|पौधे कैसे बढ़ते हैं समझाइए|क्रिकेट मैच का परिणाम बताइए|साइकिल की मरम्मत कैसे करें|इस कविता का फ्रेंच में अनुवाद करें|शुरुआती लोगों के लिए व्यायाम सुझाइए|सौरमंडल के बारे में बताइए|टमाटर कैसे उगाएं",
        "bn": "নিরামিষ রান্নার রেসিপি বলুন|মাধ্যাকর্ষণ কে আবিষ্কার করেছিলেন|পাইথন প্রোগ্রামিং শেখান|জাপানের রাজধানী কী|আজ রাতে দেখার জন্য সিনেমা বলুন|গাছ কীভাবে বেড়ে ওঠে বুঝিয়ে দিন|ক্রিকেট ম্যাচের ফলাফল বলুন|সাইকেল মেরামত কীভাবে করব|এই কবিতাটি ফরাসিতে অনুবাদ করুন|নতুনদের জন্য ব্যায়াম বলুন|সৌরজগৎ সম্পর্কে বলুন|টমেটো কীভাবে চাষ করব"
    }
}


def normalize(text):
    return " ".join(
        unicodedata.normalize(
            "NFKC", str(text)
        ).lower().split()
    )


print("=" * 65)
print("FINVOICE AI - SEMANTIC DATASET V2.2")
print("=" * 65)

base = pd.read_csv(SOURCE)

base = base[["text", "intent", "language"]].copy()

base["text"] = base["text"].map(normalize)

assert len(base) == 360
assert not base["text"].duplicated().any()

# Preserve the original 90 held-out examples.
# They must not be introduced into the training set.

from sklearn.model_selection import train_test_split

base["stratum"] = (
    base["intent"] + "_" + base["language"]
)

_, previous_test = train_test_split(
    base,
    test_size=0.25,
    random_state=42,
    stratify=base["stratum"]
)

old_test_texts = set(previous_test["text"])

base["split"] = base["text"].apply(
    lambda text: (
        "legacy_test"
        if text in old_test_texts
        else "development"
    )
)

base["source"] = "v2_base"

new_rows = []

for intent, languages in DATA.items():

    for language, content in languages.items():

        expressions = content.split("|")

        assert len(expressions) == 12, (
            intent, language, len(expressions)
        )

        for text in expressions:

            new_rows.append({
                "text": normalize(text),
                "intent": intent,
                "language": language,
                "source": "v22_semantic",
                "split": "development"
            })

new_df = pd.DataFrame(new_rows)

assert len(new_df) == 540

df = pd.concat(
    [
        base.drop(columns=["stratum"]),
        new_df
    ],
    ignore_index=True
)

df["group_id"] = [
    f"V22_G{i:04d}"
    for i in range(len(df))
]

# Structural validation
assert len(df) == 900
assert df["intent"].nunique() == 15
assert df["language"].nunique() == 3
assert not df.isna().any().any()

duplicates = df[
    df["text"].duplicated(keep=False)
]

if not duplicates.empty:

    print("\nDUPLICATE TEXTS DETECTED")
    print(duplicates.to_string(index=False))

    raise ValueError(
        "Resolve duplicate sentences before training."
    )

assert df["group_id"].is_unique

assert (
    df.groupby(
        ["intent", "language"]
    ).size() == 20
).all()

df.to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

print(f"Original samples: {len(base)}")
print(f"New semantic samples: {len(new_df)}")
print(f"Total samples: {len(df)}")
print(f"Intent classes: {df['intent'].nunique()}")
print(f"Languages: {df['language'].nunique()}")
print(f"Unique groups: {df['group_id'].nunique()}")
print(f"Duplicates: {df['text'].duplicated().sum()}")
print(f"Missing values: {df.isna().sum().sum()}")

print("\nLANGUAGE DISTRIBUTION")
print(df["language"].value_counts())

print("\nINTENT DISTRIBUTION")
print(df["intent"].value_counts())

print("\nDATASET PARTITIONS")
print(df["split"].value_counts())

print("\n[PASS] Dataset structural validation")
print(f"Saved: {OUTPUT}")
