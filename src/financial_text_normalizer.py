import re
from datetime import date
from unicodedata import decimal

VERSION = "1.0"

SUPPORTED_LANGUAGES = {"en", "hi", "bn"}
MAX_NUMBER = 999_999_999

EN_SMALL = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]

EN_TENS = [
    "zero",
    "ten",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
]

HI_SMALL = [
    "शून्य",
    "एक",
    "दो",
    "तीन",
    "चार",
    "पाँच",
    "छह",
    "सात",
    "आठ",
    "नौ",
    "दस",
    "ग्यारह",
    "बारह",
    "तेरह",
    "चौदह",
    "पंद्रह",
    "सोलह",
    "सत्रह",
    "अठारह",
    "उन्नीस",
    "बीस",
    "इक्कीस",
    "बाईस",
    "तेईस",
    "चौबीस",
    "पच्चीस",
    "छब्बीस",
    "सत्ताईस",
    "अट्ठाईस",
    "उनतीस",
    "तीस",
    "इकतीस",
    "बत्तीस",
    "तैंतीस",
    "चौंतीस",
    "पैंतीस",
    "छत्तीस",
    "सैंतीस",
    "अड़तीस",
    "उनतालीस",
    "चालीस",
    "इकतालीस",
    "बयालीस",
    "तैंतालीस",
    "चवालीस",
    "पैंतालीस",
    "छियालीस",
    "सैंतालीस",
    "अड़तालीस",
    "उनचास",
    "पचास",
    "इक्यावन",
    "बावन",
    "तिरपन",
    "चौवन",
    "पचपन",
    "छप्पन",
    "सत्तावन",
    "अट्ठावन",
    "उनसठ",
    "साठ",
    "इकसठ",
    "बासठ",
    "तिरसठ",
    "चौंसठ",
    "पैंसठ",
    "छियासठ",
    "सड़सठ",
    "अड़सठ",
    "उनहत्तर",
    "सत्तर",
    "इकहत्तर",
    "बहत्तर",
    "तिहत्तर",
    "चौहत्तर",
    "पचहत्तर",
    "छिहत्तर",
    "सतहत्तर",
    "अठहत्तर",
    "उनासी",
    "अस्सी",
    "इक्यासी",
    "बयासी",
    "तिरासी",
    "चौरासी",
    "पचासी",
    "छियासी",
    "सत्तासी",
    "अट्ठासी",
    "नवासी",
    "नब्बे",
    "इक्यानवे",
    "बानवे",
    "तिरानवे",
    "चौरानवे",
    "पचानवे",
    "छियानवे",
    "सत्तानवे",
    "अट्ठानवे",
    "निन्यानवे",
]

BN_SMALL = [
    "শূন্য",
    "এক",
    "দুই",
    "তিন",
    "চার",
    "পাঁচ",
    "ছয়",
    "সাত",
    "আট",
    "নয়",
    "দশ",
    "এগারো",
    "বারো",
    "তেরো",
    "চৌদ্দ",
    "পনেরো",
    "ষোলো",
    "সতেরো",
    "আঠারো",
    "উনিশ",
    "বিশ",
    "একুশ",
    "বাইশ",
    "তেইশ",
    "চব্বিশ",
    "পঁচিশ",
    "ছাব্বিশ",
    "সাতাশ",
    "আটাশ",
    "ঊনত্রিশ",
    "ত্রিশ",
    "একত্রিশ",
    "বত্রিশ",
    "তেত্রিশ",
    "চৌত্রিশ",
    "পঁয়ত্রিশ",
    "ছত্রিশ",
    "সাঁইত্রিশ",
    "আটত্রিশ",
    "ঊনচল্লিশ",
    "চল্লিশ",
    "একচল্লিশ",
    "বিয়াল্লিশ",
    "তেতাল্লিশ",
    "চুয়াল্লিশ",
    "পঁয়তাল্লিশ",
    "ছেচল্লিশ",
    "সাতচল্লিশ",
    "আটচল্লিশ",
    "ঊনপঞ্চাশ",
    "পঞ্চাশ",
    "একান্ন",
    "বাহান্ন",
    "তিপ্পান্ন",
    "চুয়ান্ন",
    "পঞ্চান্ন",
    "ছাপ্পান্ন",
    "সাতান্ন",
    "আটান্ন",
    "ঊনষাট",
    "ষাট",
    "একষট্টি",
    "বাষট্টি",
    "তেষট্টি",
    "চৌষট্টি",
    "পঁয়ষট্টি",
    "ছেষট্টি",
    "সাতষট্টি",
    "আটষট্টি",
    "ঊনসত্তর",
    "সত্তর",
    "একাত্তর",
    "বাহাত্তর",
    "তিয়াত্তর",
    "চুয়াত্তর",
    "পঁচাত্তর",
    "ছিয়াত্তর",
    "সাতাত্তর",
    "আটাত্তর",
    "ঊনআশি",
    "আশি",
    "একাশি",
    "বিরাশি",
    "তিরাশি",
    "চুরাশি",
    "পঁচাশি",
    "ছিয়াশি",
    "সাতাশি",
    "আটাশি",
    "ঊননব্বই",
    "নব্বই",
    "একানব্বই",
    "বিরানব্বই",
    "তিরানব্বই",
    "চুরানব্বই",
    "পঁচানব্বই",
    "ছিয়ানব্বই",
    "সাতানব্বই",
    "আটানব্বই",
    "নিরানব্বই",
]

SCALES = {
    "en": ("hundred", "thousand", "lakh", "crore"),
    "hi": ("सौ", "हज़ार", "लाख", "करोड़"),
    "bn": ("শো", "হাজার", "লক্ষ", "কোটি"),
}

MONTHS = {
    "en": [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ],
    "hi": [
        "जनवरी",
        "फ़रवरी",
        "मार्च",
        "अप्रैल",
        "मई",
        "जून",
        "जुलाई",
        "अगस्त",
        "सितंबर",
        "अक्टूबर",
        "नवंबर",
        "दिसंबर",
    ],
    "bn": [
        "জানুয়ারি",
        "ফেব্রুয়ারি",
        "মার্চ",
        "এপ্রিল",
        "মে",
        "জুন",
        "জুলাই",
        "আগস্ট",
        "সেপ্টেম্বর",
        "অক্টোবর",
        "নভেম্বর",
        "ডিসেম্বর",
    ],
}

VOCABULARY = {
    "en": {
        "emi": "E M I",
        "rupee": "rupee",
        "rupees": "rupees",
        "paisa": "paisa",
        "paise": "paise",
        "and": "and",
        "point": "point",
        "percent": "percent",
        "minus": "minus",
        "month": "month",
        "months": "months",
        "C": "C",
        "L": "L",
    },
    "hi": {
        "emi": "ई एम आई",
        "rupee": "रुपया",
        "rupees": "रुपये",
        "paisa": "पैसा",
        "paise": "पैसे",
        "and": "और",
        "point": "दशमलव",
        "percent": "प्रतिशत",
        "minus": "ऋणात्मक",
        "month": "महीना",
        "months": "महीने",
        "C": "सी",
        "L": "एल",
    },
    "bn": {
        "emi": "ই এম আই",
        "rupee": "টাকা",
        "rupees": "টাকা",
        "paisa": "পয়সা",
        "paise": "পয়সা",
        "and": "এবং",
        "point": "দশমিক",
        "percent": "শতাংশ",
        "minus": "মাইনাস",
        "month": "মাস",
        "months": "মাস",
        "C": "সি",
        "L": "এল",
    },
}

EN_ORDINALS = {
    1: "first",
    2: "second",
    3: "third",
    4: "fourth",
    5: "fifth",
    6: "sixth",
    7: "seventh",
    8: "eighth",
    9: "ninth",
    10: "tenth",
    11: "eleventh",
    12: "twelfth",
    13: "thirteenth",
    14: "fourteenth",
    15: "fifteenth",
    16: "sixteenth",
    17: "seventeenth",
    18: "eighteenth",
    19: "nineteenth",
    20: "twentieth",
    30: "thirtieth",
}


def validate_language(language):
    if not isinstance(language, str):
        raise TypeError("Language must be a string.")

    if language not in SUPPORTED_LANGUAGES:
        raise ValueError("Unsupported language.")


def ascii_digits(value):
    return "".join(str(decimal(char)) if char.isdecimal() else char for char in value)


def small_number(number, language):
    if language == "hi":
        return HI_SMALL[number]

    if language == "bn":
        return BN_SMALL[number]

    if number < 20:
        return EN_SMALL[number]

    tens, remainder = divmod(number, 10)

    if remainder == 0:
        return EN_TENS[tens]

    return f"{EN_TENS[tens]}-{EN_SMALL[remainder]}"


def number_to_words(number, language="en"):
    validate_language(language)

    if isinstance(number, bool) or not isinstance(number, int):
        raise TypeError("Number must be an integer.")

    if abs(number) > MAX_NUMBER:
        raise ValueError("Number exceeds supported range.")

    if number < 0:
        return f"{VOCABULARY[language]['minus']} {number_to_words(-number, language)}"

    if number < 100:
        return small_number(number, language)

    groups = (
        (10_000_000, SCALES[language][3]),
        (100_000, SCALES[language][2]),
        (1_000, SCALES[language][1]),
        (100, SCALES[language][0]),
    )

    for scale, label in groups:
        if number >= scale:
            quotient, remainder = divmod(number, scale)
            prefix = number_to_words(quotient, language)

            if scale == 100 and language == "bn":
                result = f"{prefix}{label}"
            else:
                result = f"{prefix} {label}"

            if remainder:
                result += f" {number_to_words(remainder, language)}"

            return result

    return str(number)


def parse_number(value):
    value = ascii_digits(value)
    value = value.replace("−", "-")

    negative = value.startswith("-")

    if negative:
        value = value[1:]

    whole, _, fraction = value.partition(".")

    # Accept valid Indian and international digit grouping.
    valid_grouping = re.fullmatch(
        r"(?:\d+|\d{1,3}(?:,\d{3})+|"
        r"\d{1,2}(?:,\d{2})*,\d{3})",
        whole,
    )

    if not valid_grouping:
        raise ValueError("Invalid numeric grouping.")

    whole = whole.replace(",", "")

    if len(whole) > 9 or len(fraction) > 12:
        raise ValueError("Number exceeds supported range.")

    amount = int(whole)

    if amount > MAX_NUMBER:
        raise ValueError("Number exceeds supported range.")

    return amount, fraction, negative


def digit_words(value, language):
    value = ascii_digits(value)

    return " ".join(small_number(int(char), language) for char in value)


def normalize_currency(value, language):
    whole, fraction, negative = parse_number(value)

    if len(fraction) > 2:
        raise ValueError("Unsupported currency precision.")

    vocab = VOCABULARY[language]

    paise = int(fraction.ljust(2, "0")) if fraction else 0

    rupee_unit = vocab["rupee"] if whole == 1 else vocab["rupees"]

    result = f"{number_to_words(whole, language)} {rupee_unit}"

    if paise:
        paisa_unit = vocab["paisa"] if paise == 1 else vocab["paise"]

        result += f" {vocab['and']} {number_to_words(paise, language)} {paisa_unit}"

    if negative:
        result = f"{vocab['minus']} {result}"

    return result


def normalize_percentage(value, language):
    whole, fraction, negative = parse_number(value)

    vocab = VOCABULARY[language]

    result = number_to_words(whole, language)

    if fraction:
        result += f" {vocab['point']} {digit_words(fraction, language)}"

    if negative:
        result = f"{vocab['minus']} {result}"

    return f"{result} {vocab['percent']}"


def english_ordinal(day):
    if day in EN_ORDINALS:
        return EN_ORDINALS[day]

    tens, remainder = divmod(day, 10)

    return f"{EN_TENS[tens]}-{EN_ORDINALS[remainder]}"


def normalize_date(value, language):
    year, month, day = map(
        int,
        ascii_digits(value).split("-"),
    )

    # Reject impossible calendar dates.
    date(year, month, day)

    month_name = MONTHS[language][month - 1]

    if language == "en":
        day_words = english_ordinal(day)

        if 2010 <= year <= 2099:
            year_words = f"twenty {number_to_words(year % 100, language)}"
        else:
            year_words = number_to_words(year, language)

    else:
        day_words = number_to_words(day, language)
        year_words = number_to_words(year, language)

    return f"{day_words} {month_name} {year_words}"


NUMBER = r"\d+(?:,\d+)*(?:\.\d+)?"
SIGN = r"[-−]?"
START = r"(?<![\w₹.,+\-−])"
END = r"(?!\w|[.,]+\d)"

PATTERN = re.compile(
    rf"{START}(?P<date>\d{{4}}-\d{{2}}-\d{{2}}){END}"
    rf"|{START}(?P<money>{SIGN}"
    rf"(?:₹|(?i:INR|Rs\.?))\s*"
    rf"{SIGN}{NUMBER}){END}"
    rf"|{START}(?P<percent>{SIGN}{NUMBER}\s*%){END}"
    rf"|(?<!\w)(?P<identifier>[CL]\d{{4,12}})(?!\w)"
    rf"|(?<!\w)(?P<emi>(?i:EMI))(?!\w)"
    rf"|{START}(?P<tenure>\d+\s*"
    rf"(?:(?i:months?)|महीने|महीना|माह|মাস))(?!\w)"
)


def normalize_financial_text(text, language="en"):
    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    validate_language(language)

    def replace(match):
        original = match.group(0)

        try:
            if match.group("date"):
                return normalize_date(original, language)

            if match.group("money"):
                raw = re.sub(
                    r"₹|(?i:INR|Rs\.?)",
                    "",
                    original,
                ).strip()

                if raw.count("-") + raw.count("−") > 1:
                    return original

                return normalize_currency(raw, language)

            if match.group("percent"):
                raw = original.replace("%", "").strip()

                return normalize_percentage(raw, language)

            if match.group("identifier"):
                prefix = VOCABULARY[language][original[0]]
                digits = digit_words(original[1:], language)

                return f"{prefix} {digits}"

            if match.group("emi"):
                return VOCABULARY[language]["emi"]

            if match.group("tenure"):
                digits = re.match(r"\d+", original)

                if digits is None:
                    return original

                number = int(ascii_digits(digits.group(0)))

                unit = "month" if number == 1 else "months"

                return (
                    f"{number_to_words(number, language)} {VOCABULARY[language][unit]}"
                )

        except ValueError:
            # Preserve invalid or unsupported numbers.
            # Never round, truncate or invent financial values.
            return original

        return original

    return PATTERN.sub(replace, text)


def main():
    print("=" * 65)
    print("FINVOICE AI - FINANCIAL TEXT NORMALIZER V1.0")
    print("=" * 65)

    samples = {
        "en": (
            "Your EMI is ₹4,707.35. "
            "Interest rate is 12.5%. "
            "Payment is due on 2026-12-15. "
            "Customer ID C1001. Tenure: 24 months."
        ),
        "hi": (
            "आपकी EMI ₹4,707.35 है। "
            "ब्याज दर 12.5% है। "
            "भुगतान की तारीख 2026-12-15 है। "
            "ग्राहक आईडी C1001। अवधि 24 महीने।"
        ),
        "bn": (
            "আপনার EMI ₹4,707.35। "
            "সুদের হার 12.5%। "
            "পরিশোধের তারিখ 2026-12-15। "
            "গ্রাহক আইডি C1001। মেয়াদ 24 মাস।"
        ),
    }

    for language, text in samples.items():
        print(f"\nLANGUAGE: {language}")
        print(f"ORIGINAL: {text}")
        print(f"NORMALIZED: {normalize_financial_text(text, language)}")

    print("\nFINANCIAL NORMALIZATION DEMO COMPLETED")


if __name__ == "__main__":
    main()
