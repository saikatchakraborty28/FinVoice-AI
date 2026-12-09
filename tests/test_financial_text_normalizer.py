import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from financial_text_normalizer import (
    BN_SMALL,
    HI_SMALL,
    normalize_financial_text,
    number_to_words,
)


@pytest.mark.parametrize(
    ("number", "language", "expected"),
    [
        (0, "en", "zero"),
        (1, "en", "one"),
        (25, "en", "twenty-five"),
        (100, "en", "one hundred"),
        (150000, "en", "one lakh fifty thousand"),
        (10000000, "en", "one crore"),
        (25, "hi", "पच्चीस"),
        (1500, "hi", "एक हज़ार पाँच सौ"),
        (100000, "hi", "एक लाख"),
        (25, "bn", "পঁচিশ"),
        (1500, "bn", "এক হাজার পাঁচশো"),
        (100000, "bn", "এক লক্ষ"),
    ],
)
def test_number_conversion(number, language, expected):
    assert number_to_words(number, language) == expected


@pytest.mark.parametrize(
    ("text", "language", "expected"),
    [
        (
            "₹500.25",
            "en",
            "five hundred rupees and twenty-five paise",
        ),
        (
            "₹1,50,000",
            "en",
            "one lakh fifty thousand rupees",
        ),
        (
            "₹150,000",
            "en",
            "one lakh fifty thousand rupees",
        ),
        (
            "₹1.01",
            "en",
            "one rupee and one paisa",
        ),
        (
            "₹0",
            "en",
            "zero rupees",
        ),
        (
            "₹500.00",
            "en",
            "five hundred rupees",
        ),
        (
            "-₹500",
            "en",
            "minus five hundred rupees",
        ),
        (
            "INR 1000",
            "en",
            "one thousand rupees",
        ),
        (
            "Rs. 250",
            "en",
            "two hundred fifty rupees",
        ),
        (
            "₹500.25",
            "hi",
            "पाँच सौ रुपये और पच्चीस पैसे",
        ),
        (
            "₹500.25",
            "bn",
            "পাঁচশো টাকা এবং পঁচিশ পয়সা",
        ),
        (
            "₹५००",
            "hi",
            "पाँच सौ रुपये",
        ),
        (
            "₹৫০০",
            "bn",
            "পাঁচশো টাকা",
        ),
        (
            "12.5%",
            "en",
            "twelve point five percent",
        ),
        (
            "12.5%",
            "hi",
            "बारह दशमलव पाँच प्रतिशत",
        ),
        (
            "12.5%",
            "bn",
            "বারো দশমিক পাঁচ শতাংশ",
        ),
        (
            "12.05%",
            "en",
            "twelve point zero five percent",
        ),
        (
            "0%",
            "en",
            "zero percent",
        ),
        (
            "EMI",
            "en",
            "E M I",
        ),
        (
            "EMI",
            "hi",
            "ई एम आई",
        ),
        (
            "EMI",
            "bn",
            "ই এম আই",
        ),
        (
            "C1001",
            "en",
            "C one zero zero one",
        ),
        (
            "C1001",
            "hi",
            "सी एक शून्य शून्य एक",
        ),
        (
            "C1001",
            "bn",
            "সি এক শূন্য শূন্য এক",
        ),
        (
            "L1002",
            "en",
            "L one zero zero two",
        ),
        (
            "2026-12-15",
            "en",
            "fifteenth December twenty twenty-six",
        ),
        (
            "2026-12-15",
            "hi",
            "पंद्रह दिसंबर दो हज़ार छब्बीस",
        ),
        (
            "2026-12-15",
            "bn",
            "পনেরো ডিসেম্বর দুই হাজার ছাব্বিশ",
        ),
        (
            "2026-12-21",
            "en",
            "twenty-first December twenty twenty-six",
        ),
        (
            "24 months",
            "en",
            "twenty-four months",
        ),
        (
            "24 महीने",
            "hi",
            "चौबीस महीने",
        ),
        (
            "24 মাস",
            "bn",
            "চব্বিশ মাস",
        ),
        (
            "1 month",
            "en",
            "one month",
        ),
    ],
)
def test_financial_normalization(text, language, expected):
    result = normalize_financial_text(text, language)

    assert result == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Hello, how can I help you?",
        "PREMIUM",
        "EMI_status",
        "₹1,2,3",
        "₹1.234",
        "₹1000000000",
        "2026-02-30",
        "₹",
        "25",
    ],
)
def test_preserve_unsupported_text(text):
    assert normalize_financial_text(text, "en") == text


@pytest.mark.parametrize("language", ["en", "hi", "bn"])
def test_idempotence(language):
    text = "EMI ₹1500.25, 12.5%, C1001."

    first = normalize_financial_text(text, language)
    second = normalize_financial_text(first, language)

    assert first == second


@pytest.mark.parametrize("value", [None, 123, True, []])
def test_invalid_text_type(value):
    with pytest.raises(TypeError):
        normalize_financial_text(value, "en")


def test_invalid_language():
    with pytest.raises(ValueError):
        normalize_financial_text("EMI", "fr")


def test_invalid_language_type():
    with pytest.raises(TypeError):
        normalize_financial_text("EMI", None)


def test_invalid_number_type():
    with pytest.raises(TypeError):
        number_to_words(True)


def test_number_overflow():
    with pytest.raises(ValueError):
        number_to_words(1000000000)


def test_language_dictionary_integrity():
    assert len(HI_SMALL) == 100
    assert len(BN_SMALL) == 100


def test_multiple_financial_values():
    text = "Your EMI is ₹500.25 and interest rate is 12.5%."

    expected = (
        "Your E M I is five hundred rupees "
        "and twenty-five paise and interest rate "
        "is twelve point five percent."
    )

    assert normalize_financial_text(text, "en") == expected
