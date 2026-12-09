import re
import unicodedata
from decimal import Decimal, InvalidOperation

VERSION = "1.0"
UNIT_MULTIPLIERS = {
    "": Decimal(1),
    "k": Decimal(1000),
    "thousand": Decimal(1000),
    "lakh": Decimal(100000),
    "lakhs": Decimal(100000),
    "lac": Decimal(100000),
    "crore": Decimal(10000000),
    "crores": Decimal(10000000),
    "\u0939\u091c\u093e\u0930": Decimal(1000),
    "\u0932\u093e\u0916": Decimal(100000),
    "\u0915\u0930\u094b\u0921\u093c": Decimal(10000000),
    "\u09b9\u09be\u099c\u09be\u09b0": Decimal(1000),
    "\u09b2\u09be\u0996": Decimal(100000),
    "\u0995\u09cb\u099f\u09bf": Decimal(10000000),
}
MONTH_UNITS = {
    "",
    "month",
    "months",
    "\u092e\u0939\u0940\u0928\u0947",
    "\u092e\u0939\u0940\u0928\u093e",
    "\u09ae\u09be\u09b8",
}
YEAR_UNITS = {
    "year",
    "years",
    "\u0938\u093e\u0932",
    "\u0935\u0930\u094d\u0937",
    "\u09ac\u099b\u09b0",
}
NUMBER_PATTERN = (
    r"(?:[0-9]{1,2}(?:,[0-9]{2})+,[0-9]{3}|"
    r"[0-9]{1,3}(?:,[0-9]{3})+|"
    r"[0-9]+)"
    r"(?:\.[0-9]+)?"
)


class FinancialInputHandler:
    @staticmethod
    def normalize(value):
        if not isinstance(value, str):
            return ""
        if len(value) > 200:
            return ""
        text = unicodedata.normalize("NFKC", value).casefold()
        characters = []
        for char in text:
            if char.isdecimal():
                characters.append(str(unicodedata.decimal(char)))
            else:
                characters.append(char)
        return " ".join("".join(characters).split())

    @staticmethod
    def result(field, valid, value=None, reason=""):
        return {
            "version": VERSION,
            "field": field,
            "valid": valid,
            "value": value,
            "reason": reason,
            "can_execute_financial_action": False,
        }

    @staticmethod
    def to_decimal(text):
        try:
            value = Decimal(text.replace(",", ""))
        except InvalidOperation:
            return None
        if not value.is_finite():
            return None
        return value

    def parse_amount(self, text):
        field = "principal"
        text = self.normalize(text)
        text = re.sub(
            r"^(?:inr|rs\.?|\u20b9)\s*",
            "",
            text,
        )
        match = re.fullmatch(
            rf"({NUMBER_PATTERN})\s*(.*)",
            text,
        )
        if not match:
            return self.result(field, False, reason="invalid_amount")
        number, unit = match.groups()
        unit = unit.strip()
        if unit not in UNIT_MULTIPLIERS:
            return self.result(field, False, reason="unsupported_unit")
        value = self.to_decimal(number)
        if value is None:
            return self.result(field, False, reason="invalid_number")
        value *= UNIT_MULTIPLIERS[unit]
        if not Decimal(1000) <= value <= Decimal(100000000):
            return self.result(field, False, reason="amount_out_of_range")
        if value != value.quantize(Decimal("0.01")):
            return self.result(field, False, reason="invalid_precision")
        return self.result(field, True, float(value), "accepted")

    def parse_interest(self, text):
        field = "annual_interest"
        text = self.normalize(text)
        match = re.fullmatch(
            r"([0-9]+(?:\.[0-9]+)?)"
            r"\s*(?:%|percent|"
            r"\u092a\u094d\u0930\u0924\u093f\u0936\u0924|"
            r"\u09b6\u09a4\u09be\u0982\u09b6)?",
            text,
        )
        if not match:
            return self.result(field, False, reason="invalid_interest")
        value = self.to_decimal(match.group(1))
        if value is None or not 0 <= value <= 60:
            return self.result(field, False, reason="interest_out_of_range")
        return self.result(field, True, float(value), "accepted")

    def parse_tenure(self, text):
        field = "tenure_months"
        text = self.normalize(text)
        match = re.fullmatch(
            r"([0-9]+(?:\.[0-9]+)?)\s*(.*)",
            text,
        )
        if not match:
            return self.result(field, False, reason="invalid_tenure")
        number, unit = match.groups()
        unit = unit.strip()
        value = self.to_decimal(number)
        if value is None:
            return self.result(field, False, reason="invalid_number")
        if unit in YEAR_UNITS:
            value *= 12
        elif unit not in MONTH_UNITS:
            return self.result(field, False, reason="unsupported_unit")
        if value != value.to_integral_value():
            return self.result(field, False, reason="fractional_months")
        if not 1 <= value <= 360:
            return self.result(field, False, reason="tenure_out_of_range")
        return self.result(field, True, int(value), "accepted")

    def parse(self, field, text):
        if field == "principal":
            return self.parse_amount(text)
        if field == "annual_interest":
            return self.parse_interest(text)
        if field == "tenure_months":
            return self.parse_tenure(text)
        return self.result(None, False, reason="unsupported_field")
