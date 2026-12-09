import re
import unicodedata

VERSION = "1.0"
PATTERNS = {
    "en": (
        (
            r"\b(?:register|file|raise|submit|make|lodge)"
            r"\s+(?:a\s+|my\s+|the\s+)?complaint\b"
        ),
        r"\bi want to complain\b",
        r"\bi have a complaint\b",
    ),
    "hi": (
        r"शिकायत\s+(?:दर्ज|करना|करनी|करें)",
        r"शिकायत\s+है",
        r"\bshikayat\s+(?:darj|karna|karni)\b",
    ),
    "bn": (
        r"অভিযোগ\s+(?:জানাতে|করতে|দায়ের|নথিভুক্ত)",
        r"আমার\s+একটি\s+অভিযোগ",
        r"\bobhijog\s+(?:korte|janate)\b",
    ),
}
NEGATIVE_PATTERNS = (
    r"\b(?:do not|don't|not want to|never)\b",
    r"नहीं",
    r"नही",
    r"मत\s+",
    r"চাই\s+না",
    r"করব\s+না",
    r"করতে\s+না",
)


class ComplaintRecognizer:
    @staticmethod
    def normalize(text):
        if not isinstance(text, str):
            return ""
        text = unicodedata.normalize("NFKC", text)
        return " ".join(text.casefold().split())

    def recognize(self, text, language=None):
        normalized = self.normalize(text)
        result = {
            "version": VERSION,
            "recognized": False,
            "intent": None,
            "language": language,
            "source": "complaint_rule",
            "requires_verification": False,
            "requires_confirmation": False,
            "can_modify_database": False,
        }
        if not normalized or len(normalized) > 1000:
            return result
        if any(re.search(pattern, normalized) for pattern in NEGATIVE_PATTERNS):
            return result
        languages = [language] if language in PATTERNS else list(PATTERNS)
        for lang in languages:
            for pattern in PATTERNS[lang]:
                if re.search(pattern, normalized):
                    result.update(
                        {
                            "recognized": True,
                            "intent": "complaint",
                            "language": lang,
                            "requires_verification": True,
                            "requires_confirmation": True,
                        }
                    )
                    return result
        return result
