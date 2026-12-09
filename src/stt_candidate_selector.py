import unicodedata
from difflib import SequenceMatcher

VERSION = "1.0"


# =========================================================
# 1. TEXT NORMALIZATION
# =========================================================


def normalize_text(text):

    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFKC", text).casefold()

    text = "".join(
        " " if unicodedata.category(char).startswith("P") else char for char in text
    )

    return " ".join(text.split())


# =========================================================
# 2. CANDIDATE VALIDATION
# =========================================================


def is_safe_candidate(candidate):

    return (
        isinstance(candidate, dict)
        and candidate.get("accepted") is True
        and candidate.get("safety", {}).get("passed") is True
        and bool(normalize_text(candidate.get("text")))
    )


# =========================================================
# 3. TRANSCRIPTION AGREEMENT
# =========================================================


def calculate_agreement(text_a, text_b):

    normalized_a = normalize_text(text_a)

    normalized_b = normalize_text(text_b)

    if not normalized_a or not normalized_b:
        return {
            "exact_agreement": False,
            "word_similarity": 0.0,
            "character_similarity": 0.0,
        }

    return {
        "exact_agreement": (normalized_a == normalized_b),
        "word_similarity": round(
            SequenceMatcher(
                None,
                normalized_a.split(),
                normalized_b.split(),
                autojunk=False,
            ).ratio(),
            4,
        ),
        "character_similarity": round(
            SequenceMatcher(
                None,
                normalized_a,
                normalized_b,
                autojunk=False,
            ).ratio(),
            4,
        ),
    }


# =========================================================
# 4. SAFE CANDIDATE SELECTION
# =========================================================


def select_candidate(candidate_a, candidate_b):

    safe_a = is_safe_candidate(candidate_a)

    safe_b = is_safe_candidate(candidate_b)

    text_a = candidate_a.get("text", "")

    text_b = candidate_b.get("text", "")

    agreement = calculate_agreement(
        text_a,
        text_b,
    )

    selected = None

    suggestion = None

    if safe_a and safe_b:
        if agreement["exact_agreement"]:
            selected = candidate_a

            reason = "safe_candidate_agreement"

        else:
            reason = "transcription_disagreement"

    elif safe_a:
        suggestion = candidate_a

        reason = "secondary_candidate_rejected"

    elif safe_b:
        suggestion = candidate_b

        reason = "primary_candidate_rejected"

    else:
        reason = "all_candidates_rejected"

    accepted = selected is not None

    return {
        "selector_version": VERSION,
        "accepted": accepted,
        "reason": reason,
        "selected_candidate": selected,
        "unconfirmed_suggestion": suggestion,
        "candidate_a_safe": safe_a,
        "candidate_b_safe": safe_b,
        "agreement": agreement,
        "next_action": ("classify_intent" if accepted else "request_clarification"),
    }
