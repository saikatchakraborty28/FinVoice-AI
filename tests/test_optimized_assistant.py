import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from optimized_assistant import (
    MAX_AUDIO_BYTES,
    CachedPublicSpeech,
    allows_public_cache,
)

PUBLIC_TEXTS = {
    "en": {"Welcome to FinVoice AI."},
    "hi": {"फिनवॉइस एआई में आपका स्वागत है।"},
    "bn": {"ফিনভয়েস এআইতে আপনাকে স্বাগত।"},
}


def make_cache(tmp_path):
    calls = {
        "synthesis": 0,
        "playback": 0,
    }

    def synthesize(text, voice, path):
        calls["synthesis"] += 1
        path.write_bytes(b"synthetic-demo-audio")

    def play(path):
        calls["playback"] += 1
        assert path.exists()

    cache = CachedPublicSpeech(
        cache_directory=tmp_path,
        approved_texts=PUBLIC_TEXTS,
        synthesizer=synthesize,
        player=play,
    )

    return cache, calls


def safe_business_result():
    return {
        "language": "en",
        "response": "Welcome to FinVoice AI.",
        "status": "generated",
        "next_action": "continue_session",
        "authorized": False,
        "database_modified": False,
        "can_execute_financial_action": False,
    }


def test_first_request_generates_audio(tmp_path):
    cache, calls = make_cache(tmp_path)

    result = cache.speak(
        "Welcome to FinVoice AI.",
        "en",
    )

    assert result["status"] == "success"
    assert result["cache_hit"] is False

    assert calls["synthesis"] == 1
    assert calls["playback"] == 1


def test_second_request_uses_cache(tmp_path):
    cache, calls = make_cache(tmp_path)

    cache.speak(
        "Welcome to FinVoice AI.",
        "en",
    )

    result = cache.speak(
        "Welcome to FinVoice AI.",
        "en",
    )

    assert result["status"] == "success"
    assert result["cache_hit"] is True
    assert result["synthesis_seconds"] == 0.0

    assert calls["synthesis"] == 1
    assert calls["playback"] == 2


@pytest.mark.parametrize(
    "language",
    ["en", "hi", "bn"],
)
def test_multilingual_cache(tmp_path, language):
    cache, calls = make_cache(tmp_path)

    text = next(iter(PUBLIC_TEXTS[language]))

    result = cache.speak(text, language)

    assert result["status"] == "success"
    assert result["engine"] == "edge-neural"

    assert calls["synthesis"] == 1


def test_private_text_never_cached(tmp_path):
    cache, calls = make_cache(tmp_path)

    result = cache.speak(
        "Customer C1001 outstanding balance is confidential.",
        "en",
    )

    assert result["status"] == "text_fallback"
    assert calls["synthesis"] == 0
    assert calls["playback"] == 0

    assert list(tmp_path.glob("*.mp3")) == []


def test_network_failure_fallback(tmp_path):
    cache, _ = make_cache(tmp_path)

    def failed_synthesis(text, voice, path):
        raise TimeoutError("Network unavailable")

    cache.synthesizer = failed_synthesis

    result = cache.speak(
        "Welcome to FinVoice AI.",
        "en",
    )

    assert result["status"] == "text_fallback"
    assert result["fallback_used"] is True

    assert result["reason"] == ("speech_synthesis_failed")

    assert list(tmp_path.glob("*.mp3")) == []


def test_playback_failure_fallback(tmp_path):
    cache, _ = make_cache(tmp_path)

    def failed_playback(path):
        raise OSError("Audio device unavailable")

    cache.player = failed_playback

    result = cache.speak(
        "Welcome to FinVoice AI.",
        "en",
    )

    assert result["status"] == "text_fallback"

    assert result["reason"] == ("audio_playback_failed")


def test_oversized_audio_rejected(tmp_path):
    cache, calls = make_cache(tmp_path)

    def oversized_synthesis(text, voice, path):
        path.write_bytes(b"x" * (MAX_AUDIO_BYTES + 1))

    cache.synthesizer = oversized_synthesis

    result = cache.speak(
        "Welcome to FinVoice AI.",
        "en",
    )

    assert result["status"] == "text_fallback"

    assert calls["playback"] == 0

    assert list(tmp_path.glob("*.mp3")) == []


def test_safe_public_response_authorized():
    result = safe_business_result()

    assert (
        allows_public_cache(
            result,
            PUBLIC_TEXTS,
        )
        is True
    )


@pytest.mark.parametrize(
    "field",
    [
        "authorized",
        "database_modified",
        "can_execute_financial_action",
    ],
)
def test_unsafe_metadata_blocks_cache(field):
    result = safe_business_result()

    result[field] = True

    assert (
        allows_public_cache(
            result,
            PUBLIC_TEXTS,
        )
        is False
    )


def test_missing_metadata_blocks_cache():
    result = safe_business_result()

    del result["authorized"]

    assert (
        allows_public_cache(
            result,
            PUBLIC_TEXTS,
        )
        is False
    )


def test_confirmation_preserved():
    result = safe_business_result()

    result["next_action"] = "request_confirmation"

    assert (
        allows_public_cache(
            result,
            PUBLIC_TEXTS,
        )
        is True
    )

    assert result["next_action"] == ("request_confirmation")


def test_modified_public_text_rejected():
    result = safe_business_result()

    result["response"] += " Customer balance is confidential."

    assert (
        allows_public_cache(
            result,
            PUBLIC_TEXTS,
        )
        is False
    )


def test_unsupported_language_rejected(tmp_path):
    cache, calls = make_cache(tmp_path)

    result = cache.speak(
        "Welcome to FinVoice AI.",
        "fr",
    )

    assert result["status"] == "text_fallback"

    assert calls["synthesis"] == 0


def test_cache_reused_across_instances(tmp_path):
    first, first_calls = make_cache(tmp_path)

    first.speak(
        "Welcome to FinVoice AI.",
        "en",
    )

    second, second_calls = make_cache(tmp_path)

    result = second.speak(
        "Welcome to FinVoice AI.",
        "en",
    )

    assert first_calls["synthesis"] == 1
    assert second_calls["synthesis"] == 0

    assert result["cache_hit"] is True
