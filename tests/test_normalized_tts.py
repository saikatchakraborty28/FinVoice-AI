import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from financial_text_normalizer import normalize_financial_text
from normalized_tts import (
    PUBLIC_DEMO_SAMPLES,
    NormalizedTextToSpeech,
)
from text_to_speech import TextToSpeech


def write_test_audio(_text, _language, path):
    sample_rate = 16000

    time_axis = np.arange(sample_rate) / sample_rate

    samples = (0.1 * np.sin(2 * np.pi * 440 * time_axis)).astype(np.float32)

    sf.write(
        str(path),
        samples,
        sample_rate,
        format="WAV",
    )

    return path


@pytest.mark.parametrize("language", ["en", "hi", "bn"])
def test_public_neural_normalization(language, tmp_path):
    original = PUBLIC_DEMO_SAMPLES[language]
    tts = NormalizedTextToSpeech(allow_online=True, public_texts=[original])

    with patch.object(
        TextToSpeech, "synthesize_neural", side_effect=write_test_audio
    ) as neural:
        result = tts.synthesize(original, language, tmp_path)

    assert result["status"] == "success"
    assert result["engine"] == "edge-neural"
    assert result["fallback_used"] is False
    neural.assert_called_once()
    assert neural.call_args.args[:2] == (
        normalize_financial_text(original, language),
        language,
    )


@pytest.mark.parametrize("language", ["en", "hi", "bn"])
def test_private_response_stays_text_only(language, tmp_path):
    tts = NormalizedTextToSpeech(
        allow_online=True, public_texts=PUBLIC_DEMO_SAMPLES.values()
    )
    original = f"C1001. {PUBLIC_DEMO_SAMPLES[language]}"

    with patch.object(TextToSpeech, "synthesize_neural") as neural:
        result = tts.synthesize(original, language, tmp_path)

    assert result["status"] == "text_fallback"
    assert result["reason"] == "private_or_unapproved_text"
    assert result["engine"] is None
    neural.assert_not_called()
    assert not list(tmp_path.iterdir())
    assert not hasattr(TextToSpeech, "synthesize_offline")


def test_normalization_cannot_bypass_allowlist(tmp_path):
    tts = NormalizedTextToSpeech(allow_online=True, public_texts=["E M I"])

    with patch.object(TextToSpeech, "synthesize_neural") as neural:
        result = tts.synthesize("EMI", "en", tmp_path)

    assert result["status"] == "text_fallback"
    assert result["engine"] is None
    neural.assert_not_called()


def test_online_disabled(tmp_path):
    original = PUBLIC_DEMO_SAMPLES["en"]
    tts = NormalizedTextToSpeech(allow_online=False, public_texts=[original])

    with patch.object(TextToSpeech, "synthesize_neural") as neural:
        result = tts.synthesize(original, "en", tmp_path)

    assert result["status"] == "text_fallback"
    assert result["reason"] == "online_speech_disabled"
    assert result["engine"] is None
    neural.assert_not_called()


def test_neural_failure_uses_text_fallback(tmp_path):
    original = PUBLIC_DEMO_SAMPLES["en"]
    tts = NormalizedTextToSpeech(allow_online=True, public_texts=[original])

    with patch.object(
        TextToSpeech, "synthesize_neural", side_effect=TimeoutError("Simulated timeout")
    ) as neural:
        result = tts.synthesize(original, "en", tmp_path)

    assert result["status"] == "text_fallback"
    assert result["reason"] == "speech_synthesis_failed"
    assert result["engine"] is None
    assert result["fallback_used"] is True
    neural.assert_called_once()
    assert not list(tmp_path.iterdir())


def test_invalid_neural_audio_uses_text_fallback(tmp_path):
    original = PUBLIC_DEMO_SAMPLES["en"]
    tts = NormalizedTextToSpeech(allow_online=True, public_texts=[original])

    def corrupt_audio(_text, _language, path):
        path.write_bytes(b"invalid audio")

    with patch.object(TextToSpeech, "synthesize_neural", side_effect=corrupt_audio):
        result = tts.synthesize(original, "en", tmp_path)

    assert result["status"] == "text_fallback"
    assert result["engine"] is None
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("text", "language"),
    [("", "en"), (None, "en"), ("EMI", "fr")],
)
def test_invalid_input_does_not_generate_audio(text, language, tmp_path):
    tts = NormalizedTextToSpeech()

    with patch.object(TextToSpeech, "synthesize_neural") as neural:
        result = tts.synthesize(text, language, tmp_path)

    assert result["status"] == "rejected"
    neural.assert_not_called()


def test_temporary_audio_cleanup(tmp_path):
    original = "Example EMI is ₹500.25."
    tts = NormalizedTextToSpeech(allow_online=True, public_texts=[original])

    with (
        patch("text_to_speech.RUNTIME_DIR", tmp_path),
        patch.object(
            TextToSpeech, "synthesize_neural", side_effect=write_test_audio
        ) as neural,
        patch.object(TextToSpeech, "play", side_effect=[True, False]),
    ):
        result = tts.speak(original, "en")
        audio_path = Path(neural.call_args.args[2])
        assert result["status"] == "success"
        assert result["engine"] == "edge-neural"
        assert not audio_path.exists()

        result = tts.speak(original, "en")
        assert result["status"] == "text_fallback"
        assert result["reason"] == "playback_failed"
        assert result["engine"] is None
        assert result["played"] is False
        assert not Path(neural.call_args.args[2]).exists()
