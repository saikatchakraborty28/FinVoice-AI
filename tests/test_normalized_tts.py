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

    expected = normalize_financial_text(
        original,
        language,
    )

    tts = NormalizedTextToSpeech(
        allow_online=True,
        public_texts=[original],
    )

    with (
        patch.object(
            TextToSpeech,
            "synthesize_neural",
            side_effect=write_test_audio,
        ) as neural,
        patch.object(
            TextToSpeech,
            "synthesize_offline",
            side_effect=write_test_audio,
        ) as offline,
    ):
        result = tts.synthesize(
            original,
            language,
            tmp_path,
        )

    assert result["status"] == "success"
    assert result["engine"] == "edge-neural"

    neural.assert_called_once()
    offline.assert_not_called()

    assert neural.call_args.args[:2] == (
        expected,
        language,
    )


@pytest.mark.parametrize("language", ["en", "hi", "bn"])
def test_private_response_local_normalization(language, tmp_path):
    original = f"C1001. {PUBLIC_DEMO_SAMPLES[language]}"

    expected = normalize_financial_text(
        original,
        language,
    )

    tts = NormalizedTextToSpeech(
        allow_online=True,
        public_texts=PUBLIC_DEMO_SAMPLES.values(),
    )

    with (
        patch.object(
            TextToSpeech,
            "synthesize_neural",
        ) as neural,
        patch.object(
            TextToSpeech,
            "synthesize_offline",
            side_effect=write_test_audio,
        ) as offline,
    ):
        result = tts.synthesize(
            original,
            language,
            tmp_path,
        )

    assert result["status"] == "success"
    assert result["engine"] == "espeak-ng"

    neural.assert_not_called()
    offline.assert_called_once()

    assert offline.call_args.args[:2] == (
        expected,
        language,
    )


def test_normalization_cannot_bypass_allowlist(tmp_path):
    tts = NormalizedTextToSpeech(
        allow_online=True,
        public_texts=["E M I"],
    )

    with (
        patch.object(
            TextToSpeech,
            "synthesize_neural",
        ) as neural,
        patch.object(
            TextToSpeech,
            "synthesize_offline",
            side_effect=write_test_audio,
        ) as offline,
    ):
        result = tts.synthesize(
            "EMI",
            "en",
            tmp_path,
        )

    assert result["engine"] == "espeak-ng"

    neural.assert_not_called()
    offline.assert_called_once()

    assert offline.call_args.args[0] == "E M I"


def test_online_disabled(tmp_path):
    original = PUBLIC_DEMO_SAMPLES["en"]

    tts = NormalizedTextToSpeech(
        allow_online=False,
        public_texts=[original],
    )

    with (
        patch.object(
            TextToSpeech,
            "synthesize_neural",
        ) as neural,
        patch.object(
            TextToSpeech,
            "synthesize_offline",
            side_effect=write_test_audio,
        ),
    ):
        result = tts.synthesize(
            original,
            "en",
            tmp_path,
        )

    assert result["engine"] == "espeak-ng"

    neural.assert_not_called()


def test_neural_failure_uses_normalized_offline(tmp_path):
    original = PUBLIC_DEMO_SAMPLES["en"]

    tts = NormalizedTextToSpeech(
        allow_online=True,
        public_texts=[original],
    )

    with (
        patch.object(
            TextToSpeech,
            "synthesize_neural",
            side_effect=TimeoutError("Simulated timeout"),
        ) as neural,
        patch.object(
            TextToSpeech,
            "synthesize_offline",
            side_effect=write_test_audio,
        ) as offline,
    ):
        result = tts.synthesize(
            original,
            "en",
            tmp_path,
        )

    assert result["status"] == "success"
    assert result["engine"] == "espeak-ng"
    assert result["fallback_used"] is True

    neural.assert_called_once()
    offline.assert_called_once()

    assert neural.call_args.args[0] == (offline.call_args.args[0])


def test_both_backends_unavailable(tmp_path):
    original = PUBLIC_DEMO_SAMPLES["en"]

    tts = NormalizedTextToSpeech(
        allow_online=True,
        public_texts=[original],
    )

    with (
        patch.object(
            TextToSpeech,
            "synthesize_neural",
            side_effect=TimeoutError("Simulated timeout"),
        ),
        patch.object(
            TextToSpeech,
            "synthesize_offline",
            side_effect=OSError("Offline engine unavailable"),
        ),
    ):
        result = tts.synthesize(
            original,
            "en",
            tmp_path,
        )

    assert result["status"] != "success"


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("", "en"),
        (None, "en"),
        ("EMI", "fr"),
    ],
)
def test_invalid_input_does_not_generate_audio(
    text,
    language,
    tmp_path,
):
    tts = NormalizedTextToSpeech()

    with (
        patch.object(
            TextToSpeech,
            "synthesize_neural",
        ) as neural,
        patch.object(
            TextToSpeech,
            "synthesize_offline",
        ) as offline,
    ):
        result = tts.synthesize(
            text,
            language,
            tmp_path,
        )

    assert result["status"] != "success"

    neural.assert_not_called()
    offline.assert_not_called()


def test_temporary_audio_cleanup():
    tts = NormalizedTextToSpeech(
        allow_online=False,
    )

    with (
        patch.object(
            TextToSpeech,
            "synthesize_offline",
            side_effect=write_test_audio,
        ) as offline,
        patch.object(
            TextToSpeech,
            "play",
            return_value=True,
        ),
    ):
        result = tts.speak(
            "Example EMI is ₹500.25.",
            "en",
        )

        audio_path = Path(offline.call_args.args[2])

    assert result["status"] == "success"
    assert not audio_path.exists()
