import asyncio
import tempfile
from pathlib import Path
from uuid import uuid4

import edge_tts
import numpy as np
import sounddevice as sd
import soundfile as sf
from aiohttp import ClientError
from edge_tts.exceptions import EdgeTTSException

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = ROOT / "audio" / "tts_runtime"
MAX_TEXT_LENGTH = 600
NEURAL_TIMEOUT = 20
VOICES = {
    "en": "en-IN-NeerjaNeural",
    "hi": "hi-IN-SwaraNeural",
    "bn": "bn-IN-TanishaaNeural",
}


class TextToSpeech:
    def __init__(self, allow_online=False, public_texts=()):
        self.allow_online = allow_online is True
        self.public_texts = frozenset(public_texts)

    @staticmethod
    def validate_text(text, language):
        if not isinstance(text, str):
            return False
        if not isinstance(language, str) or language not in VOICES:
            return False
        return bool(text.strip()) and len(text) <= MAX_TEXT_LENGTH

    @staticmethod
    def decode_audio(path):
        samples, rate = sf.read(
            str(path),
            dtype="float32",
            always_2d=True,
        )
        if samples.size == 0 or rate <= 0 or not np.isfinite(samples).all():
            raise ValueError("Invalid audio data")
        peak = float(np.max(np.abs(samples)))
        if peak <= 0:
            raise ValueError("Silent audio")
        return samples, rate

    async def save_neural(
        self,
        text,
        language,
        path,
    ):
        communicator = edge_tts.Communicate(
            text,
            VOICES[language],
            rate="-5%",
        )
        await asyncio.wait_for(
            communicator.save(str(path)),
            timeout=NEURAL_TIMEOUT,
        )

    def synthesize_neural(
        self,
        text,
        language,
        path,
    ):
        asyncio.run(
            self.save_neural(
                text,
                language,
                path,
            )
        )

    def audio_result(
        self,
        path,
        language,
        engine,
        fallback,
    ):
        samples, rate = self.decode_audio(path)
        return {
            "status": "success",
            "language": language,
            "engine": engine,
            "fallback_used": fallback,
            "path": str(path),
            "duration_seconds": round(
                len(samples) / rate,
                3,
            ),
            "sample_rate": rate,
        }

    def synthesize(
        self,
        text,
        language,
        directory,
    ):
        if not self.validate_text(text, language):
            return {
                "status": "rejected",
                "reason": "invalid_text_or_language",
                "engine": None,
                "fallback_used": False,
            }
        text = text.strip()
        if not self.allow_online:
            return self.text_fallback(language, "online_speech_disabled")
        if text not in self.public_texts:
            return self.text_fallback(language, "private_or_unapproved_text")

        path = Path(directory) / f"{uuid4().hex}.mp3"
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.synthesize_neural(text, language, path)
            return self.audio_result(path, language, "edge-neural", False)
        except (
            ClientError,
            EdgeTTSException,
            OSError,
            RuntimeError,
            ValueError,
            sf.SoundFileError,
        ):
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return self.text_fallback(language, "speech_synthesis_failed")

    @staticmethod
    def text_fallback(language, reason):
        return {
            "status": "text_fallback",
            "reason": reason,
            "language": language,
            "engine": None,
            "fallback_used": True,
        }

    def play(self, path):
        try:
            samples, rate = self.decode_audio(path)
            sd.play(
                samples,
                samplerate=rate,
            )
            sd.wait()
            return True
        except (
            OSError,
            RuntimeError,
            ValueError,
            sf.SoundFileError,
            sd.PortAudioError,
        ):
            return False

    def speak(self, text, language):
        try:
            RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=RUNTIME_DIR) as directory:
                result = self.synthesize(text, language, directory)
                if result["status"] != "success":
                    return {**result, "played": False}
                played = self.play(result.pop("path"))
                if not played:
                    return {
                        **self.text_fallback(language, "playback_failed"),
                        "played": False,
                    }
                return {**result, "played": True}
        except OSError:
            return {
                **self.text_fallback(language, "audio_storage_unavailable"),
                "played": False,
            }
