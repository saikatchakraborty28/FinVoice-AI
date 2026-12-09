import asyncio
import tempfile
from pathlib import Path
from subprocess import SubprocessError
from uuid import uuid4

import edge_tts
import numpy as np
import sounddevice as sd
import soundfile as sf
from aiohttp import ClientError
from edge_tts.exceptions import EdgeTTSException

from check_tts_environment import find_espeak, run_engine

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = ROOT / "audio" / "tts_runtime"
MAX_TEXT_LENGTH = 600
NEURAL_TIMEOUT = 20
VOICES = {
    "en": "en-IN-NeerjaNeural",
    "hi": "hi-IN-SwaraNeural",
    "bn": "bn-IN-TanishaaNeural",
}
OFFLINE_SPEED = {
    "en": 150,
    "hi": 140,
    "bn": 140,
}


class TextToSpeech:
    def __init__(self, allow_online=False, public_texts=()):
        self.allow_online = allow_online is True
        self.public_texts = frozenset(public_texts)

    @staticmethod
    def validate_text(text, language):
        if not isinstance(text, str):
            return False
        if language not in VOICES:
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

    @staticmethod
    def synthesize_offline(
        text,
        language,
        path,
    ):
        executable = find_espeak()
        input_path = path.with_suffix(".txt")
        try:
            input_path.write_text(
                text,
                encoding="utf-8",
            )
            run_engine(
                executable,
                [
                    "-v",
                    language,
                    "-s",
                    str(OFFLINE_SPEED[language]),
                    "-b",
                    "1",
                    "-f",
                    str(input_path),
                    "-w",
                    str(path),
                ],
            )
        finally:
            input_path.unlink(missing_ok=True)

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
        directory = Path(directory)
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )
        attempted_neural = self.allow_online and text in self.public_texts
        if attempted_neural:
            path = directory / f"{uuid4().hex}.mp3"
            try:
                self.synthesize_neural(
                    text,
                    language,
                    path,
                )
                return self.audio_result(
                    path,
                    language,
                    "edge-neural",
                    False,
                )
            except (
                ClientError,
                EdgeTTSException,
                OSError,
                RuntimeError,
                ValueError,
                sf.SoundFileError,
            ):
                path.unlink(missing_ok=True)
        path = directory / f"{uuid4().hex}.wav"
        try:
            self.synthesize_offline(
                text,
                language,
                path,
            )
            return self.audio_result(
                path,
                language,
                "espeak-ng",
                attempted_neural,
            )
        except (
            SubprocessError,
            OSError,
            RuntimeError,
            ValueError,
            sf.SoundFileError,
        ):
            path.unlink(missing_ok=True)
            return {
                "status": "text_fallback",
                "reason": "offline_synthesis_unavailable",
                "language": language,
                "engine": None,
                "fallback_used": attempted_neural,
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
        RUNTIME_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )
        with tempfile.TemporaryDirectory(
            dir=RUNTIME_DIR,
        ) as directory:
            result = self.synthesize(
                text,
                language,
                directory,
            )
            if result["status"] == "success":
                result["played"] = self.play(result["path"])
                result.pop("path")
                if not result["played"]:
                    result["status"] = "text_fallback"
                    result["reason"] = "playback_failed"
            else:
                result["played"] = False
            return result
