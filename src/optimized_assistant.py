import asyncio
import hashlib
import tempfile
import time
from pathlib import Path

import av
import edge_tts
import sounddevice as sd

from application_config import parse_config, prepare_runtime
from conversation_manager import APPROVED_SPEECH, ConversationManager
from interactive_assistant import InteractiveAssistant

# =========================================================
# CONFIGURATION
# =========================================================

VERSION = "1.1"

VOICE_MAP = {
    "en": "en-IN-NeerjaNeural",
    "hi": "hi-IN-SwaraNeural",
    "bn": "bn-IN-TanishaaNeural",
}

CACHE_VERSION = "v1"

MAX_AUDIO_BYTES = 2 * 1024 * 1024

SYNTHESIS_TIMEOUT = 15

SAMPLE_RATE = 24000


# =========================================================
# NEURAL SPEECH SYNTHESIS
# =========================================================


def synthesize_audio(text, voice, path):
    async def generate():
        communicator = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate="+0%",
        )

        await asyncio.wait_for(
            communicator.save(str(path)),
            timeout=SYNTHESIS_TIMEOUT,
        )

    asyncio.run(generate())


# =========================================================
# AUDIO PLAYBACK
# =========================================================


def play_audio(path):
    resampler = av.AudioResampler(
        format="s16",
        layout="mono",
        rate=SAMPLE_RATE,
    )

    with (
        av.open(str(path)) as container,
        sd.RawOutputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
        ) as stream,
    ):
        for frame in container.decode(audio=0):
            for converted in resampler.resample(frame):
                stream.write(converted.to_ndarray().tobytes())

        for converted in resampler.resample(None):
            stream.write(converted.to_ndarray().tobytes())


# =========================================================
# PUBLIC AUDIO CACHE AUTHORIZATION
# =========================================================


def allows_public_cache(business, approved_texts):
    if not isinstance(business, dict):
        return False

    language = business.get("language")
    response = business.get("response")

    return (
        isinstance(response, str)
        and language in VOICE_MAP
        and response in approved_texts.get(language, ())
        and business.get("status")
        in {
            "success",
            "generated",
        }
        and business.get("next_action")
        in {
            "continue_session",
            "request_confirmation",
        }
        and business.get("authorized") is False
        and business.get("database_modified") is False
        and business.get("can_execute_financial_action") is False
    )


# =========================================================
# CACHED PUBLIC SPEECH ENGINE
# =========================================================


class CachedPublicSpeech:
    def __init__(
        self,
        cache_directory,
        approved_texts,
        synthesizer=None,
        player=None,
    ):
        self.cache_directory = Path(cache_directory)

        self.approved_texts = {
            language: frozenset(
                approved_texts.get(
                    language,
                    (),
                )
            )
            for language in VOICE_MAP
        }

        self.synthesizer = synthesizer or synthesize_audio

        self.player = player or play_audio

    # =====================================================
    # PUBLIC CONTENT VALIDATION
    # =====================================================

    def is_approved(self, text, language):
        return (
            isinstance(text, str)
            and language in self.approved_texts
            and text in self.approved_texts[language]
        )

    # =====================================================
    # CACHE FILE GENERATION
    # =====================================================

    def cache_path(self, text, language):
        voice = VOICE_MAP[language]

        payload = f"{CACHE_VERSION}|{language}|{voice}|{text}"

        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()

        return self.cache_directory / f"{digest}.mp3"

    # =====================================================
    # AUDIO FILE VALIDATION
    # =====================================================

    @staticmethod
    def valid_audio_file(path):
        return path.is_file() and 0 < path.stat().st_size <= MAX_AUDIO_BYTES

    # =====================================================
    # STANDARDIZED SPEECH RESULT
    # =====================================================

    @staticmethod
    def result(
        started,
        status,
        reason,
        engine=None,
        cache_hit=False,
        synthesis_seconds=0.0,
        playback_seconds=0.0,
        public_content=False,
    ):
        return {
            "status": status,
            "reason": reason,
            "engine": engine,
            "cache_hit": cache_hit,
            "public_content": public_content,
            "speech_content_type": (
                "approved_public" if public_content else "private_or_unapproved"
            ),
            "fallback_used": (status == "text_fallback"),
            "synthesis_seconds": round(
                synthesis_seconds,
                6,
            ),
            "playback_seconds": round(
                playback_seconds,
                6,
            ),
            "processing_time": round(
                time.perf_counter() - started,
                6,
            ),
        }

    # =====================================================
    # SPEECH GENERATION AND CACHE RETRIEVAL
    # =====================================================

    def speak(self, text, language):
        started = time.perf_counter()

        if not self.is_approved(
            text,
            language,
        ):
            return self.result(
                started,
                status="text_fallback",
                reason="public_cache_not_authorized",
            )

        synthesis_seconds = 0.0

        playback_seconds = 0.0

        cache_hit = False

        temp_path = None

        phase = "cache_initialization"

        try:
            self.cache_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            path = self.cache_path(
                text,
                language,
            )

            cache_hit = self.valid_audio_file(path)

            # =============================================
            # COLD CACHE: GENERATE NEURAL AUDIO
            # =============================================

            if not cache_hit:
                phase = "speech_synthesis"

                # Corrected argument: dir, not directory.
                with tempfile.NamedTemporaryFile(
                    suffix=".mp3",
                    dir=self.cache_directory,
                    delete=False,
                ) as temporary:
                    temp_path = Path(temporary.name)

                synthesis_started = time.perf_counter()

                try:
                    self.synthesizer(
                        text,
                        VOICE_MAP[language],
                        temp_path,
                    )

                finally:
                    synthesis_seconds = time.perf_counter() - synthesis_started

                if not self.valid_audio_file(temp_path):
                    raise ValueError("Generated audio failed validation.")

                temp_path.replace(path)

                temp_path = None

            # =============================================
            # PLAY AUDIO
            # =============================================

            phase = "audio_playback"

            playback_started = time.perf_counter()

            try:
                self.player(path)

            finally:
                playback_seconds = time.perf_counter() - playback_started

            return self.result(
                started,
                status="success",
                reason=(
                    "cached_audio_played" if cache_hit else "generated_audio_played"
                ),
                engine="edge-neural",
                cache_hit=cache_hit,
                synthesis_seconds=synthesis_seconds,
                playback_seconds=playback_seconds,
                public_content=True,
            )

        except Exception:  # noqa: BLE001
            # External audio, network and filesystem boundary.
            # Do not log confidential response information.
            # Do not repeat financial operations.

            return self.result(
                started,
                status="text_fallback",
                reason=f"{phase}_failed",
                cache_hit=cache_hit,
                synthesis_seconds=synthesis_seconds,
                playback_seconds=playback_seconds,
                public_content=True,
            )

        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)

                except OSError:
                    pass


# =========================================================
# OPTIMIZED CONVERSATION MANAGER
# =========================================================


class OptimizedConversationManager(ConversationManager):
    def __init__(
        self,
        config=None,
        cache_directory=None,
        **kwargs,
    ):
        super().__init__(
            config=config,
            **kwargs,
        )

        if cache_directory is None:
            cache_directory = self.config.project_root / "audio" / "public_tts_cache"

        self.public_cache = CachedPublicSpeech(
            cache_directory=cache_directory,
            approved_texts=APPROVED_SPEECH,
        )

    # =====================================================
    # OPTIMIZED SPEECH RESPONSE
    # =====================================================

    def speak_response(self, business_result):
        if self.config.online_public_tts_enabled and allows_public_cache(
            business_result,
            self.public_cache.approved_texts,
        ):
            return self.public_cache.speak(
                business_result["response"],
                business_result["language"],
            )

        # Preserve the existing offline, private,
        # and speech configuration safeguards.

        return super().speak_response(business_result)

    # =====================================================
    # CORRECTED MULTILINGUAL SESSION CONTROL
    # =====================================================

    def process_text(
        self,
        text,
        language=None,
    ):
        if not isinstance(text, str):
            return super().process_text(
                text,
                language=language,
            )

        command = text.strip().lower()

        if self.session_active and command in {
            "/logout",
            "/exit",
            "/cancel",
        }:
            selected = self.effective_language(language)

            if selected == "auto":
                selected = self.last_language

            if selected in VOICE_MAP:
                memory = self.assistant.router.memory

                # Synchronize the actual business
                # session language before executing
                # a session-control command.
                #
                # SessionMemory.set_language()
                # performs its existing session
                # activity and expiry validation.

                synchronized = memory.set_language(selected)

                if synchronized:
                    self.last_language = selected

                    language = selected

        return super().process_text(
            text,
            language=language,
        )


# =========================================================
# OPTIMIZED INTERACTIVE APPLICATION
# =========================================================


class OptimizedInteractiveAssistant(InteractiveAssistant):
    def __init__(
        self,
        manager,
        **kwargs,
    ):
        super().__init__(
            manager=manager,
            **kwargs,
        )

        self.voice_failures = 0

    # =====================================================
    # VOICE FAILURE RECOVERY
    # =====================================================

    def process_voice(self):
        try:
            super().process_voice()

        except (
            OSError,
            RuntimeError,
            ValueError,
            sd.PortAudioError,
        ):
            self.voice_failures += 1

            self.mode = "text"

            self.output_fn("[WARNING] Voice input unavailable.")

            self.output_fn("Switched to text mode. Please enter your question.")

    # =====================================================
    # PERFORMANCE EVENT RECORDING
    # =====================================================

    def record_result(
        self,
        result,
        kind,
    ):
        before = len(self.events)

        super().record_result(
            result,
            kind,
        )

        if len(self.events) == before:
            return

        speech = result.get(
            "speech",
            {},
        )

        if not isinstance(speech, dict):
            speech = {}

        event = self.events[-1]

        event["cache_hit"] = speech.get("cache_hit") is True

        event["synthesis_seconds"] = speech.get("synthesis_seconds")

        event["playback_seconds"] = speech.get("playback_seconds")

        total = result.get("total_processing_time")

        speech_time = speech.get("processing_time")

        event["total_processing_time"] = total

        if isinstance(total, (int, float)) and isinstance(
            speech_time,
            (int, float),
        ):
            event["non_speech_seconds"] = round(
                max(
                    0.0,
                    total - speech_time,
                ),
                6,
            )

        else:
            event["non_speech_seconds"] = None

    # =====================================================
    # PERFORMANCE OUTPUT
    # =====================================================

    def display_result(
        self,
        result,
        kind="text",
    ):
        super().display_result(
            result,
            kind=kind,
        )

        if not isinstance(result, dict):
            return

        speech = result.get(
            "speech",
            {},
        )

        if not isinstance(speech, dict):
            return

        if "cache_hit" in speech:
            self.output_fn(f"Audio cache hit: {speech['cache_hit']}")

            self.output_fn(f"Speech synthesis: {speech.get('synthesis_seconds', 0.0)}s")

            self.output_fn(f"Audio playback: {speech.get('playback_seconds', 0.0)}s")

    # =====================================================
    # OPTIMIZED SESSION SUMMARY
    # =====================================================

    def get_summary(self):
        summary = super().get_summary()

        summary["optimization_version"] = VERSION

        summary["voice_failures"] = self.voice_failures

        summary["cache_hits"] = sum(
            event.get("cache_hit") is True for event in self.events
        )

        summary["total_synthesis_seconds"] = round(
            sum(event.get("synthesis_seconds") or 0.0 for event in self.events),
            6,
        )

        summary["total_playback_seconds"] = round(
            sum(event.get("playback_seconds") or 0.0 for event in self.events),
            6,
        )

        return summary


# =========================================================
# APPLICATION ENTRY POINT
# =========================================================


def main():
    config = parse_config()

    prepare_runtime(config)

    manager = OptimizedConversationManager(
        config=config,
    )

    application = OptimizedInteractiveAssistant(
        manager=manager,
    )

    try:
        application.run()

    except (
        OSError,
        RuntimeError,
        ValueError,
    ):
        print("[ERROR] Session stopped safely. Please restart the assistant.")

        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
