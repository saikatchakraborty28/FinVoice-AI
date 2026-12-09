
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from faster_whisper import WhisperModel


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models" / "stt" / "base"

AUDIO_DIR = ROOT / "audio"

REPORT_DIR = ROOT / "reports" / "stt"

SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali"
}

DEVICE = "cpu"

COMPUTE_TYPE = "int8"

CPU_THREADS = 4

NUM_WORKERS = 1

BEAM_SIZE = 3

TARGET_SAMPLE_RATE = 16000

MAX_AUDIO_DURATION = 30

SILENCE_THRESHOLD = 0.003

LANGUAGE_CONFIDENCE_THRESHOLD = 0.50


# =========================================================
# 2. SPEECH-TO-TEXT ENGINE
# =========================================================

class SpeechToText:

    def __init__(self, model_dir=None):

        self.model_dir = (
            Path(model_dir)
            if model_dir is not None
            else MODEL_DIR
        )

        required_files = [
            "config.json",
            "model.bin",
            "tokenizer.json"
        ]

        for filename in required_files:

            file_path = self.model_dir / filename

            if (
                not file_path.is_file()
                or file_path.stat().st_size == 0
            ):

                raise FileNotFoundError(
                    f"Missing or empty model file: {file_path}"
                )

        start_time = time.perf_counter()

        self.model = WhisperModel(
            str(self.model_dir),
            device=DEVICE,
            compute_type=COMPUTE_TYPE,
            cpu_threads=CPU_THREADS,
            num_workers=NUM_WORKERS,
            local_files_only=True
        )

        self.model_load_time = (
            time.perf_counter() - start_time
        )

        missing_languages = (
            set(SUPPORTED_LANGUAGES)
            - set(self.model.supported_languages)
        )

        if missing_languages:

            raise RuntimeError(
                f"Missing language support: {missing_languages}"
            )


    # =====================================================
    # 3. AUDIO VALIDATION
    # =====================================================

    @staticmethod
    def validate_audio(audio_path):

        audio_path = Path(audio_path)

        if not audio_path.is_file():

            raise FileNotFoundError(
                f"Audio file not found: {audio_path}"
            )

        audio_info = sf.info(
            str(audio_path)
        )

        if audio_info.frames <= 0:

            raise ValueError(
                "Audio file is empty."
            )

        if audio_info.duration > MAX_AUDIO_DURATION:

            raise ValueError(
                f"Audio exceeds {MAX_AUDIO_DURATION} seconds."
            )

        if audio_info.samplerate != TARGET_SAMPLE_RATE:

            raise ValueError(
                "Audio must use a 16000 Hz sample rate."
            )

        if audio_info.channels != 1:

            raise ValueError(
                "Audio must be mono."
            )

        audio, sample_rate = sf.read(
            str(audio_path),
            dtype="float32"
        )

        if not np.isfinite(audio).all():

            raise ValueError(
                "Audio contains invalid numeric values."
            )

        rms = float(
            np.sqrt(np.mean(audio ** 2))
        )

        if rms < SILENCE_THRESHOLD:

            raise ValueError(
                "Audio is silent or too quiet."
            )

        return audio, {
            "sample_rate": int(sample_rate),
            "channels": int(audio_info.channels),
            "duration": float(audio_info.duration),
            "samples": int(audio_info.frames),
            "rms_amplitude": round(rms, 6)
        }


    # =====================================================
    # 4. TRANSCRIPTION
    # =====================================================

    def transcribe(self, audio_path, language=None):

        if (
            language is not None
            and language not in SUPPORTED_LANGUAGES
        ):

            raise ValueError(
                f"Unsupported requested language: {language}"
            )

        audio, audio_metadata = (
            self.validate_audio(audio_path)
        )

        start_time = time.perf_counter()

        segments, info = self.model.transcribe(
            audio,
            language=language,
            task="transcribe",
            beam_size=BEAM_SIZE,
            temperature=0.0,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 500
            },
            condition_on_previous_text=False,
            word_timestamps=False
        )

        # Faster-Whisper uses lazy segment generation.
        # Consume the generator before measuring latency.

        segment_results = []

        for segment in segments:

            text = segment.text.strip()

            if not text:
                continue

            segment_results.append({
                "start": round(float(segment.start), 3),
                "end": round(float(segment.end), 3),
                "text": text,
                "avg_logprob": round(
                    float(segment.avg_logprob), 4
                ),
                "no_speech_probability": round(
                    float(segment.no_speech_prob), 4
                )
            })

        processing_time = (
            time.perf_counter() - start_time
        )

        transcription = " ".join(
            segment["text"]
            for segment in segment_results
        ).strip()

        detected_language = info.language

        language_probability = float(
            info.language_probability
        )

        audio_duration = audio_metadata["duration"]

        real_time_factor = (
            processing_time / audio_duration
        )

        # -------------------------------------------------
        # Transcription acceptance policy
        # -------------------------------------------------

        accepted = True

        reason = "transcription_completed"

        if not transcription:

            accepted = False

            reason = "no_speech_detected"

        elif detected_language not in SUPPORTED_LANGUAGES:

            accepted = False

            reason = "unsupported_language"

        elif (
            language is None
            and language_probability
            < LANGUAGE_CONFIDENCE_THRESHOLD
        ):

            accepted = False

            reason = "uncertain_language_detection"

        elif not any(
            character.isalpha()
            for character in transcription
        ):

            accepted = False

            reason = "invalid_transcription"

        return {
            "model": "faster-whisper-base",
            "device": DEVICE,
            "compute_type": COMPUTE_TYPE,
            "text": transcription,
            "language": detected_language,
            "language_name": SUPPORTED_LANGUAGES.get(
                detected_language,
                "Unsupported"
            ),
            "language_detection_mode": (
                "automatic"
                if language is None
                else "specified"
            ),
            "language_probability": round(
                language_probability, 4
            ),
            "accepted": accepted,
            "reason": reason,
            "audio": audio_metadata,
            "duration_after_vad": round(
                float(info.duration_after_vad), 3
            ),
            "model_load_time": round(
                self.model_load_time, 4
            ),
            "processing_time": round(
                processing_time, 4
            ),
            "real_time_factor": round(
                real_time_factor, 4
            ),
            "faster_than_real_time": bool(
                real_time_factor < 1
            ),
            "segment_count": len(segment_results),
            "segments": segment_results
        }


    # =====================================================
    # 5. SAVE TRANSCRIPTION REPORT
    # =====================================================

    @staticmethod
    def save_report(
        result,
        filename="transcription_report.json"
    ):

        if Path(filename).name != filename:

            raise ValueError(
                "Filename must not contain directory paths."
            )

        if not filename.lower().endswith(".json"):

            raise ValueError(
                "Report must use the JSON extension."
            )

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        report_path = REPORT_DIR / filename

        with open(
            report_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=4,
                allow_nan=False
            )

        return report_path


# =========================================================
# 6. STANDALONE TRANSCRIPTION TEST
# =========================================================

def main():

    print("=" * 65)
    print("FINVOICE AI - SPEECH-TO-TEXT ENGINE")
    print("=" * 65)

    audio_path = AUDIO_DIR / "customer_input.wav"

    print(f"\nAudio file: {audio_path}")

    print("\nLoading Faster-Whisper Base...")

    engine = SpeechToText()

    print("[PASS] Local model initialized")

    print(
        f"Model loading time: "
        f"{engine.model_load_time:.2f}s"
    )

    print("\nTranscribing customer audio...")

    result = engine.transcribe(
        audio_path,
        language=None
    )

    print("\n" + "=" * 65)
    print("TRANSCRIPTION RESULT")
    print("=" * 65)

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=4
        )
    )

    report_path = engine.save_report(result)

    print("\n" + "=" * 65)
    print("STT PERFORMANCE SUMMARY")
    print("=" * 65)

    print(f"Transcription: {result['text']}")

    print(
        f"Detected language: "
        f"{result['language_name']}"
    )

    print(
        f"Language probability: "
        f"{result['language_probability'] * 100:.2f}%"
    )

    print(
        f"Audio duration: "
        f"{result['audio']['duration']:.2f}s"
    )

    print(
        f"Processing time: "
        f"{result['processing_time']:.2f}s"
    )

    print(
        f"Real-time factor: "
        f"{result['real_time_factor']:.4f}"
    )

    print(
        f"Accepted: {result['accepted']}"
    )

    print(
        f"Reason: {result['reason']}"
    )

    print(f"Report saved to: {report_path}")

    if result["accepted"]:

        print("\n[PASS] Speech-to-text inference")

        print(
            "STT INFERENCE CHECKS PASSED"
        )

    else:

        print(
            "\n[REVIEW REQUIRED] "
            "Transcription was not accepted."
        )

        raise SystemExit(1)


if __name__ == "__main__":

    main()
