import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

from stt_safety import LANGUAGE_HOTWORDS, validate_transcription

# =========================================================
# 1. VERSION AND CONFIGURATION
# =========================================================

VERSION = "1.2"

ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "models" / "stt" / "base"
AUDIO_DIR = ROOT / "audio"
REPORT_DIR = ROOT / "reports" / "stt"

SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "bn": "Bengali",
}

DEVICE = "cpu"
COMPUTE_TYPE = "int8"

CPU_THREADS = 4
NUM_WORKERS = 1
BEAM_SIZE = 5

TARGET_SAMPLE_RATE = 16000
MAX_AUDIO_DURATION = 30

SILENCE_THRESHOLD = 0.003
TARGET_PEAK = 0.75
MAX_AUDIO_GAIN = 4.0

LANGUAGE_CONFIDENCE_THRESHOLD = 0.50


# =========================================================
# 2. LANGUAGE-SPECIFIC FINANCIAL PROMPTS
# =========================================================

FINANCIAL_PROMPTS = {
    "en": (
        "Financial customer service. EMI, payment due, "
        "installment, repayment, personal loan, gold loan, "
        "interest rate, loan eligibility, outstanding balance, "
        "loan foreclosure and customer account."
    ),
    "hi": (
        "वित्तीय ग्राहक सेवा। ऋण, लोन, ईएमआई, "
        "किस्त, भुगतान, ब्याज दर, गोल्ड लोन, "
        "बकाया राशि और भुगतान की तारीख।"
    ),
    "bn": (
        "আর্থিক গ্রাহক পরিষেবা। ঋণ, লোন, "
        "ইএমআই, কিস্তি, পেমেন্ট, সুদের হার, "
        "গোল্ড লোন এবং পরিশোধের তারিখ।"
    ),
}


# =========================================================
# 3. SPEECH-TO-TEXT ENGINE
# =========================================================


class SpeechToText:
    def __init__(self, model_dir=None):

        self.model_dir = Path(model_dir) if model_dir is not None else MODEL_DIR

        required_files = [
            "config.json",
            "model.bin",
            "tokenizer.json",
        ]

        for filename in required_files:
            file_path = self.model_dir / filename

            if not file_path.is_file() or file_path.stat().st_size == 0:
                raise FileNotFoundError(f"Missing model file: {file_path}")

        start_time = time.perf_counter()

        self.model = WhisperModel(
            str(self.model_dir),
            device=DEVICE,
            compute_type=COMPUTE_TYPE,
            cpu_threads=CPU_THREADS,
            num_workers=NUM_WORKERS,
            local_files_only=True,
        )

        self.model_load_time = time.perf_counter() - start_time

        missing_languages = set(SUPPORTED_LANGUAGES) - set(
            self.model.supported_languages
        )

        if missing_languages:
            raise RuntimeError(f"Missing languages: {missing_languages}")

    # =====================================================
    # 4. AUDIO VALIDATION
    # =====================================================

    @staticmethod
    def validate_audio(audio_path):

        audio_path = Path(audio_path)

        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        info = sf.info(str(audio_path))

        if info.frames <= 0:
            raise ValueError("Audio file is empty.")

        if info.duration > MAX_AUDIO_DURATION:
            raise ValueError(f"Audio exceeds {MAX_AUDIO_DURATION} seconds.")

        if info.samplerate != TARGET_SAMPLE_RATE:
            raise ValueError("Audio must use a 16000 Hz sample rate.")

        if info.channels != 1:
            raise ValueError("Audio must be mono.")

        audio, sample_rate = sf.read(
            str(audio_path),
            dtype="float32",
        )

        if audio.size == 0:
            raise ValueError("Audio has no samples.")

        if not np.isfinite(audio).all():
            raise ValueError("Audio contains invalid numeric values.")

        rms = float(np.sqrt(np.mean(audio**2)))

        if rms < SILENCE_THRESHOLD:
            raise ValueError("Audio is silent or too quiet.")

        metadata = {
            "sample_rate": int(sample_rate),
            "channels": int(info.channels),
            "duration": float(info.duration),
            "samples": int(info.frames),
            "rms_amplitude": round(rms, 6),
        }

        return audio, metadata

    # =====================================================
    # 5. AUDIO NORMALIZATION
    # =====================================================

    @staticmethod
    def normalize_audio(audio):

        audio = np.asarray(
            audio,
            dtype=np.float32,
        )

        # Remove DC offset.
        audio = audio - np.mean(audio)

        peak = float(np.max(np.abs(audio)))

        if peak <= 1e-8:
            return audio

        # Prevent excessive amplification.
        gain = min(
            TARGET_PEAK / peak,
            MAX_AUDIO_GAIN,
        )

        normalized = np.clip(
            audio * gain,
            -1.0,
            1.0,
        )

        return normalized.astype(np.float32)

    # =====================================================
    # 6. AUTOMATIC LANGUAGE DETECTION
    # =====================================================

    def detect_language(self, audio):

        # No financial prompts or hotwords during
        # preliminary automatic language detection.

        segments, info = self.model.transcribe(
            audio,
            language=None,
            task="transcribe",
            beam_size=1,
            temperature=0.0,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 500,
            },
            condition_on_previous_text=False,
            initial_prompt=None,
            hotwords=None,
            word_timestamps=False,
        )

        preliminary_text = " ".join(
            segment.text.strip() for segment in segments
        ).strip()

        probability = float(info.language_probability)

        if not np.isfinite(probability):
            probability = 0.0

        return {
            "language": info.language,
            "language_probability": probability,
            "preliminary_text": preliminary_text,
        }

    # =====================================================
    # 7. LANGUAGE-SPECIFIC DECODING
    # =====================================================

    def decode_audio(self, audio, language):

        segments, info = self.model.transcribe(
            audio,
            language=language,
            task="transcribe",
            beam_size=BEAM_SIZE,
            temperature=0.0,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": 500,
            },
            condition_on_previous_text=False,
            initial_prompt=FINANCIAL_PROMPTS.get(language),
            hotwords=LANGUAGE_HOTWORDS.get(language),
            word_timestamps=False,
        )

        segment_results = []

        for segment in segments:
            text = segment.text.strip()

            if not text:
                continue

            avg_logprob = float(segment.avg_logprob)

            no_speech_probability = float(segment.no_speech_prob)

            segment_results.append(
                {
                    "start": round(float(segment.start), 3),
                    "end": round(float(segment.end), 3),
                    "text": text,
                    "avg_logprob": (
                        round(avg_logprob, 4) if np.isfinite(avg_logprob) else None
                    ),
                    "no_speech_probability": (
                        round(no_speech_probability, 4)
                        if np.isfinite(no_speech_probability)
                        else None
                    ),
                }
            )

        transcription = " ".join(segment["text"] for segment in segment_results).strip()

        return {
            "text": transcription,
            "segments": segment_results,
            "duration_after_vad": round(float(info.duration_after_vad), 3),
        }

    # =====================================================
    # 8. MAIN TRANSCRIPTION PIPELINE
    # =====================================================

    def transcribe(self, audio_path, language=None):

        if language is not None and language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language: {language}")

        # -------------------------------------------------
        # Audio validation and normalization
        # -------------------------------------------------

        audio, audio_metadata = self.validate_audio(audio_path)

        audio = self.normalize_audio(audio)

        normalized_peak = float(np.max(np.abs(audio)))

        normalized_rms = float(np.sqrt(np.mean(audio**2)))

        audio_metadata["normalized_peak"] = round(normalized_peak, 6)

        audio_metadata["normalized_rms"] = round(normalized_rms, 6)

        if normalized_rms < SILENCE_THRESHOLD:
            raise ValueError("Insufficient usable audio signal.")

        start_time = time.perf_counter()

        detection_time = 0.0
        decoding_time = 0.0

        preliminary_text = None

        accepted = False
        reason = "transcription_not_completed"

        safety_result = {
            "passed": False,
            "reason": "not_evaluated",
            "script_distribution": {},
        }

        decoded = {
            "text": "",
            "segments": [],
            "duration_after_vad": 0.0,
        }

        # -------------------------------------------------
        # Automatic or specified language selection
        # -------------------------------------------------

        if language is None:
            detection_start = time.perf_counter()

            detection = self.detect_language(audio)

            detection_time = time.perf_counter() - detection_start

            detected_language = detection["language"]

            language_probability = detection["language_probability"]

            preliminary_text = detection["preliminary_text"]

            detection_mode = "automatic"

        else:
            detected_language = language

            # Specified language, not measured confidence.
            language_probability = 1.0

            detection_mode = "specified"

        # -------------------------------------------------
        # Language acceptance policy
        # -------------------------------------------------

        if detected_language not in SUPPORTED_LANGUAGES:
            reason = "unsupported_language"

        elif detection_mode == "automatic" and not preliminary_text:
            reason = "no_speech_detected"

        elif (
            detection_mode == "automatic"
            and language_probability < LANGUAGE_CONFIDENCE_THRESHOLD
        ):
            reason = "uncertain_language_detection"

        else:
            # ---------------------------------------------
            # Language-specific transcription
            # ---------------------------------------------

            decoding_start = time.perf_counter()

            decoded = self.decode_audio(
                audio,
                detected_language,
            )

            decoding_time = time.perf_counter() - decoding_start

            # ---------------------------------------------
            # Mandatory transcription safety validation
            # ---------------------------------------------

            safety_result = validate_transcription(
                decoded["text"],
                detected_language,
            )

            accepted = bool(safety_result["passed"])

            reason = safety_result["reason"]

        # -------------------------------------------------
        # Performance measurement
        # -------------------------------------------------

        processing_time = time.perf_counter() - start_time

        audio_duration = audio_metadata["duration"]

        real_time_factor = processing_time / audio_duration

        # -------------------------------------------------
        # Structured transcription result
        # -------------------------------------------------

        return {
            "version": VERSION,
            "model": "faster-whisper-base",
            "device": DEVICE,
            "compute_type": COMPUTE_TYPE,
            "beam_size": BEAM_SIZE,
            "text": decoded["text"],
            "preliminary_text": preliminary_text,
            "language": detected_language,
            "language_name": SUPPORTED_LANGUAGES.get(
                detected_language,
                "Unsupported",
            ),
            "language_detection_mode": detection_mode,
            "language_probability": round(language_probability, 4),
            "language_probability_measured": (detection_mode == "automatic"),
            "accepted": accepted,
            "reason": reason,
            "next_action": ("classify_intent" if accepted else "request_clarification"),
            "safety": safety_result,
            "audio": audio_metadata,
            "duration_after_vad": decoded["duration_after_vad"],
            "model_load_time": round(self.model_load_time, 4),
            "language_detection_time": round(detection_time, 4),
            "decoding_time": round(decoding_time, 4),
            "processing_time": round(processing_time, 4),
            "real_time_factor": round(real_time_factor, 4),
            "faster_than_real_time": bool(real_time_factor < 1),
            "segment_count": len(decoded["segments"]),
            "segments": decoded["segments"],
        }

    # =====================================================
    # 9. REPORT GENERATION
    # =====================================================

    @staticmethod
    def save_report(
        result,
        filename="transcription_report_v12.json",
    ):

        if Path(filename).name != filename:
            raise ValueError("Filename must not contain directory paths.")

        if not filename.lower().endswith(".json"):
            raise ValueError("Report must use the JSON extension.")

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        report_path = REPORT_DIR / filename

        with open(
            report_path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                result,
                file,
                ensure_ascii=False,
                indent=4,
                allow_nan=False,
            )

        return report_path


# =========================================================
# 10. STANDALONE TEST
# =========================================================


def main():

    print("=" * 65)

    print(f"FINVOICE AI - SPEECH-TO-TEXT ENGINE V{VERSION}")

    print("=" * 65)

    audio_path = AUDIO_DIR / "customer_input.wav"

    print(f"\nAudio file: {audio_path}")

    print("\nLoading Faster-Whisper Base...")

    engine = SpeechToText()

    print("[PASS] Local model initialized")

    print(f"Model loading time: {engine.model_load_time:.2f}s")

    # -----------------------------------------------------
    # Configuration summary
    # -----------------------------------------------------

    print("\nSTT CONFIGURATION")

    print(f"Version: {VERSION}")
    print(f"Device: {DEVICE}")
    print(f"Compute type: {COMPUTE_TYPE}")
    print(f"CPU threads: {CPU_THREADS}")
    print(f"Beam size: {BEAM_SIZE}")

    print("Audio normalization: Enabled")
    print("Language-specific hotwords: Enabled")
    print("Transcription safety: Enabled")

    # -----------------------------------------------------
    # Language selection
    # -----------------------------------------------------

    print("\nAvailable language modes:")

    print("auto - Automatic detection")
    print("en   - English")
    print("hi   - Hindi")
    print("bn   - Bengali")

    selected = input("\nSelect language [auto]: ").strip().lower()

    if selected in ("", "auto"):
        selected = None

    elif selected not in SUPPORTED_LANGUAGES:
        raise ValueError("Invalid language selection.")

    # -----------------------------------------------------
    # Execute transcription
    # -----------------------------------------------------

    print("\nTranscribing customer audio...")

    result = engine.transcribe(
        audio_path,
        language=selected,
    )

    print("\n" + "=" * 65)

    print("TRANSCRIPTION RESULT")

    print("=" * 65)

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=4,
            allow_nan=False,
        )
    )

    report_path = engine.save_report(result)

    # -----------------------------------------------------
    # Performance summary
    # -----------------------------------------------------

    print("\n" + "=" * 65)

    print("STT PERFORMANCE SUMMARY")

    print("=" * 65)

    print(f"Version: {result['version']}")

    print(f"Preliminary transcription: {result['preliminary_text']}")

    print(f"Transcription: {result['text']}")

    print(f"Detected language: {result['language_name']}")

    print(f"Language detection mode: {result['language_detection_mode']}")

    if result["language_probability_measured"]:
        print(f"Language probability: {result['language_probability'] * 100:.2f}%")

    else:
        print("Language probability: Not measured (specified language)")

    print(f"Audio duration: {result['audio']['duration']:.2f}s")

    print(f"Original RMS amplitude: {result['audio']['rms_amplitude']}")

    print(f"Normalized peak amplitude: {result['audio']['normalized_peak']}")

    print(f"Normalized RMS amplitude: {result['audio']['normalized_rms']}")

    print(f"Language detection time: {result['language_detection_time']:.2f}s")

    print(f"Decoding time: {result['decoding_time']:.2f}s")

    print(f"Processing time: {result['processing_time']:.2f}s")

    print(f"Real-time factor: {result['real_time_factor']:.4f}")

    print(f"Faster than real time: {result['faster_than_real_time']}")

    print(f"Safety passed: {result['safety']['passed']}")

    print(f"Script distribution: {result['safety']['script_distribution']}")

    print(f"Accepted: {result['accepted']}")

    print(f"Reason: {result['reason']}")

    print(f"Next action: {result['next_action']}")

    print(f"Report saved to: {report_path}")

    # -----------------------------------------------------
    # Final acceptance status
    # -----------------------------------------------------

    if result["accepted"]:
        print("\n[PASS] Speech-to-text inference")

        print("[PASS] Transcription safety validation")

        print("ALL STT V1.2 CHECKS PASSED")

    else:
        print("\n[REVIEW REQUIRED] Transcription rejected.")

        print("Please repeat the sentence or select your preferred language.")

        raise SystemExit(1)


# =========================================================
# 11. ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()
