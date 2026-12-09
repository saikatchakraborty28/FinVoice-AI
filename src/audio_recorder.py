
import math
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from scipy.signal import resample_poly


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

AUDIO_DIR = ROOT / "audio"

TARGET_SAMPLE_RATE = 16000

DEFAULT_DURATION = 5

MIN_DURATION = 1

MAX_DURATION = 30

SILENCE_THRESHOLD = 0.003

CLIPPING_THRESHOLD = 0.99

MAX_CLIPPING_RATIO = 0.01


# =========================================================
# 2. AUDIO RECORDER
# =========================================================

class AudioRecorder:

    def __init__(self, device=None):

        self.device = (
            int(sd.default.device[0])
            if device is None
            else device
        )

        if self.device < 0:
            raise RuntimeError(
                "No default microphone detected."
            )

        self.device_info = sd.query_devices(
            self.device,
            "input"
        )

        self.device_name = self.device_info["name"]

        self.sample_rate = TARGET_SAMPLE_RATE

        self.channels = 1

        AUDIO_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        self.capture_rate, self.capture_channels = (
            self._configure_microphone()
        )


    # =====================================================
    # 3. MICROPHONE CONFIGURATION
    # =====================================================

    def _configure_microphone(self):

        native_rate = int(
            self.device_info["default_samplerate"]
        )

        max_channels = int(
            self.device_info["max_input_channels"]
        )

        configurations = [
            (TARGET_SAMPLE_RATE, 1),
            (native_rate, 1)
        ]

        if max_channels >= 2:

            configurations.extend([
                (TARGET_SAMPLE_RATE, 2),
                (native_rate, 2)
            ])

        for rate, channels in configurations:

            try:

                sd.check_input_settings(
                    device=self.device,
                    channels=channels,
                    samplerate=rate,
                    dtype="float32"
                )

                return rate, channels

            except (sd.PortAudioError, ValueError):

                continue

        raise RuntimeError(
            "No compatible microphone configuration found."
        )


    # =====================================================
    # 4. AUDIO QUALITY ANALYSIS
    # =====================================================

    @staticmethod
    def analyze_audio(audio):

        audio = np.asarray(
            audio,
            dtype=np.float32
        )

        if audio.size == 0:

            raise ValueError(
                "Empty audio recording."
            )

        if not np.isfinite(audio).all():

            raise ValueError(
                "Audio contains invalid numeric values."
            )

        peak = float(
            np.max(np.abs(audio))
        )

        rms = float(
            np.sqrt(
                np.mean(audio ** 2)
            )
        )

        rms_db = float(
            20 * np.log10(
                max(rms, 1e-10)
            )
        )

        clipping_ratio = float(
            np.mean(
                np.abs(audio) >= CLIPPING_THRESHOLD
            )
        )

        is_silent = (
            rms < SILENCE_THRESHOLD
        )

        is_clipped = (
            clipping_ratio > MAX_CLIPPING_RATIO
        )

        return {
            "peak_amplitude": round(peak, 6),
            "rms_amplitude": round(rms, 6),
            "rms_dbfs": round(rms_db, 2),
            "clipping_percentage": round(
                clipping_ratio * 100, 4
            ),
            "is_silent": bool(is_silent),
            "is_clipped": bool(is_clipped),
            "quality_passed": bool(
                not is_silent
                and not is_clipped
            )
        }


    # =====================================================
    # 5. RECORD CUSTOMER SPEECH
    # =====================================================

    def record(self, duration=DEFAULT_DURATION):

        if (
            not isinstance(duration, (int, float))
            or not math.isfinite(duration)
            or not MIN_DURATION <= duration <= MAX_DURATION
        ):

            raise ValueError(
                f"Duration must be between "
                f"{MIN_DURATION} and {MAX_DURATION} seconds."
            )

        print("\nMICROPHONE CONFIGURATION")

        print(f"Device: {self.device_name}")
        print(f"Device index: {self.device}")
        print(f"Capture rate: {self.capture_rate} Hz")
        print(f"Capture channels: {self.capture_channels}")
        print(f"Target rate: {TARGET_SAMPLE_RATE} Hz")
        print(f"Duration: {duration} seconds")

        print("\nRecording starts in:")

        for second in range(3, 0, -1):

            print(second, flush=True)

            time.sleep(1)

        print("\n[SPEAK NOW]", flush=True)

        frames = int(
            duration * self.capture_rate
        )

        start_time = time.perf_counter()

        try:

            audio = sd.rec(
                frames=frames,
                samplerate=self.capture_rate,
                channels=self.capture_channels,
                dtype="float32",
                device=self.device
            )

            status = sd.wait()

            if status:
                raise RuntimeError(
                    f"Audio capture warning: {status}"
                )

        finally:

            sd.stop()

        recording_time = (
            time.perf_counter() - start_time
        )

        print("[RECORDING COMPLETED]")

        # Check captured channels before conversion.
        capture_quality = self.analyze_audio(audio)

        # Convert stereo to mono.
        audio = np.mean(
            audio,
            axis=1,
            dtype=np.float32
        )

        # Resample if the microphone does not support
        # direct recording at 16 kHz.
        if self.capture_rate != TARGET_SAMPLE_RATE:

            divisor = math.gcd(
                self.capture_rate,
                TARGET_SAMPLE_RATE
            )

            audio = resample_poly(
                audio,
                TARGET_SAMPLE_RATE // divisor,
                self.capture_rate // divisor
            ).astype(np.float32)

        quality = self.analyze_audio(audio)

        # Preserve clipping detection from original capture.
        if capture_quality["is_clipped"]:

            quality["is_clipped"] = True

            quality["quality_passed"] = False

        if quality["is_silent"]:

            raise RuntimeError(
                "Recording is too quiet. "
                "Speak closer to the microphone."
            )

        if quality["is_clipped"]:

            raise RuntimeError(
                "Recording is distorted. "
                "Reduce microphone input volume."
            )

        audio = np.clip(
            audio,
            -1.0,
            1.0
        )

        return {
            "audio": audio,
            "sample_rate": TARGET_SAMPLE_RATE,
            "duration": len(audio) / TARGET_SAMPLE_RATE,
            "recording_time": recording_time,
            "quality": quality
        }


    # =====================================================
    # 6. SAVE AUDIO FILE
    # =====================================================

    def save(self, recording, filename="customer_input.wav"):

        if Path(filename).name != filename:

            raise ValueError(
                "Filename must not contain a directory path."
            )

        if not filename.lower().endswith(".wav"):

            raise ValueError(
                "Output filename must use the WAV extension."
            )

        file_path = AUDIO_DIR / filename

        sf.write(
            str(file_path),
            recording["audio"],
            recording["sample_rate"],
            subtype="PCM_16"
        )

        file_info = sf.info(
            str(file_path)
        )

        if file_info.samplerate != TARGET_SAMPLE_RATE:

            raise RuntimeError(
                "Invalid saved audio sample rate."
            )

        if file_info.channels != 1:

            raise RuntimeError(
                "Saved audio must be mono."
            )

        if file_info.frames <= 0:

            raise RuntimeError(
                "Saved audio file is empty."
            )

        return file_path


# =========================================================
# 7. INTERACTIVE RECORDING TEST
# =========================================================

def main():

    print("=" * 65)
    print("FINVOICE AI - MICROPHONE RECORDING TEST")
    print("=" * 65)

    recorder = AudioRecorder()

    print("\n[PASS] Microphone initialized")

    input(
        "\nPress Enter when ready to record..."
    )

    recording = recorder.record(
        duration=5
    )

    quality = recording["quality"]

    print("\nAUDIO QUALITY REPORT")

    for key, value in quality.items():

        print(f"{key}: {value}")

    print("\n[PASS] Audio quality validation")

    file_path = recorder.save(
        recording,
        "customer_input.wav"
    )

    file_info = sf.info(
        str(file_path)
    )

    print("\n" + "=" * 65)
    print("RECORDING SUMMARY")
    print("=" * 65)

    print(f"Microphone: {recorder.device_name}")
    print(f"Sample rate: {file_info.samplerate} Hz")
    print(f"Channels: {file_info.channels}")
    print(f"Encoding: {file_info.subtype}")
    print(f"Duration: {file_info.duration:.2f}s")
    print(f"Samples: {file_info.frames}")

    print(
        f"Recording time: "
        f"{recording['recording_time']:.2f}s"
    )

    print(
        f"File size: "
        f"{file_path.stat().st_size / 1024:.2f} KB"
    )

    print(f"Saved to: {file_path}")

    print("\n[PASS] WAV file validation")

    print("\nALL MICROPHONE RECORDING CHECKS PASSED")


if __name__ == "__main__":

    main()
