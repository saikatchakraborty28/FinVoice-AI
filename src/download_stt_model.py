
import time
from pathlib import Path

import ctranslate2
from faster_whisper import WhisperModel
from faster_whisper.utils import download_model


# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "base"

MODEL_DIR = ROOT / "models" / "stt" / "base"

DEVICE = "cpu"

COMPUTE_TYPE = "int8"

CPU_THREADS = 4

NUM_WORKERS = 1


# =========================================================
# 2. MODEL DOWNLOAD AND VALIDATION
# =========================================================

def main():

    start_time = time.perf_counter()

    print("=" * 65)
    print("FINVOICE AI - STT MODEL SETUP")
    print("=" * 65)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print(f"Model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Compute type: {COMPUTE_TYPE}")
    print(f"CPU threads: {CPU_THREADS}")
    print(f"Workers: {NUM_WORKERS}")
    print(f"Model directory: {MODEL_DIR}")

    # -----------------------------------------------------
    # CPU compatibility
    # -----------------------------------------------------

    supported_types = (
        ctranslate2.get_supported_compute_types(
            DEVICE
        )
    )

    if COMPUTE_TYPE not in supported_types:

        raise RuntimeError(
            f"Unsupported compute type: {COMPUTE_TYPE}"
        )

    print("\n[PASS] CPU INT8 compatibility")

    # -----------------------------------------------------
    # Download model
    # -----------------------------------------------------

    print("\nDownloading Faster-Whisper Base...")

    download_model(
        MODEL_NAME,
        output_dir=str(MODEL_DIR)
    )

    print("[PASS] Model download completed")

    # -----------------------------------------------------
    # Verify required files
    # -----------------------------------------------------

    required_files = [
        "config.json",
        "model.bin",
        "tokenizer.json"
    ]

    print("\nMODEL FILE VALIDATION")

    for filename in required_files:

        file_path = MODEL_DIR / filename

        if (
            not file_path.is_file()
            or file_path.stat().st_size == 0
        ):

            raise FileNotFoundError(
                f"Missing or empty model file: {file_path}"
            )

        size_mb = (
            file_path.stat().st_size
            / (1024 ** 2)
        )

        print(
            f"[PASS] {filename}: "
            f"{size_mb:.2f} MB"
        )

    # -----------------------------------------------------
    # Load model locally
    # -----------------------------------------------------

    print("\nLoading model in CPU INT8 mode...")

    load_start = time.perf_counter()

    model = WhisperModel(
        str(MODEL_DIR),
        device=DEVICE,
        compute_type=COMPUTE_TYPE,
        cpu_threads=CPU_THREADS,
        num_workers=NUM_WORKERS,
        local_files_only=True
    )

    load_time = (
        time.perf_counter() - load_start
    )

    print("[PASS] Local model loading")

    # -----------------------------------------------------
    # Verify multilingual support
    # -----------------------------------------------------

    supported_languages = set(
        model.supported_languages
    )

    required_languages = {
        "en": "English",
        "hi": "Hindi",
        "bn": "Bengali"
    }

    print("\nLANGUAGE SUPPORT")

    for code, language in required_languages.items():

        if code not in supported_languages:

            raise RuntimeError(
                f"Unsupported language: {language}"
            )

        print(
            f"[PASS] {language} ({code})"
        )

    # -----------------------------------------------------
    # Storage report
    # -----------------------------------------------------

    total_bytes = sum(
        path.stat().st_size
        for path in MODEL_DIR.rglob("*")
        if path.is_file()
    )

    total_mb = total_bytes / (1024 ** 2)

    elapsed = (
        time.perf_counter() - start_time
    )

    print("\n" + "=" * 65)
    print("STT MODEL SETUP COMPLETED")
    print("=" * 65)

    print(f"Model: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    print(f"Compute type: {COMPUTE_TYPE}")
    print(f"Model size: {total_mb:.2f} MB")
    print(f"Model loading time: {load_time:.2f}s")
    print(f"Total execution time: {elapsed:.2f}s")
    print(f"Saved to: {MODEL_DIR}")

    print("\nALL STT MODEL SETUP CHECKS PASSED")


if __name__ == "__main__":

    main()
