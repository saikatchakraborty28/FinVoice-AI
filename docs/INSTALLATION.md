
# FinVoice AI — Installation and Execution Guide

## 1. Introduction

This guide explains how to configure and execute
the FinVoice AI multilingual financial voice
assistant prototype.

The application supports English, Hindi and Bengali
through voice and text interaction.

Project release version: 1.1.0

Deployment type: Local Python application.

Production deployment: Not approved.

---

## 2. System Requirements

### Tested Hardware

| Component | Tested configuration |
|---|---|
| Processor | AMD Ryzen 5 4600H |
| CPU cores | 6 |
| Logical processors | 12 |
| RAM reported | 7.42 GB |
| Microphone | Realtek microphone array |
| Speech inference | CPU INT8 |
| Operating system | Windows |

An NVIDIA CUDA GPU is not required for the
configured local speech recognition engine.

Additional free disk space is required for
Python dependencies, model artifacts, audio
files, temporary workspaces and reports.

---

## 3. Software Requirements

- Python 3.12.10, as used during development.
- uv package manager.
- Windows PowerShell.
- Git for repository management.
- Working microphone and speakers.
- Internet connectivity for online neural TTS
  and any required model downloads.

Antigravity IDE was used during development,
but is not required to execute the application.

---

## 4. Verify the Python Environment

```powershell
python --version
```

Verify uv:

```powershell
uv --version
```

Verify the project Python environment:

```powershell
uv run python --version
```

The original project was validated with Python
3.12.10.

The project's pyproject.toml file defines the
supported Python environment and dependencies.

---

## 5. Project Directory

Navigate to the local project:

```powershell
Set-Location D:\FinVoice-AI
```

Verify the location:

```powershell
Get-Location
```

The repository can be located on another drive
or directory when the required project structure
is maintained.

---

## 6. Optional Disk Storage Configuration

The original development environment used the
D drive for AI model and package caches.

This configuration is optional and is useful
when the system drive has limited free space.

```powershell
$cacheRoot = "D:\AI-Cache"

$settings = @{
    UV_CACHE_DIR = "$cacheRoot\uv"
    UV_PYTHON_INSTALL_DIR = "$cacheRoot\python"
    HF_HOME = "$cacheRoot\huggingface"
    PIP_CACHE_DIR = "$cacheRoot\pip"
    TORCH_HOME = "$cacheRoot\torch"
}

foreach ($name in $settings.Keys) {
    New-Item -ItemType Directory -Force `
        -Path $settings[$name] | Out-Null

    Set-Item -Path "Env:$name" `
        -Value $settings[$name]
}
```

These commands configure the current PowerShell
session without deleting existing cache files.

---

## 7. Install Python Dependencies

From the project root:

```powershell
uv sync --locked
```

Verify the environment:

```powershell
uv run python --version
```

Verify core dependencies:

```powershell
uv run python -c "import sklearn, numpy, scipy, faster_whisper, ctranslate2, sounddevice, soundfile, av, edge_tts; print('Core dependencies imported successfully')"
```

The uv.lock file should be preserved to support
reproducible dependency installation. After applying the V1.1.0
package version metadata, refresh the existing lockfile with
`uv lock` before running `uv sync --locked`. Review lockfile changes
and re-run tests before tagging the release.

---

## 8. Required Application Assets

The application requires the following local
assets in addition to Python dependencies.

| Asset | Expected location |
|---|---|
| Trained intent model | models/v2.2/ |
| Faster-Whisper model | models/stt/base/ |
| Financial knowledge base | knowledge_base/financial_kb.json |
| Synthetic database | data/finvoice.db |

Verify that these assets exist:

```powershell
$required = @(
    "models/v2.2",
    "models/stt/base/model.bin",
    "models/stt/base/config.json",
    "models/stt/base/tokenizer.json",
    "knowledge_base/financial_kb.json",
    "data/finvoice.db"
)

foreach ($item in $required) {
    if (Test-Path $item) {
        Write-Host "[PASS] $item" -ForegroundColor Green
    } else {
        Write-Host "[MISSING] $item" -ForegroundColor Red
    }
}
```

File existence alone does not establish model
artifact integrity or compatibility.

Only trusted local model artifacts should be used.

---

## 9. Restoring Missing Model and Data Assets

A source-only repository may not include trained
model binaries, generated databases or downloaded
speech-recognition models.

The dependency installation process does not
automatically recreate these artifacts.

The project includes development components for
dataset preparation, database preparation, model
training and speech model download.

Relevant scripts include:

- src/prepare_dataset.py
- src/prepare_dataset_v2.py
- src/prepare_dataset_v22.py
- src/prepare_database.py
- src/train_model_v22.py
- src/download_stt_model.py
- src/validate_data.py

Review the script configuration and prerequisite
files before regenerating any assets.

Do not regenerate or overwrite an existing database
without preserving the required original data.

A clean-clone installation with excluded model
artifacts requires a tested asset restoration or
regeneration process.

---

## 10. Verify Speech Recognition Compatibility

```powershell
uv run python -c "import ctranslate2; print(ctranslate2.get_supported_compute_types('cpu'))"
```

The output must include int8 for the configured
speech recognition inference mode.

Verify available microphone devices:

```powershell
uv run python -c "import sounddevice as sd; print(sd.query_devices()); print('Default devices:', sd.default.device)"
```

Ensure that a working input device is available
before starting voice mode.

---

## 11. Verify Neural Text-to-Speech

```powershell
uv run python -c "import edge_tts; print('Neural TTS dependency available')"
```

The successful import verifies installation of
the Python dependency only.

Actual online speech synthesis also requires
working connectivity to the speech service.

---

## 12. Verify Neural Synthesis and Text-Only Fallback

Run the public synthetic voice diagnostics (internet required):

```powershell
uv run python -u src/check_tts_environment.py
uv run python -u src/evaluate_text_to_speech.py
```

The expected results are 3/3 and 18/18 respectively, including
successful neural synthesis for all three languages and safe text-only
fallback on timeout or disabled online speech.

No offline speech engine is required. Private responses always remain
text-only, independently of the command-line configuration.

Run the financial normalization tests and integrated TTS evaluator:

```powershell
uv run pytest tests/test_financial_text_normalizer.py tests/test_normalized_tts.py -q --junitxml=reports/tts/tts_regression_report.xml
uv run python -u src/evaluate_normalized_tts.py
```

Expected: 82 automated cases and 100 total integrated TTS checks.
Confirm public listening checks only when the pronunciation and voice
quality are correct. Private samples do not require audio confirmation.
---

## 13. Start the Application

The final recommended entry point is:

```powershell
uv run python -u src/optimized_assistant.py
```

Display available arguments:

```powershell
uv run python src/optimized_assistant.py --help
```

---

## 14. Application Execution Modes

### Default Interactive Mode

```powershell
uv run python -u src/optimized_assistant.py
```

### Text Input Mode

```powershell
uv run python -u src/optimized_assistant.py --input-mode text
```

### Voice Input Mode

```powershell
uv run python -u src/optimized_assistant.py --input-mode voice
```

### English Mode

```powershell
uv run python -u src/optimized_assistant.py --input-mode text --language en
```

### Hindi Mode

```powershell
uv run python -u src/optimized_assistant.py --input-mode text --language hi
```

### Bengali Mode

```powershell
uv run python -u src/optimized_assistant.py --input-mode text --language bn
```

### Automatic Language Selection

```powershell
uv run python -u src/optimized_assistant.py --language auto
```

### Muted Mode

```powershell
uv run python -u src/optimized_assistant.py --input-mode text --mute
```

### Offline Text-Only Mode

```powershell
uv run python -u src/optimized_assistant.py --offline
```

Offline mode skips all speech output, including cached audio.

### Private Text-Only Mode

```powershell
uv run python -u src/optimized_assistant.py --private-text-only
```

The flag is retained for backwards compatibility. Private/unapproved
responses are always text-only, even without this flag.

---

## 15. Interactive Commands

| Command | Purpose |
|---|---|
| /help | Display available commands |
| /lang en | Select English |
| /lang hi | Select Hindi |
| /lang bn | Select Bengali |
| /lang auto | Select automatic language handling |
| /text | Switch to text input |
| /voice | Switch to voice input |
| /menu | Display input-mode selection |
| /cancel | Cancel pending workflow |
| /logout | Clear authentication |
| /exit | End application session |
| /quit | Alternative exit command |

Commands are entered inside the running
application, not directly into PowerShell.

---

## 16. Automated Testing

Run the Python unit tests:

```powershell
uv run pytest tests -q
```

Run the final regression without live speech:

```powershell
uv run python -u src/run_final_regression.py
```

Run the complete regression including live
neural speech evaluation:

```powershell
uv run python -u src/run_final_regression.py --live
```

The V1.1.0 final live regression completed in approximately
4 minutes and 52.2 seconds.

Execution time varies depending on hardware,
network connectivity and audio playback.

---

## 17. Expected Final Regression Results

| Parameter | Verified result |
|---|---:|
| Evaluation suites | 7 |
| Passed test executions | 1,206 |
| Failed tests | 0 |
| Skipped tests | 0 |
| Success rate | 100% |
| Original database unchanged | True |
| Isolated baseline database unchanged | True |
| Prototype approved | True |
| Production approved | False |

These figures describe the verified final
development regression.

They are not a guarantee that every future
installation will achieve identical results.

---

## 18. Generated Reports

The final regression report is located at:

reports/application/final_unified_regression_report.json

The live benchmark report is located at:

reports/application/final_live_benchmark_report.json

Generated report files may contain runtime
metadata and should be reviewed before sharing.

---

## 19. Troubleshooting

| Problem | Recommended action |
|---|---|
| uv command not recognized | Verify installation and PATH |
| Python dependency missing | Run uv sync --locked |
| Intent model missing | Restore trusted V2.2 artifacts |
| Whisper model missing | Restore or download the local STT model |
| Database missing | Initialize a fresh synthetic database using the appropriate preparation script |
| Microphone unavailable | Use text input |
| Recording too quiet | Check microphone settings and distance |
| Incorrect transcription | Reject the transcription and repeat or type the question |
| Neural speech unavailable | Check connectivity or use muted mode |
| Offline mode has no audio | Expected behavior; continue using text or use default online neural mode |
| Customer verification fails | Use only the configured synthetic demo credentials |
| Pending workflow blocks a new query | Use /cancel |
| Incorrect selected language | Use the appropriate /lang command |
| Regression approval fails | Inspect individual evaluation results |

---

## 20. Security and Privacy

The application uses synthetic demonstration data.

Do not provide actual:

- Bank account credentials.
- Real customer PINs.
- OTP codes.
- Payment card information.
- Confidential financial documents.
- Personally identifiable customer records.

Only approved public response content is eligible
for online neural speech generation.

Private financial responses are always text-only. No private content
is sent for speech synthesis or stored as cached speech.

Financial transaction execution remains disabled.

---

## 21. Installation Acceptance Checklist

- Python environment available.
- Dependencies installed.
- Intent model artifacts available.
- Faster-Whisper model available.
- Financial knowledge base available.
- Synthetic database available.
- Text interaction operational.
- Microphone operational when voice mode is required.
- Speech playback operational when enabled.
- Multilingual commands operational.
- Regression evaluation completed.

---

## 22. Final Note

FinVoice AI is designed for controlled educational
demonstrations and AI/ML engineering portfolios.

It is not approved for production financial
services or real customer banking operations.

**End of Installation Guide**
