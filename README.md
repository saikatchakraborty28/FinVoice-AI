
# FinVoice AI

### Multilingual Intelligent Financial Voice Assistant

FinVoice AI is an AI-powered financial customer-service
assistant designed to demonstrate multilingual intent
classification, speech recognition, knowledge-grounded
response generation, customer verification, financial
workflow management and human-like speech synthesis.

The application supports English, Hindi and Bengali through
an interactive voice and text interface.

---

## Project Status

| Parameter | Status |
|---|---|
| Project release version | 1.1.0 |
| Intent classification model | V2.2 |
| Speech recognition engine | Faster-Whisper |
| Supported languages | English, Hindi, Bengali |
| Final regression test executions | 1,206 |
| Passed | 1,206 |
| Failed | 0 |
| Skipped | 0 |
| Regression pass rate | 100% |
| Prototype approval | Approved |
| Speech policy | Neural-only approved public speech; text-only fallback |
| Production deployment | Not approved |

The release version is the project version; internal component banners
and report schema versions can differ. The intent model remains V2.2.

> FinVoice AI is a synthetic-data financial assistant
> prototype. It is not affiliated with any bank or
> financial institution and does not execute real
> financial transactions.

---

## 1. Problem Statement

Traditional financial customer-service systems often depend
on manual customer assistance, static FAQs and rigid
interactive voice response menus.

FinVoice AI demonstrates an alternative architecture
that combines machine learning, natural language processing,
speech recognition, structured financial services and
multilingual speech synthesis.

The project focuses on:

- Reducing repetitive financial customer-service interactions.
- Understanding natural-language financial enquiries.
- Supporting multiple Indian languages.
- Generating knowledge-grounded responses.
- Protecting customer-specific financial information.
- Maintaining safe financial workflow boundaries.
- Operating on consumer-grade computer hardware.

---

## 2. Key Features

### Artificial Intelligence and Machine Learning

- Multilingual financial intent classification.
- Word-level and character-level TF-IDF features.
- Linear Support Vector Machine model.
- Confidence-aware prediction acceptance.
- Out-of-scope query detection.
- Rule-based protection for sensitive financial intents.
- Independent model evaluation.
- Graceful clarification and fallback handling.

### Speech-to-Text

- Faster-Whisper multilingual speech recognition.
- CPU-based INT8 inference.
- Local speech recognition model.
- Microphone audio-quality validation.
- Transcription confirmation.
- Hallucination and unsafe-transcription screening.
- Automatic text-input fallback.

### Knowledge Retrieval

- Structured financial knowledge base.
- TF-IDF vectorization.
- Cosine similarity retrieval.
- Intent-filtered document selection.
- Multilingual response generation.
- Knowledge-source traceability.
- Safe handling of unsupported enquiries.

### Financial Services

- Personal loan information.
- Gold loan information.
- Loan eligibility guidance.
- Loan document requirements.
- Interest-rate information.
- EMI calculation.
- Payment due-date enquiries.
- Loan and EMI status enquiries.
- Outstanding loan balance enquiries.
- Loan foreclosure information.
- Complaint registration.
- Human assistance routing.

### Customer Verification and Safety

- Synthetic customer identity verification.
- Session-based authentication.
- Authentication expiry management.
- Customer-account isolation.
- Confirmation before sensitive workflows.
- Cancellation and logout support.
- Controlled complaint database writes.
- Disabled real financial transactions.
- Protection of private information from online TTS.

### Multilingual Text-to-Speech

- Natural-sounding neural speech using Edge TTS.
- English, Hindi and Bengali voice support.
- Neural-only speech; private or unapproved responses remain text-only.
- Approved public-response audio caching.
- Text fallback when speech services are unavailable.

---

## 3. Technology Stack

| Category | Technology |
|---|---|
| Programming language | Python |
| Environment management | uv |
| Machine learning | Scikit-learn |
| NLP | TF-IDF, Linear SVM |
| Numerical processing | NumPy, SciPy |
| Speech recognition | Faster-Whisper |
| Inference optimization | CTranslate2 INT8 |
| Audio recording | SoundDevice |
| Audio processing | SoundFile, PyAV |
| Neural text-to-speech | Edge TTS |
| Speech fallback | Text only (no offline speech engine) |
| Database | SQLite |
| Knowledge base | JSON |
| Testing | Pytest |
| Code quality | Ruff |
| Development environment | Antigravity IDE |
| Operating system | Windows |

---

## 4. System Architecture

```mermaid
flowchart TD
    A[Customer] --> B{Input mode}
    B -->|Voice| C[Audio recorder]
    B -->|Text| E[Unified input handler]
    C --> D[Faster-Whisper and STT safety]
    D --> E
    E --> F[Intent classification]
    F --> G[Business orchestrator]
    G --> H{Request type}
    H -->|General information| I[Knowledge retrieval]
    H -->|Account enquiry| J[Customer verification]
    H -->|Financial calculation| K[Financial workflow]
    J --> L[(Synthetic SQLite database)]
    K --> M[Validation and confirmation]
    I --> N[Response generation]
    L --> N
    M --> N
    N --> O{Speech privacy policy}
    O -->|Approved public content| P[Neural TTS and cache]
    O -->|Private or unavailable speech| Q[Text only]
    P --> R[Customer response]
    Q --> R
```

---

## 5. Machine Learning Development

The intent classification model was developed through
multiple experimental versions.

### Development stages

- V1.0: Baseline intent classification.
- V2.0: Dataset expansion and augmentation.
- V2.1: Confidence-based acceptance and fallback.
- V2.2: Semantic dataset expansion and nested validation.

### Final dataset

| Metric | Value |
|---|---:|
| Original baseline dataset | 225 samples |
| Expanded V2.0 base dataset | 360 samples |
| Experimental augmented V2.0 dataset | 2,250 samples |
| Final V2.2 base dataset | 900 samples |
| Development split | 810 samples |
| Legacy held-out split | 90 samples |
| Independent challenge dataset | 90 samples |
| Supported intent classes | 15 |
| Supported languages | 3 |
| Samples per language in V2.2 | 300 |

The final V2.2 base dataset contains balanced synthetic
examples across the supported intent classes and languages.

The augmented V2.0 dataset was used during experimentation.
It should not be confused with the final V2.2 training split.

### Final intent classification results

| Evaluation metric | Result |
|---|---:|
| Nested out-of-fold accuracy | 74.69% |
| Legacy held-out accuracy | 83.33% |
| Legacy held-out macro F1 | 83.64% |
| Independent challenge accuracy | 75.56% |
| Independent challenge macro F1 | 72.56% |
| Accepted prediction accuracy | 91.80% |
| Prediction coverage | 67.78% |
| Independent challenge accepted predictions | 61 |
| Correct accepted predictions | 56 |
| Fallback predictions | 29 |

The confidence-aware acceptance strategy prioritizes
reliable predictions while allowing uncertain requests
to enter clarification or fallback workflows.

Accepted prediction accuracy applies only to the accepted
subset and is not the overall model accuracy.

---

## 6. Speech Recognition

FinVoice AI uses the Faster-Whisper Base model for local
multilingual speech recognition.

### Configuration

| Parameter | Configuration |
|---|---|
| Model | Faster-Whisper Base |
| Device | CPU |
| Compute type | INT8 |
| Audio sample rate | 16,000 Hz |
| Audio channels | Mono |
| Supported languages | English, Hindi, Bengali |
| Maximum controlled recording attempts | 3 |

### Safety pipeline

1. Capture microphone input.
2. Validate audio quality.
3. Generate transcription candidates.
4. Evaluate candidate safety and agreement.
5. Request customer confirmation.
6. Accept confirmed speech or request clarification.
7. Switch to typed input when voice attempts are exhausted.

Speech recognition performance varies with language,
pronunciation, recording quality and environmental noise.

The current prototype does not claim production-level
multilingual speech-recognition accuracy.

---

## 7. Knowledge-Grounded Financial Responses

The knowledge base contains 13 structured financial
documents covering the supported financial information topics.

The retrieval system combines:

- Word-level TF-IDF.
- Character-level TF-IDF.
- Cosine similarity.
- Intent-aware retrieval.
- Multilingual intent-based lookup.

Responses are grounded in approved knowledge-base content.

For private account information, the system requires
customer verification before accessing the relevant
synthetic account record.

The assistant does not use a generative large language
model or a paid LLM API.

---

## 8. Financial Business Logic

The financial workflow system includes:

- Structured customer verification.
- Loan information retrieval.
- Outstanding balance retrieval.
- Payment status retrieval.
- Payment due-date retrieval.
- Validated EMI calculations.
- Complaint registration after confirmation.
- Session expiry and logout.
- Workflow cancellation.
- Restrictions on unauthorized operations.

All customer and loan records used in this project are
synthetic demonstration records.

The assistant does not initiate loan disbursement,
money transfers or real payment transactions.

---

## 9. Multilingual Voice Synthesis

Natural-sounding public responses are generated through
Edge TTS using the following configured voices:

| Language | Neural voice |
|---|---|
| English | en-IN-NeerjaNeural |
| Hindi | hi-IN-SwaraNeural |
| Bengali | bn-IN-TanishaaNeural |

The audio caching system stores only approved public
response content.

Private, customer-specific and unapproved responses are displayed
as text only. No private content is synthesized or cached.
If neural synthesis or playback fails, the response stays available
as text. No robotic speech backend is used.

Online neural speech requires internet connectivity.

---

## 10. Performance Optimization

The application includes:

- Reusable speech recognition initialization.
- Local INT8 inference.
- Sparse TF-IDF indexing.
- Approved public-response audio caching.
- SHA-256-based cache identification.
- Network and playback fallback handling.
- Separate speech and non-speech timing measurements.

### Example live benchmark

The following historical results were obtained from an approved
18-test live performance evaluation before the V1.1.0 upgrade.
They are not a fresh latency benchmark for this release.

| Language | Cold processing | Cached processing | Reduction |
|---|---:|---:|---:|
| English | 12.71s | 10.91s | 14.23% |
| Hindi | 22.68s | 21.44s | 5.46% |
| Bengali | 22.33s | 20.91s | 6.33% |
| Combined | 57.73s | 53.26s | 7.73% |

Cached synthesis time was reported as zero seconds
for all three tested languages.

The total processing duration includes audio playback.
Actual performance depends on hardware, connectivity
and spoken-response length.

---

## 11. Project Structure

Selected important files and directories:

```text
FinVoice-AI/
├── data/
│   └── finvoice.db
├── knowledge_base/
│   └── financial_kb.json
├── models/
│   ├── v2.2/
│   └── stt/
│       └── base/
├── src/
│   ├── prepare_dataset.py
│   ├── prepare_dataset_v22.py
│   ├── prepare_database.py
│   ├── train_model_v22.py
│   ├── intent_classifier.py
│   ├── audio_recorder.py
│   ├── speech_to_text_v131.py
│   ├── stt_safety_v13.py
│   ├── controlled_recording.py
│   ├── input_handler.py
│   ├── input_pipeline.py
│   ├── knowledge_loader.py
│   ├── knowledge_retriever.py
│   ├── response_generator.py
│   ├── database_service.py
│   ├── customer_verification.py
│   ├── emi_calculator.py
│   ├── payment_service.py
│   ├── loan_service.py
│   ├── complaint_service.py
│   ├── session_memory.py
│   ├── business_orchestrator.py
│   ├── account_intent_router.py
│   ├── financial_workflow_router.py
│   ├── integrated_assistant.py
│   ├── text_to_speech.py
│   ├── financial_text_normalizer.py
│   ├── normalized_tts.py
│   ├── application_config.py
│   ├── finvoice_application.py
│   ├── conversation_manager.py
│   ├── interactive_assistant.py
│   ├── optimized_assistant.py
│   ├── evaluate_end_to_end.py
│   └── run_final_regression.py
├── tests/
├── reports/
├── audio/
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## 12. System Requirements

### Tested development environment

- Windows operating system.
- Python 3.12.10.
- AMD Ryzen 5 4600H processor.
- 6 CPU cores and 12 logical processors.
- Approximately 7.42 GB of usable RAM.
- Microphone and speaker support.
- Internet connectivity for online neural TTS.

The current implementation uses CPU-based STT inference
and does not require an NVIDIA CUDA GPU.

---

## 13. Installation and Setup

### Prerequisites

- Python.
- uv package manager.
- Microphone and speakers.
- Internet connectivity for online speech and initial
  model downloads.

Navigate to the project directory.

```powershell
Set-Location D:\FinVoice-AI
```

Install the Python dependencies from the lock file.

```powershell
uv sync --locked
```

Verify the Python environment.

```powershell
uv run python --version
```

### Required local assets

The application requires the trained intent model,
Faster-Whisper model, financial knowledge base and
synthetic SQLite database.

A newly cloned repository must restore or regenerate any
required assets that are not distributed with the source
code.

The dependency installation command alone does not
recreate these assets.

---

## 14. Running the Application

### Interactive assistant

```powershell
uv run python -u src/optimized_assistant.py
```

### Text-only input mode

```powershell
uv run python -u src/optimized_assistant.py --input-mode text
```

### Voice input mode

```powershell
uv run python -u src/optimized_assistant.py --input-mode voice
```

### Muted mode

```powershell
uv run python -u src/optimized_assistant.py --input-mode text --mute
```

### Offline text-only mode

```powershell
uv run python -u src/optimized_assistant.py --offline
```

No speech is played in offline mode, including cached audio.

### Private text-only policy

```powershell
uv run python -u src/optimized_assistant.py --private-text-only
```

Private text-only output is always enforced in V1.1.0; this flag is
retained for backwards compatibility.

---

## 15. Example Financial Queries

### English

- What is the interest rate for a personal loan?
- When is my next EMI payment due?
- What documents are required for a loan?
- I want to check my outstanding loan balance.
- I want to register a complaint.

### Hindi

- पर्सनल लोन की ब्याज दर क्या है?
- मेरी अगली ईएमआई कब देनी है?
- लोन के लिए कौन से दस्तावेज चाहिए?
- मुझे शिकायत दर्ज करनी है।

### Bengali

- আমার ঋণের সুদের হার কত?
- আমার পরবর্তী কিস্তি কবে দিতে হবে?
- গোল্ড লোন কী?
- আমি অভিযোগ জানাতে চাই।

Customer-specific information requires successful
verification using the configured synthetic credentials.

---

## 16. Interactive Commands

| Command | Description |
|---|---|
| /help | Display available commands |
| /lang en | Switch to English |
| /lang hi | Switch to Hindi |
| /lang bn | Switch to Bengali |
| /lang auto | Automatic language selection |
| /text | Switch to text input |
| /voice | Switch to voice input |
| /menu | Display the input-mode menu |
| /cancel | Cancel the current workflow |
| /logout | Clear customer authentication |
| /exit | Terminate the session |
| /quit | Alternative session termination command |

---

## 17. Automated Testing

Run the Python test suite:

```powershell
uv run pytest tests -q
```

Run the complete regression without live neural speech:

```powershell
uv run python -u src/run_final_regression.py
```

Run the complete regression including live neural speech:

```powershell
uv run python -u src/run_final_regression.py --live
```

### Neural-only TTS verification (V1.1.0)

| Evaluation | Passed |
|---|---:|
| Neural environment | 3/3 |
| Neural TTS service | 18/18 |
| Integrated TTS evaluation (82 automated + 18 live/policy checks) | 100/100 |
| Full pytest suite | 440/440 |

All three public voices passed user listening and financial pronunciation
checks. Private samples in all three languages produced text only.
These suites overlap; counts must not be added as unique tests.

### Final verified regression results

| Evaluation suite | Passed | Total |
|---|---:|---:|
| Legacy backend regression | 949 | 949 |
| Application unit tests | 103 | 103 |
| Multilingual conversation management | 6 | 6 |
| Interactive assistant | 12 | 12 |
| Muted performance optimization | 12 | 12 |
| End-to-end evaluation | 106 | 106 |
| Live performance optimization | 18 | 18 |
| Total | 1,206 | 1,206 |

### Final validation summary

- Approved suites: 7/7
- Passed test executions: 1,206
- Failed tests: 0
- Skipped tests: 0
- Regression pass rate: 100%
- Total execution time: 292.20 seconds (V1.1.0 live regression)
- Original database unchanged: Yes
- Isolated baseline database unchanged: Yes
- Prototype approved: Yes
- Production deployment approved: No

The total represents regression test executions across
multiple suites and can include overlapping test coverage.

It does not represent 1,206 unique test scenarios or
100% machine learning predictive accuracy.

The final regression report is generated at:

```text
reports/application/final_unified_regression_report.json
```

---

## 18. Privacy and Safety

FinVoice AI applies the following prototype safeguards:

- Synthetic demonstration data only.
- Customer verification before private account access.
- Authentication expiry.
- Customer session isolation.
- Confirmation before sensitive operations.
- Read-only account information retrieval.
- Controlled complaint registration.
- No real payment or financial transaction execution.
- Restricted online speech content.
- Private and unapproved speech content always stays text-only.
- Approved public-content-only audio caching.
- Isolated regression testing.
- Database integrity validation.

These safeguards demonstrate application-level safety
principles but do not constitute a production security
audit or financial-sector compliance certification.

---

## 19. Current Limitations

- Intent recognition accuracy is limited by the size and
  diversity of the synthetic training dataset.
- Certain financial intent classes require improved
  discrimination and additional training examples.
- Hindi and Bengali speech recognition requires broader
  real-world audio evaluation.
- Neural TTS requires an internet connection.
- If online speech is disabled or unavailable, responses use text only.
- Audio playback contributes substantially to total
  response duration.
- No real banking API integration.
- No production identity verification service.
- No production-scale concurrency or deployment testing.
- No formal financial compliance certification.
- No production security audit.

---

## 20. Future Enhancements

- Larger multilingual financial intent datasets.
- Real-world speech-recognition datasets.
- Advanced multilingual transformer classifiers.
- Improved out-of-scope detection.
- Streaming speech recognition.
- Voice activity detection and endpointing improvements.
- Streaming neural text-to-speech.
- Natural multi-turn conversation improvements.
- REST API integration.
- Secure production authentication.
- Database migration and scalability improvements.
- Monitoring and observability.
- Docker-based deployment.
- Web-based customer-service interface.
- Formal security and privacy assessment.

---

## 21. Project Author

**Saikat Chakraborty**

B.Tech in Computer Science and Engineering
(Artificial Intelligence and Machine Learning)

Project domains:

- Artificial Intelligence
- Machine Learning
- Natural Language Processing
- Speech AI
- Financial Technology
- Python Application Engineering

---

## 22. Disclaimer

FinVoice AI is an educational and engineering portfolio
project built using synthetic financial records.

It must not be used for real lending decisions,
customer account operations, financial transactions
or personalized financial advice.

The project is not affiliated with any bank,
financial institution or commercial financial service.

**FinVoice AI V1.1.0 — Neural-only Multilingual Financial Voice
Assistant Prototype**
---
## Technical Documentation
- [System Architecture](docs/ARCHITECTURE.md)
- [Machine Learning Model Card](docs/MODEL_CARD.md)
- [Dataset Card](docs/DATASET_CARD.md)
- [Performance and Evaluation Report](docs/EVALUATION.md)
- [Installation and Execution Guide](docs/INSTALLATION.md)
- [Application Demonstration Guide](docs/DEMO_GUIDE.md)
- [Release Notes](CHANGELOG.md)
- [Verified Evaluation Evidence](docs/RELEASE_EVIDENCE.json)
- [Final Project Completion Report](docs/PROJECT_COMPLETION_REPORT.md)
