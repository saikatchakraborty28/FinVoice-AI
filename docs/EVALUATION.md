
# FinVoice AI — Performance and Evaluation Report

## Document Information

| Parameter | Value |
|---|---|
| Project | FinVoice AI |
| Project release version | 1.1.0 |
| Intent model version | V2.2 |
| Document version | 1.1 |
| Developer | Saikat Chakraborty |
| Evaluation status | Completed |
| Prototype approval | Approved |
| Production approval | Not approved |

---

## 1. Executive Summary

FinVoice AI was evaluated through machine learning
experiments, independent classification challenges,
speech-recognition tests, knowledge retrieval
evaluation, financial workflow testing, multilingual
speech evaluation and unified regression testing.

### Key Engineering Results

| Metric | Result |
|---|---:|
| Independent intent classification accuracy | 75.56% |
| Independent macro F1 score | 72.56% |
| Accepted prediction accuracy | 91.80% |
| Prediction coverage | 67.78% |
| Knowledge retrieval smoke tests | 11/11 |
| Response generation evaluation | 55/55 |
| Final regression test executions | 1,206 |
| Final regression tests passed | 1,206 |
| Final regression pass rate | 100% |
| Failed regression tests | 0 |
| Approved regression suites | 7/7 |

The software regression pass rate is distinct from
machine learning predictive accuracy.

---

## 2. Evaluation Environment

### Hardware

| Component | Configuration |
|---|---|
| Laptop | ASUS TUF Gaming A17 |
| Processor | AMD Ryzen 5 4600H |
| CPU cores | 6 |
| Logical processors | 12 |
| Available physical RAM reported | 7.42 GB |
| STT inference | CPU |
| STT compute type | INT8 |
| Audio input | Realtek microphone array |
| Operating system | Windows |

### Software

- Python 3.12.10.
- uv dependency management.
- Scikit-learn.
- Faster-Whisper.
- CTranslate2.
- SQLite.
- Edge TTS.
- SoundDevice.
- SoundFile.
- Pytest.
- Ruff.

The project does not require a dedicated NVIDIA CUDA
GPU for its configured speech recognition pipeline.

---

## 3. Evaluation Methodology

The evaluation strategy includes:

1. Dataset quality validation.
2. Baseline model evaluation.
3. Hyperparameter selection.
4. Group-aware validation.
5. Nested cross-validation.
6. Held-out classification evaluation.
7. Independent synthetic challenge evaluation.
8. Speech recognition comparison.
9. Input validation testing.
10. Knowledge retrieval testing.
11. Response generation testing.
12. Financial workflow testing.
13. Authentication and session testing.
14. Multilingual speech evaluation.
15. Performance benchmarking.
16. End-to-end integration testing.
17. Final unified regression testing.

Each evaluation category measures a different
aspect of application performance.

---

## 4. Machine Learning Development Evaluation

### Dataset Evolution

| Version | Base examples | Experimental augmented total |
|---|---:|---:|
| V1.0 | 225 | — |
| V2.0 | 360 | 2,250 |
| V2.2 | 900 | — |

The final V2.2 dataset contains 900 base examples,
with 810 development examples and 90 legacy
held-out examples.

The V2.0 augmented dataset was an earlier experiment
and is not the final V2.2 training dataset.

### Engineering Findings

- Increasing synthetic augmentation volume did
  not guarantee stronger independent generalization.
- Semantic diversity was prioritized in V2.2.
- Confidence-aware prediction improved the
  reliability of accepted classifications.
- Uncertain queries require clarification or fallback.
- Sensitive financial workflows require independent
  business authorization.

---

## 5. Nested Cross-Validation

| Fold | Accuracy | Macro F1 |
|---|---:|---:|
| Outer fold 1 | 76.30% | 75.69% |
| Outer fold 2 | 74.81% | 73.79% |
| Outer fold 3 | 72.96% | 71.81% |

Overall nested out-of-fold accuracy: 74.69%.

The results indicate variation across different
development and validation splits.

Nested validation provides a stronger evaluation
foundation than evaluating hyperparameter tuning
and final performance on the same data split.

---

## 6. Held-Out Model Evaluation

| Metric | Result |
|---|---:|
| Legacy held-out samples | 90 |
| Accuracy | 83.33% |
| Macro F1 score | 83.64% |

These results describe the historical held-out
evaluation and are reported separately from the
independent challenge evaluation.

---

## 7. Independent Challenge Evaluation

| Metric | Result |
|---|---:|
| Total samples | 90 |
| Overall classification accuracy | 75.56% |
| Macro F1 score | 72.56% |
| Accepted predictions | 61 |
| Correct accepted predictions | 56 |
| Incorrect accepted predictions | 5 |
| Fallback predictions | 29 |
| Prediction coverage | 67.78% |
| Accepted prediction accuracy | 91.80% |
| Correct-and-accepted share | 62.22% |

### Acceptance Calculations

Accepted accuracy:

56 / 61 = 91.80%

Prediction coverage:

61 / 90 = 67.78%

Correct-and-accepted share:

56 / 90 = 62.22%

### Interpretation

The model does not automatically accept every
prediction.

The confidence-aware pipeline reduces the number
of uncertain classifications passed to downstream
application workflows.

The accepted prediction accuracy of 91.80% does
not mean that 91.80% of all customer queries
are correctly classified.

---

## 8. Model Weakness Analysis

Independent evaluation revealed weaknesses in
selected financial intent classes.

The raw model showed limited discrimination for
payment-due and out-of-scope requests.

The application therefore includes deterministic
rules and safe workflow restrictions to supplement
the learned classification model.

Additional development priorities include:

- Larger semantic training datasets.
- Harder negative examples.
- Better out-of-scope coverage.
- Improved multilingual generalization.
- Confidence calibration.
- Real-world speech transcription robustness.

The deterministic safety layer does not eliminate
the underlying model limitations.

---

## 9. Speech Recognition Evaluation

### Model Configuration

| Parameter | Value |
|---|---|
| Speech model | Faster-Whisper Base |
| Compute type | INT8 |
| Device | CPU |
| Audio sample rate | 16 kHz |
| Audio channels | Mono |
| Model storage size reported | 141.03 MB |
| Supported languages | English, Hindi, Bengali |

### Historical Single-Recording Comparison

Reference sentence:

"When is my next EMI payment due?"

| STT configuration | WER | Real-time factor |
|---|---:|---:|
| V1.0 baseline | 28.57% | 0.4539 |
| V1.1 automatic | 100.00% | 1.8807 |
| V1.1 specified English | 0.00% | 0.2671 |
| V1.2 automatic | 0.00% | 0.7107 |
| V1.2 specified English | 0.00% | 0.2124 |

The comparison demonstrates improvement on one
controlled English recording.

It does not establish general speech-recognition
accuracy across all customers or languages.

### STT Metric Definitions

Word Error Rate:

WER = (Substitutions + Deletions + Insertions)
      / Reference word count

Character Error Rate:

CER = (Character substitutions + Deletions
      + Insertions) / Reference character count

Real-Time Factor:

RTF = Processing time / Audio duration

An RTF below 1.0 indicates that transcription
processing is faster than the recorded audio
duration for the measured sample.

---

## 10. Speech Recognition Safety Evaluation

Later STT experiments introduced enhanced
transcription safety and dual-pass comparison.

The final controlled speech pipeline includes:

- Audio quality validation.
- Transcription candidate comparison.
- Repetitive hallucination rejection.
- Language-script consistency checks.
- Segment quality validation.
- Customer confirmation.
- Controlled recording retries.
- Text fallback.

### Automated Safety Testing

| Evaluation | Passed |
|---|---:|
| Initial STT safety evaluation | 10/10 |
| Enhanced STT safety V1.3 tests | 35/35 |
| STT V1.3.1 tests | 17/17 |

Some real recordings produced incorrect or
incomplete transcriptions despite passing
individual quality checks.

Dual-pass agreement does not guarantee that
a transcription is correct.

Customer confirmation and typed fallback
remain important parts of the final prototype.

Production-level multilingual STT accuracy has
not been established.

---

## 11. Unified Input Pipeline Evaluation

The unified input pipeline connects voice or text
input with financial intent classification.

| Evaluation | Result |
|---|---:|
| Input pipeline tests | 69/69 |
| Intent classifier tests | 76/76 |
| Enhanced STT safety tests | 35/35 |
| STT V1.3.1 tests | 17/17 |
| Historical integration total | 197/197 |

The evaluated input pipeline includes:

- Invalid text handling.
- Multilingual language detection.
- Unsupported input rejection.
- Voice confirmation requirements.
- Microphone failure handling.
- Typed fallback.
- Rejected input restrictions.
- Financial execution restrictions.

These historical totals are not additional
independent tests to be added to the final
regression total.

---

## 12. Knowledge Base and Retrieval Evaluation

| Metric | Result |
|---|---:|
| Knowledge documents | 13 |
| Unique document identifiers | 13 |
| Financial knowledge intent coverage | 100% |
| Duplicate document identifiers | 0 |
| Retrieval smoke tests | 11/11 |
| Response generation tests | 55/55 |

### Response Generation Language Coverage

| Language | Passed | Total |
|---|---:|---:|
| English | 21 | 21 |
| Hindi | 17 | 17 |
| Bengali | 17 | 17 |
| Total | 55 | 55 |

The evaluation validates the tested retrieval,
response construction and language scenarios.

It does not guarantee correct answers to every
possible financial question.

---

## 13. Financial Business Logic Evaluation

The financial service layer was evaluated through
dedicated module-level tests.

| Service | Historical passed tests |
|---|---:|
| Database service | 14/14 |
| Customer verification | 22/22 |
| EMI calculator | 39/39 |
| Payment service | 34/34 |
| Loan service | 40/40 |
| Complaint service | 41/41 |
| Session memory | 75/75 |
| Financial input validation | 102/102 |
| Business orchestrator initialization | 39/39 |
| Account intent router | 61/61 |
| Financial workflow router | 61/61 |
| Integrated financial assistant | 42/42 |
| Business edge cases, final version | 42/42 |

These results originate from the historical
Task 06 unified regression evaluation.

The evaluated payment service provides information
retrieval and does not execute real payments.

---

## 14. Financial Safety Evaluation

The evaluated safety scenarios include:

- Unverified account access restrictions.
- Correct customer-account isolation.
- Separate session authentication.
- Authentication expiry.
- Logout-based credential clearing.
- Invalid financial input rejection.
- Cancellation of pending workflows.
- Explicit confirmation requirements.
- Complaint insertion restrictions.
- Unsupported transaction blocking.
- Terminated session restrictions.

### Database Integrity

The final unified regression confirms:

| Validation | Result |
|---|---|
| Original database unchanged | Passed |
| Isolated baseline database unchanged | Passed |
| Isolated workspace used | Yes |
| Financial transactions enabled | No |
| Synthetic demonstration mode | Yes |

These results validate the tested application
safeguards and do not constitute a formal
production security certification.

---

## 15. Multilingual Neural Speech Evaluation

The prototype uses natural-sounding Edge TTS
voices for approved public responses.

| Language | Configured voice |
|---|---|
| English | en-IN-NeerjaNeural |
| Hindi | hi-IN-SwaraNeural |
| Bengali | bn-IN-TanishaaNeural |

The V1.1.0 neural-only evaluation recorded:

| Evaluation | Passed | Total |
|---|---:|---:|
| Neural environment | 3 | 3 |
| TTS service (including privacy and failure checks) | 18 | 18 |
| Financial normalization and TTS unit checks | 82 | 82 |
| Integrated TTS live/policy checks | 18 | 18 |
| Integrated TTS combined | 100 | 100 |
| Full pytest suite | 440 | 440 |

These counts overlap. The private sample checks verified no cloud
synthesis or playback; private information is displayed as text.
The service checks also validated text-only fallback when neural synthesis
times out or online speech is disabled.

### V1.1.0 environment synthesis measurements

| Language | Synthesis time | Audio duration |
|---|---:|---:|
| English | 1.490s | 5.640s |
| Hindi | 3.256s | 7.488s |
| Bengali | 2.096s | 6.768s |

Average measured environment synthesis time: 2.281s.
The integrated evaluator wall-clock duration (357.8914s) includes human
confirmation waiting time; it is not a synthesis latency measurement.
All three public sample listening checks were confirmed by the developer.

The final application regression also includes
an 18-test live performance evaluation, with
all tests passing.

Neural speech evaluation verifies the tested
speech synthesis, playback, language and safety
conditions.

It is not a formal human-rated speech quality
or mean opinion score evaluation.

---

## 16. TTS Cache Performance Benchmark

### Benchmark Methodology

Cold processing refers to public-response
generation without an existing matching
cached audio entry.

Warm processing refers to the same approved
public response using cached audio.

The benchmark records:

- Initialization time.
- Speech synthesis time.
- Audio playback time.
- Non-speech processing time.
- Total processing time.
- Cache-hit status.

### Recorded Live Benchmark

The following measurements originate from an
approved 18/18 live benchmark report preceding
the final corrected unified regression run.

| Language | Cold total | Warm total | Reduction |
|---|---:|---:|---:|
| English | 12.714560s | 10.905627s | 14.23% |
| Hindi | 22.682412s | 21.443072s | 5.46% |
| Bengali | 22.328043s | 20.914630s | 6.33% |
| Combined | 57.725015s | 53.263329s | 7.73% |

Combined latency reduction:

(57.725015 - 53.263329) / 57.725015 x 100

= 7.73%

These historical benchmark values are not claimed
to be the measurements from the final corrected
unified regression run.

---

## 17. Neural Speech Synthesis Time

| Language | Cold synthesis | Cached synthesis |
|---|---:|---:|
| English | 1.318081s | 0.000000s |
| Hindi | 1.229548s | 0.000000s |
| Bengali | 1.400081s | 0.000000s |

The cached responses required no repeated
neural synthesis in the measured benchmark.

The three tested warm requests reported
successful cache hits.

Audio playback time remains part of the total
processing duration.

---

## 18. Non-Speech Processing Performance

### Historical Live Benchmark

| Language | Cold non-speech | Warm non-speech |
|---|---:|---:|
| English | 0.159642s | 0.045017s |
| Hindi | 0.042585s | 0.042879s |
| Bengali | 0.043021s | 0.043679s |

The non-speech processing value is an aggregate
measurement.

It must not be interpreted as standalone
ML inference latency.

Application initialization is measured separately.

### Benchmark Limitations

- Small benchmark sample count.
- Network-dependent online speech generation.
- Variation in spoken-response duration.
- Consumer-grade laptop hardware.
- No production-scale concurrent workload.
- No comprehensive latency percentile analysis.

---

## 19. Application Unit Testing

The final application unit test suite contains
103 test executions.

| Test module | Passed |
|---|---:|
| test_application_config | 21 |
| test_finvoice_application | 20 |
| test_conversation_manager | 22 |
| test_interactive_assistant | 22 |
| test_optimized_assistant | 18 |
| Total | 103 |

All 103 application unit tests passed in the
final unified regression.

---

## 20. End-to-End Evaluation

The final end-to-end evaluation passed all
106 test executions.

The evaluated areas include:

- Application initialization.
- Multilingual interaction.
- Financial information response generation.
- Protected account verification.
- Financial calculation workflows.
- Complaint workflow handling.
- Cancellation and logout.
- Session termination.
- Speech cache safety.
- Database integrity.

Live neural speech is additionally evaluated
through the separate live performance suite.

---

## 21. Final Unified Regression Results

| Evaluation suite | Expected | Passed | Failed | Time |
|---|---:|---:|---:|---:|
| Legacy backend regression | 949 | 949 | 0 | 79.528493s |
| Application unit tests | 103 | 103 | 0 | 6.330157s |
| Conversation management | 6 | 6 | 0 | 7.054998s |
| Interactive assistant | 12 | 12 | 0 | 7.427255s |
| Muted performance optimization | 12 | 12 | 0 | 13.710792s |
| End-to-end evaluation | 106 | 106 | 0 | 46.296039s |
| Live performance optimization | 18 | 18 | 0 | 131.1348s |
| Total | 1,206 | 1,206 | 0 | — |

### Final Regression Summary

| Parameter | Value |
|---|---:|
| Total evaluation suites | 7 |
| Approved suites | 7 |
| Failed suites | 0 |
| Expected test executions | 1,206 |
| Actual test executions | 1,206 |
| Passed | 1,206 |
| Failed | 0 |
| Skipped | 0 |
| Pass rate | 100% |
| Total wall-clock execution time | 292.199127s |

The total execution time includes isolated
workspace preparation and regression orchestration.

The test execution count can include overlapping
tests and is not a count of unique scenarios.

---

## 22. Regression Failure Resolution

An earlier final regression run identified two
configuration issues.

| Issue | Initial result | Final result |
|---|---|---|
| Backend test count | Expected 867, actual 949 | Expected and actual 949 |
| Conversation evaluator | Incorrect script path | Corrected entry point |
| Approved suites | 5/7 | 7/7 |
| Passed executions | 1,200 | 1,206 |
| Final approval | False | True |

The additional 82 automated tests were verified
through pytest collection.

The missing conversation evaluator was corrected
to invoke the existing conversation_manager.py
entry point.

No model retraining was required to resolve these
regression configuration issues.

---

## 23. Reproducing the Evaluation

### Run the unit tests

```powershell
uv run pytest tests -q
```

### Run the complete automated regression

```powershell
uv run python -u src/run_final_regression.py
```

### Run the complete regression with live speech

```powershell
uv run python -u src/run_final_regression.py --live
```

The live evaluation requires network connectivity
and an available audio output device.

Required local model and data assets must be
available before running the evaluation.

---

## 24. Report Artifacts

The final regression report is generated at:

reports/application/final_unified_regression_report.json

The live benchmark report is generated at:

reports/application/final_live_benchmark_report.json

The final unified regression report is the
authoritative source for the final suite counts,
approval status and regression execution time.

Performance benchmark measurements should
always be associated with their individual
evaluation runs.

---

## 25. Overall Engineering Assessment

| Component | Evaluation outcome |
|---|---|
| Dataset preparation | Completed |
| Model development | Completed |
| Independent ML evaluation | Completed |
| Local speech recognition | Integrated |
| Transcription safeguards | Passed tested scenarios |
| Knowledge retrieval | Passed tested scenarios |
| Financial business services | Passed tested scenarios |
| Authentication and isolation | Passed tested scenarios |
| Multilingual neural speech | Passed live evaluation |
| Performance optimization | Passed |
| Application unit testing | Passed |
| End-to-end regression | Passed |
| Database integrity | Verified |
| Prototype readiness | Approved |
| Production readiness | Not approved |

---

## 26. Future Evaluation Requirements

Before any production deployment, additional
evaluation would be required for:

- Representative real-world multilingual data.
- Larger independent classification benchmarks.
- Per-intent precision, recall and F1 scores.
- Statistical confidence intervals.
- Real-world speech recognition accuracy.
- Regional accents and language diversity.
- Code-mixed speech recognition.
- Speech quality human evaluation.
- Peak-load performance.
- Concurrent customer sessions.
- Long-running application stability.
- Failure recovery and availability.
- Independent security assessment.
- Financial regulatory and privacy compliance.

---

## 27. Conclusion

FinVoice AI demonstrates a functional multilingual
financial customer-service prototype integrating
machine learning, speech recognition, structured
knowledge retrieval, financial workflow management
and neural speech synthesis.

The final software regression achieved 1,206
successful test executions across seven evaluation
suites with zero failures and zero skipped tests.

The independent ML challenge achieved 75.56%
overall accuracy and 91.80% accuracy among
accepted predictions at 67.78% coverage.

These results support the application's suitability
as a controlled educational and engineering
portfolio prototype.

They do not establish production banking readiness.

**Final Prototype Status: APPROVED**

**Production Deployment Status: NOT APPROVED**

**End of Performance and Evaluation Report**
