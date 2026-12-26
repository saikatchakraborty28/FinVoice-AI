
# FinVoice AI — Changelog

All notable project changes are documented here.

## Version 1.1.0 — Neural-Only Prototype Release

Validation date: 2026-12-10

Release status: Prototype approved; local Git tag pending.

### Changed

- Edge Neural TTS is the only speech backend for approved public content.
- English, Hindi and Bengali neural voices are retained.
- Private or unapproved responses, neural timeout, offline mode and
  playback failure remain text-only.
- The private text-only policy is mandatory; the existing CLI flag is
  retained for compatibility.
- Public neural audio caching and financial pronunciation normalization
  remain active for eligible speech.
- Environment diagnostics and TTS evaluators use the new policy.
- Older robotic speech fallback is removed from the application and
  legacy TTS validation scripts.
- Package version metadata is updated to 1.1.0; internal component
  and report schema versions may remain unchanged.

### Validation

| Metric | Result |
|---|---:|
| Full pytest suite | 440/440 |
| Neural environment | 3/3 |
| Neural TTS service | 18/18 |
| Integrated TTS evaluation | 100/100 |
| Unified regression suites | 7/7 |
| Final regression test executions | 1,206/1,206 |
| Failed or skipped final regression tests | 0 |
| Final regression time | 292.199127 seconds |

Original and isolated baseline financial databases remained unchanged.
Model V2.2 and existing predictive metrics are unchanged; no model
retraining was performed. Counts may overlap across suites.

The release remains a synthetic demonstration prototype. Real
financial transactions are disabled; production deployment is not approved.

---

## Version 1.0 — Prototype Release (Historical)

Release date: 2026-12-09

Release status: Prototype approved.

Production deployment: Not approved.

### Added

- Multilingual financial intent classification.
- English, Hindi and Bengali language support.
- Local Faster-Whisper speech recognition.
- CPU INT8 speech inference.
- Transcription quality and safety validation.
- Dual-pass transcription comparison.
- Customer confirmation of recognized speech.
- Unified voice and text input.
- Confidence-aware intent classification.
- Structured knowledge-base retrieval.
- Knowledge-grounded financial responses.
- Synthetic SQLite financial database.
- Customer verification.
- Customer-account isolation.
- Authentication expiry.
- Session and workflow management.
- Deterministic EMI calculation.
- Financial input validation.
- Loan and payment information retrieval.
- Controlled complaint registration.
- Multilingual neural text-to-speech.
- Offline speech and text fallback.
- Approved public-response audio caching.
- Interactive language switching.
- Cancellation, logout and exit commands.
- Automated integration and regression testing.

### Machine Learning

- Developed intent classifier versions V1.0,
  V2.0, V2.1 and V2.2.
- Expanded the final base dataset to 900 samples.
- Implemented word and character TF-IDF features.
- Selected a Linear SVM classifier.
- Implemented nested cross-validation.
- Added confidence-aware acceptance and fallback.

### Final Model Evaluation

| Metric | Result |
|---|---:|
| Independent challenge accuracy | 75.56% |
| Independent challenge macro F1 | 72.56% |
| Accepted prediction accuracy | 91.80% |
| Prediction coverage | 67.78% |

### Fixed

- Unsafe repetitive speech transcriptions.
- Language-script mismatches.
- Unconfirmed voice input handling.
- Authentication expiry enforcement.
- Customer session isolation.
- Multilingual logout and exit consistency.
- Audio cache test configuration.
- Final regression expected-count mismatch.
- Conversation evaluator entry-point mismatch.

### Performance

- Added approved public-response audio caching.
- Eliminated repeated synthesis for tested
  warm-cache requests.
- Recorded a 7.73% combined latency reduction
  in a historical live benchmark.
- Maintained text fallback when speech services
  were unavailable.

### Testing

| Metric | Result |
|---|---:|
| Evaluation suites | 7 |
| Passed test executions | 1,206 |
| Failed | 0 |
| Skipped | 0 |
| Regression success rate | 100% |
| Execution time | 282.50 seconds |

The original financial database and isolated
baseline database remained unchanged during
final regression.

### Documentation

- Professional project README.
- System architecture documentation.
- Machine learning model card.
- Dataset card.
- Performance and evaluation report.
- Installation and execution guide.
- Demonstration guide.
- Sanitized release evidence.
- Release notes.

### Known Limitations

- Synthetic dataset coverage.
- Limited real-world multilingual STT evaluation.
- Certain underperforming financial intent classes.
- Network dependency for online neural speech.
- No production banking integration.
- No production security certification.
- No production-scale load testing.
- Source-only distribution requires restoration
  or regeneration of excluded model artifacts.

### Release Approval

- Educational prototype: Approved.
- Engineering portfolio demonstration: Supported.
- Real financial transactions: Disabled.
- Production deployment: Not approved.

---

Future versions may introduce improved
multilingual transformer models, streaming
speech processing, API deployment and a
larger independently validated dataset.
