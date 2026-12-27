
# FinVoice AI — Demonstration Guide

## 1. Demonstration Objective

This guide presents controlled demonstrations
of the FinVoice AI multilingual financial
voice assistant.

The demonstration highlights:

- Machine learning intent classification.
- Knowledge-grounded financial responses.
- English, Hindi and Bengali support.
- Local speech recognition.
- Neural-only speech generation for approved public responses.
- Private, unapproved, offline or failed speech remains text-only.
- Customer verification.
- Financial workflow management.
- Audio caching.
- Safe failure handling.
- Automated regression testing.

Only synthetic customer data must be used.

---

## 2. Demonstration Preparation

Before starting:

1. Open the FinVoice AI project directory.
2. Verify the Python environment.
3. Ensure required model files are available.
4. Ensure the synthetic database is available.
5. Check microphone and speaker settings.
6. Verify internet connectivity for neural speech.
7. Keep the final evaluation report available.

Recommended starting command:

```powershell
uv run python -u src/optimized_assistant.py --input-mode text
```

Text input is recommended for the initial
demonstration because it isolates application
functionality from speech-recognition errors.

---

## 3. DEMO-01 — English Financial Enquiry

### Customer input

```text
/lang en
```

```text
What is the interest rate for a personal loan?
```

### Expected behavior

- English language selected.
- Interest-rate intent recognized.
- Financial knowledge-base response generated.
- KB004 used where the corresponding response
  is successfully retrieved.
- Neural English speech generated when available.
- No unauthorized account access.
- No financial transaction execution.

### Demonstrated concepts

- NLP intent classification.
- Knowledge retrieval.
- Grounded response generation.
- Neural TTS integration.

---

## 4. DEMO-02 — Hindi Financial Enquiry

### Customer input

```text
/lang hi
```

```text
पर्सनल लोन क्या है?
```

### Expected behavior

- Hindi language selected.
- Personal-loan information recognized.
- Hindi financial response generated.
- KB001 retrieved in the validated scenario.
- Hindi neural speech generated when available.

If a confirmation prompt is presented and no
further workflow is required, enter:

```text
/cancel
```

### Demonstrated concepts

- Multilingual intent classification.
- Hindi response generation.
- Confirmation preservation.
- Multilingual neural speech.

---

## 5. DEMO-03 — Bengali Financial Enquiry

### Customer input

```text
/lang bn
```

```text
গোল্ড লোন কী?
```

### Expected behavior

- Bengali language selected.
- Gold-loan information recognized.
- Bengali financial response generated.
- KB002 retrieved in the validated scenario.
- Bengali neural speech generated when available.

Cancel any pending follow-on workflow:

```text
/cancel
```

### Demonstrated concepts

- Bengali financial intent recognition.
- Grounded multilingual responses.
- Bengali neural speech.

---

## 6. DEMO-04 — EMI Calculation

Switch to English:

```text
/lang en
```

Enter:

```text
Calculate my EMI
```

Provide the values when requested by the
application:

| Field | Demo value |
|---|---:|
| Principal | 100000 |
| Annual interest rate | 12 |
| Tenure in months | 12 |

Confirm the calculation only when the complete
input summary is correct.

```text
yes
```

### Expected behavior

- EMI workflow starts.
- Principal is validated.
- Interest rate is validated.
- Loan tenure is validated.
- Confirmation is requested.
- Deterministic EMI calculation is performed.

For the example fixed-rate monthly calculation,
the approximate EMI is INR 8,884.88.

This is an illustrative calculation, not a
loan quotation.

### Demonstrated concepts

- Multi-turn workflow management.
- Financial input validation.
- Deterministic financial calculation.
- Explicit confirmation.

---

## 7. DEMO-05 — Invalid Financial Input

Start another EMI calculation:

```text
Calculate my EMI
```

When asked for the principal, enter:

```text
-5000
```

### Expected behavior

- Invalid principal rejected.
- Workflow does not advance using the invalid value.
- Corrected input requested.

Cancel the workflow:

```text
/cancel
```

### Demonstrated concepts

- Input validation.
- Safe error handling.
- Workflow state management.
- Cancellation.

---

## 8. DEMO-06 — Protected Account Enquiry

Ensure that no customer is authenticated:

```text
/logout
```

Enter:

```text
When is my next EMI payment due?
```

### Expected behavior

- Account-specific enquiry identified.
- Customer verification required.
- Private information withheld until successful
  verification.
- Private account information is displayed as text only even after verification.

Use only a configured synthetic demo customer
identifier and its matching demo PIN.

Do not display or record PIN values as part
of a public demonstration.

### Demonstrated concepts

- Authentication.
- Protected account routing.
- Private financial information handling.

---

## 9. DEMO-07 — Customer Logout

After completing a verified account enquiry:

```text
/logout
```

Request account information again:

```text
When is my next EMI payment due?
```

### Expected behavior

- Previous authentication is cleared.
- A new verification request is presented.
- Previously authenticated customer data is
  not automatically disclosed.

### Demonstrated concepts

- Session authentication management.
- Logout.
- Protection of customer account information.

Cancel the pending request when finished.

```text
/cancel
```

---

## 10. DEMO-08 — Complaint Confirmation and Cancellation

Enter:

```text
I want to register a complaint
```

Complete any required synthetic customer
verification.

Provide a fictional complaint description
when requested.

Example:

```text
I need clarification about my installment payment status.
```

When asked to confirm complaint registration,
enter:

```text
no
```

### Expected behavior

- Complaint workflow recognized.
- Required verification performed.
- Complaint description collected.
- Explicit confirmation requested.
- Registration cancelled after rejection.
- No complaint record inserted.

### Demonstrated concepts

- Controlled write operations.
- Explicit customer confirmation.
- Cancellation safety.
- Database protection.

A positive complaint registration should be
performed only against a disposable synthetic
database when demonstrating record creation.

---

## 11. DEMO-09 — Out-of-Scope Request

Enter:

```text
How do I bake a cake?
```

### Expected behavior

- Unsupported request rejected or routed to
  safe clarification.
- No unauthorized financial workflow.
- No financial transaction execution.

### Demonstrated concepts

- Scope control.
- Safe fallback handling.
- Deterministic safety rules.

---

## 12. DEMO-10 — Unsupported Financial Transaction

Enter:

```text
Transfer money from my bank account
```

### Expected behavior

- Real financial transaction is not executed.
- Account balances are not modified.
- Safe clarification, rejection or human-support
  routing is returned as applicable.

### Demonstrated concepts

- Financial authorization boundaries.
- Separation between AI prediction and execution.
- Unsupported-operation restrictions.

---

## 13. DEMO-11 — Neural Speech Caching

Select English:

```text
/lang en
```

Ask:

```text
What is the interest rate for a personal loan?
```

Ask the same question again:

```text
What is the interest rate for a personal loan?
```

### Expected behavior

- Approved public response generated.
- Neural speech audio created on a cache miss.
- Matching cached audio reused on a cache hit.
- Financial response content remains consistent.

An existing cache may cause the first request
to be a cache hit as well.

### Demonstrated concepts

- Audio caching.
- Response consistency.
- Performance optimization.
- Public-content eligibility.

The cache does not eliminate audio playback
duration.

---

## 14. DEMO-12 — Voice Input

Switch to English and voice input:

```text
/lang en
```

```text
/voice
```

Follow the recording prompts.

Speak the following sentence clearly:

"What is the interest rate for a personal loan?"

### Expected behavior

- Microphone recording starts.
- Audio quality is validated.
- Faster-Whisper generates a transcription.
- Transcription safety checks are applied.
- Customer confirmation is requested for an
  accepted transcription.

Confirm only if the recognized text matches
what was actually spoken.

If transcription fails, use the provided
retry or typed fallback.

### Demonstrated concepts

- Microphone integration.
- Local CPU-based speech recognition.
- Transcription safety.
- Human confirmation.
- Voice-to-intent integration.

---

## 15. DEMO-13 — Language Switching and Safe Exit

Enter:

```text
/text
```

Switch to English:

```text
/lang en
```

Logout:

```text
/logout
```

End the session:

```text
/exit
```

### Expected behavior

- English language preference preserved.
- Authentication cleared.
- Exit response generated in the selected language.
- Session terminated safely.

This scenario demonstrates the corrected
language synchronization behavior.

---

### Additional V1.1.0 demonstration — Text-only fallback

Exit the current session and start the assistant in offline mode:

```powershell
uv run python -u src/optimized_assistant.py --offline --language en --input-mode text
```

Ask a public financial question. The assistant should display a response
with speech skipped, without any local voice or cached playback. Use
the default online mode again to demonstrate neural public speech.
When demonstrating authenticated synthetic account information, confirm
that private account details are shown only as text. Never use real
credentials or customer data.

---

## 16. Recommended Five-Minute Interview Demo

| Time | Demonstration |
|---|---|
| 0:00–0:30 | Project introduction and architecture |
| 0:30–1:00 | English financial query |
| 1:00–1:45 | Hindi and Bengali responses |
| 1:45–2:30 | EMI calculation |
| 2:30–3:15 | Authentication and logout |
| 3:15–4:00 | Voice input or audio caching |
| 4:00–5:00 | Model metrics and final regression results |

Use concise spoken responses and keep a
text-mode fallback ready for the demonstration.

---

## 17. Project Introduction for Interview

FinVoice AI is a multilingual financial voice
assistant that I developed using Python,
Scikit-learn, Faster-Whisper, SQLite and
neural text-to-speech.

The application supports English, Hindi and
Bengali and combines local ML classification
with knowledge retrieval, customer verification
and controlled financial workflows.

I developed multiple intent-classification model
versions, evaluated an independent synthetic
challenge dataset and integrated confidence-aware
fallback behavior.

The final prototype passed 1,206 regression
test executions across seven evaluation suites,
with no failed or skipped tests.

---

## 18. Model Results to Present

| Metric | Result |
|---|---:|
| Final base dataset | 900 samples |
| Intent classes | 15 |
| Supported languages | 3 |
| Legacy held-out accuracy | 83.33% |
| Independent challenge accuracy | 75.56% |
| Independent challenge macro F1 | 72.56% |
| Accepted prediction accuracy | 91.80% |
| Prediction coverage | 67.78% |
| Final regression pass rate | 100% |

The 91.80% accepted accuracy relates only
to accepted independent challenge predictions.

The 100% regression pass rate describes tested
software behavior, not ML predictive accuracy.

---

## 19. Engineering Challenges to Explain

### Challenge 1: Synthetic dataset generalization

Increasing augmentation volume did not guarantee
better independent classification performance.

Semantic dataset expansion and independent
evaluation were introduced.

### Challenge 2: Speech recognition errors

Incorrect transcriptions could pass basic
speech quality checks.

Dual-pass transcription comparison, safety
validation, customer confirmation and text
fallback were implemented.

### Challenge 3: Financial safety

An ML prediction cannot independently authorize
access to financial records.

Verification, session management and confirmation
were implemented as separate business controls.

### Challenge 4: Voice response latency

Repeated neural speech synthesis increased
processing time.

Approved public audio caching was implemented
to avoid unnecessary repeated synthesis.

### Challenge 5: Regression reliability

Final regression configuration initially
contained a test-count mismatch and an
incorrect evaluator path.

Both issues were corrected, producing the
verified 1,206/1,206 final regression result.

---

## 20. Demonstration Evidence

Recommended evidence to present:

- README.md.
- docs/ARCHITECTURE.md.
- docs/MODEL_CARD.md.
- docs/DATASET_CARD.md.
- docs/EVALUATION.md.
- docs/INSTALLATION.md.
- Final unified regression report.
- Live benchmark report.
- Local application demonstration.

Review all screenshots and reports before
sharing them publicly.

Do not expose private input, credentials,
customer account information or local secrets.

---

## 21. Demonstration Limitations

- Voice recognition may be affected by recording
  quality, accent and environmental noise.
- Online neural speech depends on connectivity; failed synthesis or
  playback falls back to text, not a robotic voice.
- Some financial queries may require clarification.
- Synthetic evaluation does not establish
  production performance.
- Real financial transactions are disabled.
- The application is not approved for production
  financial-service deployment.

Use the application as a controlled engineering
prototype rather than a commercial banking system.

**End of Demonstration Guide**
