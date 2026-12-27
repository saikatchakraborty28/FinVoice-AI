
# FinVoice AI — System Architecture

## Document Information

| Parameter | Value |
|---|---|
| Project | FinVoice AI |
| Project release version | 1.1.0 |
| Document version | 1.1 |
| Author | Saikat Chakraborty |
| Architecture | Modular layered architecture |
| Deployment model | Local Python application |
| Database | SQLite |
| Supported languages | English, Hindi, Bengali |
| Data classification | Synthetic demonstration data |
| Prototype status | Approved |
| Production deployment | Not approved |

---

## 1. Architecture Objectives

FinVoice AI is designed as a modular multilingual
financial customer-service assistant that demonstrates
the integration of artificial intelligence, machine
learning, speech processing and structured financial
business services.

The primary architecture objectives are:

- Separation of responsibilities.
- Multilingual input and response processing.
- Safe financial workflow orchestration.
- Knowledge-grounded response generation.
- Local machine learning inference.
- Customer authentication and account isolation.
- Reusable business services.
- Controlled database access.
- Privacy-aware speech generation.
- Testability and maintainability.
- Operation on consumer-grade hardware.

---

## 2. Architectural Design Principles

### 2.1 Modularity

The application is divided into independent modules
with defined responsibilities.

Speech recognition, intent prediction, knowledge
retrieval, financial services and speech synthesis
are implemented as separate components.

### 2.2 Separation of Concerns

Machine learning predictions do not directly
authorize access to customer accounts or database
modifications.

The business orchestration layer controls workflow
execution according to authentication, validation
and confirmation requirements.

### 2.3 Safe Failure

Uncertain predictions, invalid input, unavailable
speech services and unauthorized operations are
handled through clarification, rejection or fallback
rather than unrestricted execution.

### 2.4 Privacy by Design

Online neural speech generation is restricted to
approved public response content.

Customer-specific and unapproved responses use text only.
No local robotic speech engine is invoked.

### 2.5 Reproducible Evaluation

Regression testing uses controlled test scenarios,
isolated workspaces and database integrity checks.

---

## 3. High-Level System Architecture

```mermaid
flowchart TD
    U[Customer] --> A[Interactive application]
    A --> B[Unified input pipeline]
    B --> C[AI intent classification]
    C --> D[Business orchestration]
    D --> E{Request category}
    E -->|General information| F[Knowledge services]
    E -->|Account enquiry| G[Account services]
    E -->|Financial workflow| H[Workflow services]
    G --> I[(Synthetic SQLite database)]
    H --> I
    F --> J[Response generation]
    G --> J
    H --> J
    J --> K[Speech privacy policy]
    K --> L[Public neural TTS]
    K --> M[Text-only response]
    L --> N[Final response]
    M --> N
```

---

## 4. Architecture Layers

| Layer | Responsibilities |
|---|---|
| Presentation | User interaction, menus, commands and language selection |
| Input processing | Audio capture, transcription, normalization and validation |
| AI and NLP | Intent prediction, confidence handling and safety rules |
| Knowledge | Document indexing, retrieval and grounded responses |
| Business orchestration | Authentication, routing and workflow management |
| Financial services | EMI calculation, account enquiries and complaint handling |
| Persistence | Synthetic customer and financial records |
| Response processing | Response construction and authorization metadata |
| Speech output | Neural TTS, approved public audio caching and text-only fallback |
| Quality assurance | Automated tests, evaluation reports and regression validation |

---

## 5. Presentation Layer

### Main components

- application_config.py
- finvoice_application.py
- conversation_manager.py
- interactive_assistant.py
- optimized_assistant.py

The presentation layer provides the interactive
interface to the application.

Responsibilities include:

- Application configuration.
- Runtime initialization.
- Input mode selection.
- Language preference management.
- Interactive customer communication.
- Session control commands.
- Response presentation.
- Speech enablement and privacy configuration.

The optimized assistant is the recommended final
application entry point.

---

## 6. Input Processing Architecture

### Main components

- audio_recorder.py
- speech_to_text_v131.py
- stt_safety_v13.py
- controlled_recording.py
- input_handler.py
- input_pipeline.py

```mermaid
flowchart TD
    A[Customer input] --> B{Input mode}
    B -->|Text| C[Text validation]
    B -->|Voice| D[Audio recording]
    D --> E[Audio quality validation]
    E -->|Valid| F[Whisper transcription]
    E -->|Invalid| G[Recording retry]
    F --> H[Candidate comparison and safety]
    H -->|Accepted| I[Customer confirmation]
    H -->|Rejected| G
    I -->|Confirmed| C
    I -->|Rejected| G
    G --> J{Attempts remaining}
    J -->|Yes| D
    J -->|No| K[Text fallback]
    K --> C
    C --> L{Valid text}
    L -->|Yes| M[Intent classification]
    L -->|No| N[Clarification]
```

### Audio processing configuration

| Parameter | Value |
|---|---|
| Sample rate | 16,000 Hz |
| Channels | Mono |
| Audio encoding | PCM WAV where recorded |
| Speech model | Faster-Whisper Base |
| Inference device | CPU |
| Compute type | INT8 |
| Controlled recording attempts | Up to 3 |

The speech-recognition layer does not directly execute
financial workflows.

Only appropriately validated and confirmed input is
eligible for intent classification.

---

## 7. Artificial Intelligence and NLP Architecture

### Main component

- intent_classifier.py

### Model configuration

| Parameter | Value |
|---|---|
| Final model version | V2.2 |
| Learning approach | Supervised learning |
| Classification model | Linear SVM |
| Feature extraction | TF-IDF |
| Features | Word and character n-grams |
| Intent classes | 15 |
| Supported languages | 3 |
| Final base dataset | 900 samples |
| Development split | 810 samples |

### Classification workflow

```mermaid
flowchart TD
    A[Validated customer text] --> B[Text preprocessing]
    B --> C{Safety or deterministic rule}
    C -->|Rule matched| D[Rule-based result]
    C -->|No rule matched| E[TF-IDF feature extraction]
    E --> F[Linear SVM classifier]
    F --> G[Confidence evaluation]
    G --> H{Prediction accepted}
    H -->|Yes| I[Accepted intent]
    H -->|No| J[Clarification or rejection]
    D --> K[Intent routing]
    I --> K
    J --> K
```

The classifier produces structured information
including the predicted intent, language, acceptance
status and applicable routing metadata.

Rule-based safeguards supplement the learned model
for supported sensitive and out-of-scope requests.

Model acceptance is not equivalent to financial
authorization.

---

## 8. Knowledge Retrieval Architecture

### Main components

- knowledge_loader.py
- knowledge_retriever.py
- response_generator.py

### Knowledge source

knowledge_base/financial_kb.json

The knowledge base contains 13 structured financial
documents.

The retrieval system combines:

- Document validation.
- Word-level TF-IDF.
- Character-level TF-IDF.
- Cosine similarity.
- Intent-filtered retrieval.
- Multilingual intent-based lookup.
- Source identifier tracking.

```mermaid
flowchart TD
    A[Accepted information intent] --> B[Knowledge retrieval]
    C[(Financial knowledge base)] --> B
    B --> D{Relevant document}
    D -->|Found| E[Grounded response construction]
    D -->|Not found| F[Safe fallback]
    E --> G[Source identifier metadata]
    G --> H[Final response]
```

The implementation uses structured and template-based
response generation rather than unrestricted
generative large language model output.

---

## 9. Business Orchestration Architecture

### Main components

- integrated_assistant.py
- business_orchestrator.py
- account_intent_router.py
- financial_workflow_router.py
- session_memory.py

The business orchestration layer connects accepted
customer requests to the appropriate application
service.

It is responsible for:

- Routing general financial information requests.
- Identifying account-specific requests.
- Requesting customer verification.
- Managing pending workflow fields.
- Managing explicit confirmation.
- Handling cancellations.
- Managing session termination and logout.
- Preventing unsupported financial execution.

```mermaid
flowchart TD
    A[Validated customer request] --> B{Active workflow}
    B -->|Yes| C[Process pending input]
    B -->|No| D[Classify new request]
    D --> E{Intent category}
    E -->|General information| F[Knowledge response]
    E -->|Account enquiry| G[Account router]
    E -->|EMI or complaint| H[Financial workflow router]
    E -->|Unsupported| I[Clarification or rejection]
    C --> J[Workflow response]
    F --> J
    G --> J
    H --> J
    I --> J
```

---

## 10. Customer Authentication Architecture

### Main component

- customer_verification.py

### Supporting components

- session_memory.py
- account_intent_router.py
- database_service.py

Customer-specific account information requires
successful verification.

The demonstration uses configured synthetic customer
identifiers and PINs.

Authentication credentials are collected separately
from ordinary financial enquiries.

### Authentication workflow

```mermaid
sequenceDiagram
    participant U as Customer
    participant A as Assistant
    participant V as Verification
    participant D as Database

    U->>A: Request account balance
    A->>V: Check authentication
    V-->>A: Verification required
    A-->>U: Request demo credentials
    U->>A: Submit credentials
    A->>V: Validate credentials
    V->>D: Check customer record
    D-->>V: Verification result
    alt Valid credentials
        V-->>A: Authenticated customer
        A->>D: Retrieve authorized account data
        D-->>A: Customer-specific result
        A-->>U: Private response
    else Invalid credentials
        V-->>A: Verification rejected
        A-->>U: Safe failure response
    end
```

### Authentication controls

- Session-based verification.
- Authentication expiry.
- Customer-account isolation.
- Logout-based authentication clearing.
- Independent authentication for separate sessions.
- Verification before protected account retrieval.

The configured session timeout is 300 seconds.

The prototype verification mechanism is not a
replacement for production banking authentication.

---

## 11. Session and Workflow Management

The session memory maintains conversation context
and workflow state.

Typical managed information includes:

- Session identifier.
- Current language.
- Current and previous intent.
- Authentication context.
- Pending workflow information.
- Session activity.
- Session state.

### Conceptual workflow state model

```mermaid
stateDiagram-v2
    [*] --> Idle

    Idle --> Verifying: Protected account request
    Verifying --> Idle: Verification and response
    Verifying --> Idle: Cancel or reject

    Idle --> CollectingInput: Financial workflow
    CollectingInput --> AwaitingConfirmation: Valid inputs
    AwaitingConfirmation --> Completed: Confirmed operation
    AwaitingConfirmation --> Idle: Rejected or cancelled

    Completed --> Idle

    Idle --> Ended: Exit or expiry
    Verifying --> Ended: Exit or expiry
    CollectingInput --> Ended: Exit or expiry
    AwaitingConfirmation --> Ended: Exit or expiry

    Ended --> [*]
```

The diagram describes conceptual workflow states
and does not require every displayed label to
correspond to an exact Python state constant.

Financial input fields are validated before the
workflow advances.

Cancellation clears pending workflow information.

Logout clears authenticated account context.

Session termination prevents continued processing
within the terminated conversation.

---

## 12. EMI Calculation Architecture

### Main component

- emi_calculator.py

EMI calculation is implemented as a deterministic
financial computation rather than an ML prediction.

Required calculation inputs include:

- Principal amount.
- Annual interest rate.
- Loan tenure in months.

The standard fixed-rate EMI formula is:

$$
EMI = P\frac{r(1+r)^n}{(1+r)^n-1}
$$

Where:

- P is the principal amount.
- r is the monthly interest rate in decimal form.
- n is the number of monthly installments.

For zero-interest calculations, the principal is
divided by the number of installments.

### Workflow

```mermaid
flowchart TD
    A[EMI calculation request] --> B[Collect principal]
    B --> C[Collect annual interest rate]
    C --> D[Collect loan tenure]
    D --> E{Validate inputs}
    E -->|Invalid| F[Request corrected input]
    F --> E
    E -->|Valid| G[Request confirmation]
    G -->|Confirmed| H[Calculate EMI]
    G -->|Rejected| I[Cancel workflow]
    H --> J[Return calculation result]
```

The calculator validates input types, numerical
ranges and financial calculation requirements.

It does not initiate any financial transaction
or modify customer account balances.

---

## 13. Complaint Service Architecture

### Main components

- complaint_recognizer.py
- complaint_service.py

Complaint processing includes:

- Recognition of an explicit complaint request.
- Customer verification.
- Collection of complaint information.
- Input validation.
- Explicit confirmation.
- Controlled insertion into the synthetic database.
- Complaint reference generation.

```mermaid
flowchart TD
    A[Complaint request] --> B[Validate intent]
    B --> C{Verified customer}
    C -->|No| D[Request verification]
    D --> C
    C -->|Yes| E[Collect complaint information]
    E --> F[Request confirmation]
    F -->|Confirmed| G[Validate and register complaint]
    F -->|Rejected| H[Cancel without database write]
    G --> I[Return complaint reference]
```

Complaint registration is a controlled write operation
against the synthetic demonstration database.

Payment execution, money transfer and other real
financial transactions remain disabled.

---

## 14. Data Persistence Architecture

### Main components

- database_service.py
- payment_service.py
- loan_service.py
- complaint_service.py

### Database

data/finvoice.db

SQLite provides the local structured persistence
layer for synthetic financial records.

The initial demonstration database contains
five synthetic customers and five loan records.

### Logical data relationships

```mermaid
erDiagram
    CUSTOMER ||--o{ LOAN : owns
    LOAN ||--o{ PAYMENT : associated_with
    CUSTOMER ||--o{ COMPLAINT : registers
```

This is a conceptual entity relationship diagram.
Exact table names, columns, constraints and foreign
keys are defined in the database preparation code.

### Database access policy

- Public information does not require private
  account-record access.
- Customer-specific queries require verification.
- Account information retrieval is read-only.
- Complaint creation requires explicit confirmation.
- Unsupported operations are rejected.
- Regression testing uses isolated database copies.

---

## 15. Response Generation Architecture

Responses originate from one of three primary sources:

1. Approved financial knowledge-base documents.
2. Deterministic financial calculations.
3. Authorized synthetic account records.

Response metadata can include:

- Response status.
- Response language.
- Next workflow action.
- Knowledge source identifiers.
- Authorization status.
- Database modification status.
- Financial execution permissions.
- Session activity.

The response layer preserves applicable workflow
confirmation and authentication requirements.

The existence of a generated response does not
authorize a financial transaction.

---

## 16. Text-to-Speech Architecture

### Main components

- text_to_speech.py
- financial_text_normalizer.py
- normalized_tts.py
- optimized_assistant.py

### Configured neural voices

| Language | Voice |
|---|---|
| English | en-IN-NeerjaNeural |
| Hindi | hi-IN-SwaraNeural |
| Bengali | bn-IN-TanishaaNeural |

Speech generation is separated from financial
workflow execution.

```mermaid
flowchart TD
    A[Generated response] --> B{Speech enabled}
    B -->|No| C[Display text]
    B -->|Yes| D{Approved public content}
    D -->|Yes| E{Online speech permitted}
    D -->|No| C
    E -->|Yes| G[Neural speech cache]
    E -->|No| C
    G --> I{Cached audio available}
    I -->|Yes| J[Play cached audio]
    I -->|No| K[Generate neural speech]
    K --> L[Cache approved audio]
    L --> J
    G -->|Failure| C
    K -->|Failure| C
    J -->|Playback failure| C
```

Only approved public content is eligible for online
neural speech generation and public audio caching.

Private and unapproved financial content is always text-only.
Offline and muted modes disable speech. Neural network and
playback failures fall back to text; no local speech engine is used.

---

## 17. Performance Optimization Architecture

The application includes the following optimization
strategies:

### Machine learning

- Sparse TF-IDF feature representation.
- Lightweight linear classification.
- Reusable model initialization.

### Speech recognition

- CPU-based INT8 inference.
- Local Faster-Whisper model.
- Controlled recording attempts.

### Speech generation

- Approved public-response audio caching.
- SHA-256-based cache identification.
- Cached audio reuse.
- Network failure fallback.
- Playback failure fallback.

### Performance measurements

The application records timing information for:

- Initialization.
- Non-speech processing.
- Speech synthesis.
- Audio playback.
- Total processing.

Total processing time includes the duration required
to play generated speech.

Cached speech eliminates repeated synthesis for
matching approved public responses, but does not
eliminate playback duration.

---

## 18. Failure Handling Strategy

| Failure condition | Application behavior |
|---|---|
| Empty customer input | Request valid input |
| Unsupported language | Safe rejection or clarification |
| Microphone unavailable | Text fallback |
| Poor audio quality | Recording retry |
| Unsafe transcription | Reject and request clarification |
| Transcription disagreement | Request clarification |
| Low prediction confidence | Clarification or fallback |
| Missing knowledge document | Safe information fallback |
| Invalid customer credentials | Deny protected information |
| Expired authentication | Require verification or terminate session |
| Invalid financial input | Request corrected input |
| Rejected confirmation | Cancel pending operation |
| Unsupported financial action | Block execution |
| Neural speech network failure | Text fallback |
| Audio playback failure | Text fallback |

---

## 19. Privacy and Security Boundaries

The architecture separates three important boundaries.

### Boundary 1: AI prediction and authorization

The intent classifier identifies customer requests.

Authentication, business rules and confirmation
determine whether protected operations may proceed.

### Boundary 2: Financial services and persistence

Financial services use structured access to the
synthetic database.

Unauthorized account access and unsupported writes
are rejected by application-level safeguards.

### Boundary 3: Private data and external speech services

Approved public response content may be processed
using online neural TTS.

Private financial information is restricted to text output only
and is not sent to an external speech service or cached as audio.

### Production limitations

The current architecture has not undergone:

- Independent penetration testing.
- Production authentication certification.
- Formal privacy impact assessment.
- Financial-sector regulatory compliance review.
- Production concurrency and load testing.

---

## 20. Testing Architecture

FinVoice AI uses multiple complementary testing
methods.

- Unit testing.
- Module-level evaluation.
- Integration testing.
- Multilingual evaluation.
- Financial workflow edge-case testing.
- End-to-end application evaluation.
- Live neural speech evaluation.
- Isolated database regression testing.

```mermaid
flowchart TD
    A[Final regression runner] --> B[Isolated workspace]
    B --> C[Backend regression]
    B --> D[Application unit tests]
    B --> E[Conversation evaluation]
    B --> F[End-to-end evaluation]
    B --> G[Performance evaluation]
    C --> H[Result aggregation]
    D --> H
    E --> H
    G --> H
    H --> I[Database integrity checks]
    I --> J[Final JSON report]
    J --> K{Approval criteria}
    K -->|Passed| L[Prototype approval]
    K -->|Failed| M[Engineering investigation]
```

### Final regression results

| Parameter | Result |
|---|---:|
| Evaluation suites | 7 |
| Expected test executions | 1,206 |
| Actual test executions | 1,206 |
| Passed | 1,206 |
| Failed | 0 |
| Skipped | 0 |
| Regression pass rate | 100% |
| Execution time | 292.20 seconds |

Both the original database and the isolated baseline
database remained unchanged during final regression.

Test execution totals can include overlapping
coverage across evaluation suites.

---

## 21. Deployment Architecture

The current deployment is a local Python-based
interactive application.

```mermaid
flowchart TD
    subgraph LocalComputer[Local Windows Environment]
        A[Microphone and text input]
        B[Python application]
        C[Local Whisper model]
        D[Local intent model]
        E[(SQLite and knowledge base)]
        F[Text-only private and fallback output]
        G[Public audio cache]
        H[Speaker and text output]
        A --> B
        B --> C
        B --> D
        B --> E
        B --> F
        B --> G
            G --> H
        B --> H
    end

    I[Online neural speech service]

    G -->|Approved public text on cache miss| I
    I -->|Generated audio| G
```

Local model inference does not require a remote
LLM service.

Internet connectivity is required for online neural
speech generation and any necessary model downloads.

---

## 22. Architecture Trade-offs

| Decision | Advantage | Limitation |
|---|---|---|
| Linear SVM | Lightweight local inference | Limited semantic generalization |
| TF-IDF | Efficient and interpretable features | Limited contextual understanding |
| Faster-Whisper Base | Practical CPU inference | Recognition errors on difficult audio |
| Dual-pass STT safety | Reduces acceptance of disagreements | Adds decoding latency |
| SQLite | Simple local persistence | Limited production-scale concurrency |
| Structured knowledge base | Grounded financial responses | Restricted knowledge coverage |
| Edge neural TTS | Human-like multilingual speech | Internet dependency |
| Text-only privacy and fallback | No private speech transmission or robotic voice | Private and offline responses are not spoken |
| Approved audio cache | Avoids repeated synthesis | Requires careful content eligibility |
| Explicit confirmation | Safer workflow execution | Adds interaction steps |

---

## 23. Future Architecture Improvements

Potential future development includes:

- Transformer-based multilingual intent models.
- Larger real-world training and evaluation datasets.
- Streaming speech recognition.
- Voice activity detection.
- Low-latency streaming speech generation.
- Improved multilingual conversation context.
- REST API service boundaries.
- Secure production identity management.
- PostgreSQL-based persistence.
- Role-based access control.
- Structured audit logging.
- Observability and monitoring.
- Containerized deployment.
- Load balancing and scalability evaluation.
- Production security and privacy assessment.

---

## 24. Architecture Approval

| Component | Status |
|---|---|
| Modular application architecture | Implemented |
| Multilingual input pipeline | Implemented |
| Financial intent classification | Implemented |
| Knowledge-grounded responses | Implemented |
| Customer verification | Implemented |
| Financial workflow management | Implemented |
| Privacy-aware speech routing | Implemented |
| Audio caching | Implemented |
| Isolated regression testing | Passed |
| Prototype approval | Approved |
| Production deployment | Not approved |

---

## 25. Conclusion

FinVoice AI demonstrates the integration of
lightweight machine learning, multilingual speech
recognition, structured knowledge retrieval,
financial business services and neural speech
generation within a modular Python application.

The architecture emphasizes predictable behavior,
separation of responsibilities, controlled financial
workflows and privacy-aware response generation.

The project is suitable for educational demonstrations,
technical interviews and an AI/ML engineering portfolio.

It is not approved for production financial operations.

**End of Architecture Document**
