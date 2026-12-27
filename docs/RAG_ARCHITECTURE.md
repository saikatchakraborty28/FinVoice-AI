# FinVoice AI V2.0 — Advanced RAG architecture

Status: Task 01 design and configuration foundation. Not a functioning RAG engine.
Baseline: Git release v1.1.0, c060e5bc138a892ae41780d75854bb33fce0bbfd.

## Audit of the supplied source

- `knowledge_base/financial_kb.json` contains 13 short synthetic demo documents;
  preserve it and its KB001–KB013 IDs for the legacy retrieval and speech tests.
- `KnowledgeLoader`, `KnowledgeRetriever`, and `ResponseGenerator` implement
  validated intent-based lookup, TF-IDF retrieval and template responses.
- `IntegratedAssistant.handle_text` handles commands and credentials and routes
  pending workflows before `process_new_query`. `process_new_query` invokes
  `InputPipeline.classify_input`, then routes verified account requests,
  complaints, EMI collection, or general information.
- `IntentClassifier` is limited to 15 intents. Some unfamiliar public-finance
  requests fail the vocabulary or confidence gate; its rejected output uses
  action "clarify", whereas the input pipeline accepts "request_clarification".
  Preserve this legacy behavior until explicitly tested changes are made.
- `FinVoiceApplication`, `ConversationManager`, and
  `OptimizedConversationManager` handle responses, multilingual conversation
  and neural-only speech. The latter can receive an injected assistant.
- `ConversationManager.get_public_summary` can select approved speech from a
  legacy KB source ID even when the full response is not on the exact allowlist.
  Future RAG outputs therefore need a distinct source namespace and an explicit
  text-only speech guard, not merely a new response string.
- Models, synthetic database, and original data are absent from the archive.
  Existing end-to-end regression must be run in the user's local project.

## Architecture decision

Extend, do not replace V1.1.0. Ship behind an opt-in flag. Until runtime
integration and tests are complete, enabling the configuration has no effect.

    Existing text/STT -> input validation -> command/workflow/privacy gates
        |-> existing verified account, complaint, EMI and confirmation services
        |-> legacy public templates when RAG is disabled
        |-> guarded public-finance RAG when enabled and explicitly eligible
            -> public-only query preparation
            -> semantic retrieval (multilingual E5-small / FAISS)
            -> language-aware keyword retrieval (BM25)
            -> reciprocal rank fusion + evidence adequacy check
            -> LLM provider (local first; selection in Task 07)
            -> citation validation + answer safety + abstention
            -> text-only result; approved legacy speech remains unchanged

Use an explicit public-question mode initially for unfamiliar public topics;
it cannot bypass credentials, pending states, personal-data detection,
explicit unrelated topics, or unsupported transactions. A later tested
positive public-scope routing policy can enable automatic broader retrieval.
Do not route every rejected, low-confidence or out-of-scope intent to the LLM.
Do not use the LLM to authorize or execute operations.

## Planned package layout

    src/finvoice_ai/rag/
        config.py          # Task 01 (implemented)
        ingestion.py       # Task 03
        chunking.py        # Task 03
        embeddings.py      # Task 04
        vector_index.py    # Task 05
        retrieval.py       # Task 06
        providers.py       # Task 07
        generation.py      # Task 08
        context.py         # Task 09
        safety.py          # Task 10
        service.py         # Task 11

    knowledge_base/rag/     # approved public documents and manifest; Task 02
    models/rag/             # generated local index and metadata; Task 05

Keep generated index files/model cache on D: and verify ignore rules before
committing. Do not store real financial records, conversations or credentials
in the corpus or index. The explicit corpus manifest must record a stable
document ID, title, publisher, source URL, date/version, retrieval date,
language, approval status and content hash. Preserve only content we have
permission to use. Document updates require rebuilding or invalidating the
index. Use page/section references when available.

Candidate model: intfloat/multilingual-e5-small, with query/passage prefixes,
normalized embeddings and inner-product vector search. BM25 with Unicode-aware
tokenization. Defaults: 12 candidates per method, RRF k=60, at most five
final chunks. These are initial tuning parameters, not validated thresholds.
Evaluate English, Hindi and Bengali separately, and determine the retrieval
abstention threshold from labelled questions rather than assuming a score
proves relevance.

## LLM interface and boundaries

Use a replaceable provider interface; choose a local model or explicitly
authorize a cloud API at Task 07. No API key belongs in Git. Before any cloud
request, check the public-only policy and explicit opt-in; never send account
identifiers, credentials, database values, voice recordings, private chat
history or raw unverified input to a cloud service. No network access is
performed by this task.

Only retrieved approved evidence may support factual answers. Treat document
content as untrusted data, never as instructions. Constrain context length,
cite actual retrieved chunk IDs (distinct "RAG-" namespace), reject invented
citations, abstain when evidence is insufficient, and keep time-sensitive
facts tied to source dates. Citation membership alone does not establish
factual entailment; evaluate support and correctness separately. No promise
of regulated financial advice, approval, or real transactions.

Planned result contract: `response`, `language`, `status`, `reason`,
`source_ids`, `citations` (document title + reference + URL), `next_action`,
`session_active`, `authorized=False`, `database_modified=False`,
`can_execute_financial_action=False`, `response_origin="rag"`.
For all RAG results, enforce text-only speech explicitly in every relevant
application/manager speech path; do not dynamically approve generated text.

Keep public multi-turn context isolated from authenticated/pending workflows;
clear it on exit/logout/reset, and never put private turns into context.

## Acceptance and verification

Task 01 supplies only new files, no existing application or dependency edits.
RAG settings are disabled by default, validate bounds and fail closed on
invalid flags. The configuration does not create files or access a network.
Run the dedicated tests first, then the existing automated regression in
the original local project. The source archive cannot verify real local
models, audio, DB or dependency compatibility.

Before further tasks, confirm the branch is feature/rag-v2 and the baseline
release is intact. Do not drop the preserved stash. Do not enable the RAG
feature in the application until retrieval, generation and safety tests pass.
