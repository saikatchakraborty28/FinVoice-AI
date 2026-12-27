# FinVoice AI — Task 02 public financial corpus

This package adds **29 English educational summaries** across nine financial
categories. Official publisher references are recorded per document in
`knowledge_base/rag/manifest.json`. It does not alter the 13 original synthetic
documents in `knowledge_base/financial_kb.json`.

- Sources: RBI, SEBI, NPCI, DICGC, PFRDA, IRDAI and Income Tax Department.
- The text files are short original paraphrases, not downloaded publications.
- Metadata includes a stable RAG ID, language, category, publisher, source
  title, URL and section, retrieval date (2026-12-26), date/version where known,
  public-demo approval status, time-sensitivity, file path and SHA-256.
- SHA-256 is calculated on UTF-8 text after converting CRLF/CR to LF, avoiding
  differing hashes from Git checkouts on Windows and Linux.
- Undated sources intentionally use a null source_date and a descriptive
  source_version; do not treat retrieval date as publication date.
- "approved_public_demo" means curated for this educational prototype, not
  approval by a financial institution, regulator or legal team.
- Do not treat this as authoritative or exhaustive regulatory advice. Some RBI
  circulars may be incorporated into newer institution-specific directions.
  Time-sensitive facts must be rechecked before real use, and no rate, personal
  eligibility, investment recommendation, tax result, claim or transaction
  may be invented. This is a frozen snapshot, not a live-data feed.
- Source review was based on public official webpages/PDF excerpts. Some pages
  may redirect or change. The validator checks metadata, file integrity, and
  domain rules, not current source availability or factual accuracy.
- Only the manifest's explicitly approved local text files are included. No
  customer database, private documents, credentials, or real transaction data
  is included. No network access is required to validate.
- The initial corpus is English. Multilingual retrieval using English evidence
  will be evaluated in later tasks; Hindi and Bengali answer accuracy is not
  established by this corpus.

Validate from the project root:

    uv run python -m finvoice_ai.rag.corpus_manifest
    uv run pytest tests/test_rag_settings.py tests/test_rag_corpus.py -q

Testing confirms manifest integrity, uniqueness, source metadata, rejection
of unapproved/malformed documents, and Windows-compatible hashing. No
embeddings, retrieval index, generation or speech integration is built by
this task. Task 03 will implement document ingestion/chunking.
