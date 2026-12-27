# Task 03 — Public document ingestion and chunking

This is an additive feature for the Advanced RAG V2.0 prototype. It does
not enable RAG in the existing assistant, alter the financial database,
download a model, or synthesize speech.

## Run

From the project root, use PowerShell:

```powershell
uv run python -m finvoice_ai.rag.ingestion
uv run python -m finvoice_ai.rag.ingestion --write
uv run pytest tests/test_rag_settings.py tests/test_rag_corpus.py tests/test_rag_ingestion.py -q
```

The first command validates and reports without writing a file. The second
atomically generates `models/rag/chunks.json`. This is derived, local
data, not a new source of authority. Do not track it in Git.

## Pipeline

1. Load only manifest-listed UTF-8 public educational summaries using
   the Task 02 corpus validator. Verify all metadata and source hashes.
2. Normalize line endings to LF. Preserve the first-line title separately.
3. Locate whitespace-delimited Unicode words. Choose paragraph or sentence
   endings near the size limit (including Hindi/Bengali danda punctuation).
   When no suitable boundary exists, split between words.
4. Apply both word and character limits and carry bounded word overlap into
   subsequent chunks, reducing it as required to ensure new content.
5. Preserve exact body slices, title, original document ID, publisher,
   URL, source reference, source date/version, retrieval date, approval,
   category, language and time-sensitive flag.
6. Generate stable chunk IDs, chunk hashes and corpus-level fingerprints.

## Defaults

| Parameter | Value |
| --- | --- |
| Maximum body words | 120 |
| Target maximum overlap words | 20 |
| Maximum body characters | 1400 |
| Boundary preference | Paragraph, then sentence, then word |
| Chunking version | sentence-word-v1 |

The body-word limit counts non-whitespace spans, not model tokens.
Overlap is at most one third of the preceding chunk and may shrink further
to satisfy the character limit. An unbroken span exceeding the character
limit is rejected rather than silently truncated. Sentence detection is
heuristic; abbreviations and complex punctuation may not be identified
perfectly. Character offsets are zero-based Unicode code-point offsets
into the complete normalized source, with an exclusive end. Word offsets
are zero-based within the body (excluding the title), with an exclusive end.
The title is included in the chunk's embedding text but not in body counts.

For the 29 short documents in the starter corpus, the default result
is 29 chunks; each short summary remains whole for semantic coherence.
The test suite also exercises synthetic long documents, overlapping windows,
Unicode text, character limits, and paragraphs.

## Artifact

The JSON artifact contains the schema/version, source manifest fingerprint,
chunking parameters, document count, full chunk metadata, and a chunk-set
SHA-256 hash of the canonical JSON payload (excluding the hash field).
With unchanged source metadata/content and parameters, reruns produce
identical bytes. A later index builder must verify against current approved
source documents, not merely trust a generated artifact or its self-hash.

## Scope and limitations

- No raw PDF, DOCX, OCR, or arbitrary directory ingestion: the current
  manifest approves only the plain-text summaries. Add a reviewed adapter
  and explicit approval workflow before ingesting different formats.
- The starter corpus is English. Chunking supports Hindi and Bengali text
  in approved future documents, but semantic multilingual retrieval is
  not yet evaluated.
- Word and character limits are not a substitute for the embedding model's
  real tokenizer. Task 04 must check token lengths including the title
  and any passage prefix and reject/handle overflow without silent loss.
- Integrity checks are not financial fact verification. Time-sensitive
  content may be stale; it requires review before real-world use.
- No private customer data, credentials, models, or local database files
  are read by this ingestion pipeline.
- No production readiness or arbitrary-question accuracy is implied.
