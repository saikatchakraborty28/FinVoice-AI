# Task 04 — Multilingual semantic embeddings

## Design

Use the publisher's ONNX export of intfloat/multilingual-e5-small.
The model generates 384-dimensional embeddings, supports multilingual input,
and uses a maximum sequence length of 512 tokens. Its original model card
specifies role prefixes, attention-masked mean pooling, and L2 normalization.
The normalized dot product is cosine similarity.

This choice reuses the NumPy, ONNX Runtime, tokenizers and Hugging Face Hub
packages already present in the V1.1 uv lock/dependency graph. No PyTorch,
CUDA toolkit, Sentence Transformers, fine-tuning, or new dependency is needed.
Keep the baseline pyproject.toml and uv.lock unchanged. Check imports locally
before starting. The source archive does not include installed dependencies
or the live model.

### Fixed assets

Public repository: https://huggingface.co/intfloat/multilingual-e5-small

Pinned revision: fd1525a9fd15316a2d503bf26ab031a61d056e98

Files:
- onnx/model.onnx (about 470 MB)
- onnx/tokenizer.json (about 17 MB)

Both files are verified against publisher SHA-256 values in embeddings.py
before opening the model/tokenizer. The pinned ONNX export is inspected at
runtime for its token input names, integer input types, last_hidden_state
output and CPU provider. No remote Python model code is loaded.

Sources:
- https://huggingface.co/intfloat/multilingual-e5-small
- https://huggingface.co/intfloat/multilingual-e5-small/tree/fd1525a9fd15316a2d503bf26ab031a61d056e98/onnx
- https://huggingface.co/intfloat/multilingual-e5-small/blob/fd1525a9fd15316a2d503bf26ab031a61d056e98/onnx/model.onnx
- https://huggingface.co/intfloat/multilingual-e5-small/blob/fd1525a9fd15316a2d503bf26ab031a61d056e98/onnx/tokenizer.json
- https://huggingface.co/docs/huggingface_hub/main/en/package_reference/file_download

## First run (Windows PowerShell)

From D:\FinVoice-AI:

```powershell
$env:HF_HOME = "D:\AI-Cache\huggingface"
$env:HF_XET_CACHE = "D:\AI-Cache\huggingface\xet"
$env:HF_HUB_DISABLE_TELEMETRY = "1"
uv run python -c "import numpy, onnxruntime, tokenizers, huggingface_hub; print('[PASS] Existing embedding dependencies available')"
uv run pytest tests/test_rag_settings.py tests/test_rag_corpus.py tests/test_rag_ingestion.py tests/test_rag_embeddings.py -q
uv run python -u -m finvoice_ai.rag.embedding_index --download --write
```

If an import fails, stop and report it; do not upgrade the V1.1 dependencies
blindly. Allow at least 2 GB free on D: to accommodate transient cache data.
The weights and tokenizer total roughly 487 MB, with additional overhead
possible (e.g., Windows cache copies). Depending on connection speed,
initial download and CPU model initialization may take several minutes.

The model cache is under models/rag/hf_cache (on D: when the project is on D:).
The default is local-files-only, with downloads explicitly authorized by
--download. Public model download does not transmit document or query text.
Use the CPU provider and a conservative batch size of four; --batch-size 1
reduces peak inference memory if needed.

Later offline model inference: use the existing installed uv environment
without dependency syncing or downloads.

```powershell
uv run --offline --no-sync python -u -m finvoice_ai.rag.embedding_index --write
```

## Data flow

1. Revalidate the approved manifest and rebuild default Task 03 chunks from
   the source documents; do not trust a mutable chunks.json cache.
2. Embed each chunk's title and exact body using the "passage: " prefix.
3. Add tokenizer special tokens with truncation and automatic padding disabled.
   Count actual tokenizer IDs; reject empty/oversized sequences rather than
   silently dropping text. Include the role prefix and title in counts.
4. Manually pad the current batch, keep attention masks and token-type IDs
   when requested, execute ONNX Runtime locally, average only unmasked token
   embeddings, L2-normalize and verify unit norm, finite float32 values and
   the expected number of rows and dimensions.
5. With --write, atomically save models/rag/embeddings.npz, then reopen and
   revalidate it without pickle. The metadata binds ordered chunk IDs, corpus
   and chunk-set fingerprints, token counts, model signature, model hashes,
   vector checksum, and a canonical metadata checksum. Reject stale corpus
   or altered chunk order. All generated files stay local and out of Git.

An artifact's checksums help spot corruption and source drift; they are not
a signature or protection against someone who can modify all local inputs.

## Semantic smoke evaluation

The CLI encodes nine fixed public-finance queries in English, Hindi and
Bengali with the "query: " prefix. Each query is checked against one expected
source document from the starter corpus. Rank each distinct document by
its best chunk score. Output the actual top-three results, top-one/top-three
hit counts and top-three counts per language.

Review target: at least two of three queries place the expected document in
the top three for each language. A target miss is explicitly reported for
review, not converted into a passing retrieval result. Embedding structure
validation is separate from semantic-quality validation. This tiny set is
not independent held-out testing and does not measure open-domain financial
accuracy, citation support or production readiness. Task 12 will require
a broader, independent evaluation. Results may vary with model/runtime.

## Acceptance

- All 83 cumulative unit tests pass (28 additional offline tests).
- Live CLI verifies both pinned hashes; all 29 chunks embed into a 29 x 384
  finite, unit-normalized float32 matrix.
- All actual passage and diagnostic query sequences fit the token limit.
- The generated artifact round-trips and is bound to current corpus order.
- Inspect the real semantic diagnostic, including any misses.

The offline regression tests exercise fake tokenizer/session objects and
simulated semantic matches. They cannot certify real model quality, actual
dependency compatibility, download access or actual ONNX execution.
The real ONNX model has not been downloaded or executed in the code authoring
workspace. Run the live CLI on the target workstation before marking Task 04
complete.

## Out of scope

FAISS, BM25, hybrid ranking, LLM generation, privacy routing, assistant
integration and full retrieval evaluation remain separate later tasks.
No legacy source file or financial database is modified. No RAG-generated
response is enabled in the assistant by this task.
