"""Build and validate a local embedding artifact; FAISS is a later task."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import RagSettings
from .embeddings import MAX_TOKENS, OnnxE5Encoder, model_signature, validate_vectors
from .ingestion import IngestionResult, ingest_public_corpus

ARTIFACT_NAME = "embeddings.npz"
SCHEMA_VERSION = 1
MAX_ARTIFACT_BYTES = 128_000_000

# Small diagnostic only, not a held-out benchmark. The English passages are
# fixed Task 02 summaries; test equivalent questions across three languages.
SMOKE_QUESTIONS = (
    ("en", "What is deposit insurance for bank savings?", "RAG-004"),
    ("en", "What is a UPI PIN used for?", "RAG-012"),
    ("en", "How does a SIP in a mutual fund work?", "RAG-020"),
    ("hi", "बैंक जमा बीमा क्या होता है?", "RAG-004"),
    ("hi", "यूपीआई पिन का उपयोग किस लिए होता है?", "RAG-012"),
    ("hi", "म्यूचुअल फंड में एसआईपी कैसे काम करती है?", "RAG-020"),
    ("bn", "ব্যাংকের আমানত বীমা কী?", "RAG-004"),
    ("bn", "ইউপিআই পিন কী কাজে লাগে?", "RAG-012"),
    ("bn", "মিউচুয়াল ফান্ডে এসআইপি কীভাবে কাজ করে?", "RAG-020"),
)


def canonical_json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def fingerprint(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def vector_hash(vectors: np.ndarray) -> str:
    # Canonical little-endian float32 order, independent of the host platform.
    return hashlib.sha256(vectors.astype("<f4", copy=False).tobytes(order="C")).hexdigest()


@dataclass(frozen=True, slots=True)
class EmbeddingArtifact:
    vectors: np.ndarray
    metadata: dict

    @property
    def chunk_ids(self) -> tuple[str, ...]:
        return tuple(self.metadata["chunk_ids"])

    @property
    def token_counts(self) -> tuple[int, ...]:
        return tuple(self.metadata["token_counts"])


def _identity(ingestion: IngestionResult) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "corpus_version": ingestion.corpus_version,
        "manifest_sha256": ingestion.manifest_sha256,
        "chunk_set_sha256": ingestion.chunk_set_sha256,
        "chunk_ids": [chunk.chunk_id for chunk in ingestion.chunks],
        "model_signature": model_signature(),
    }


def validate_artifact(
    artifact: EmbeddingArtifact, ingestion: IngestionResult
) -> None:
    meta = artifact.metadata
    if not isinstance(meta, dict):
        raise ValueError("Invalid embedding metadata")
    identity = _identity(ingestion)
    fields = set(identity) | {
        "token_counts", "vectors_sha256", "artifact_sha256", "model_files_verified"
    }
    if set(meta) != fields:
        raise ValueError("Unexpected embedding metadata schema")
    for key, value in identity.items():
        if meta[key] != value:
            raise ValueError(f"Stale or incompatible embedding artifact: {key}")
    if meta["model_files_verified"] is not True:
        raise ValueError("Unverified model files")
    counts = meta["token_counts"]
    count = len(ingestion.chunks)
    if count < 1 or not isinstance(counts, list) or len(counts) != count:
        raise ValueError("Token-count metadata mismatch")
    if any(type(n) is not int or not 1 <= n <= MAX_TOKENS for n in counts):
        raise ValueError("Invalid token-count metadata")
    validate_vectors(artifact.vectors, count)
    if meta["vectors_sha256"] != vector_hash(artifact.vectors):
        raise ValueError("Embedding vector checksum mismatch")
    payload = {key: value for key, value in meta.items() if key != "artifact_sha256"}
    if meta["artifact_sha256"] != fingerprint(payload):
        raise ValueError("Embedding artifact metadata checksum mismatch")


def build_embeddings(
    ingestion: IngestionResult, encoder: OnnxE5Encoder, *, batch_size: int = 4
) -> EmbeddingArtifact:
    """Embed approved source chunks, not arbitrary files or customer histories."""
    if encoder.model_files_verified is not True:
        raise ValueError("Use a hash-verified model encoder")
    encoded = encoder.encode(
        [chunk.embedding_text for chunk in ingestion.chunks],
        kind="passage", batch_size=batch_size,
    )
    metadata = {
        **_identity(ingestion),
        "token_counts": list(encoded.token_counts),
        "model_files_verified": True,
        "vectors_sha256": vector_hash(encoded.vectors),
    }
    metadata["artifact_sha256"] = fingerprint(metadata)
    artifact = EmbeddingArtifact(encoded.vectors, metadata)
    validate_artifact(artifact, ingestion)
    return artifact


def _target(settings: RagSettings) -> Path:
    directory = settings.index_directory
    target = directory / ARTIFACT_NAME
    if (
        directory.resolve() != directory
        or target.resolve() != target
        or directory.is_symlink()
        or target.is_symlink()
    ):
        raise ValueError("Unsafe embedding artifact path")
    return target


def write_embeddings(
    settings: RagSettings, ingestion: IngestionResult, artifact: EmbeddingArtifact
) -> Path:
    validate_artifact(artifact, ingestion)
    target = _target(settings)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=".embeddings-", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            np.savez(
                handle, vectors=artifact.vectors,
                metadata=np.asarray(canonical_json(artifact.metadata)),
            )
            handle.flush()
            os.fsync(handle.fileno())
        if temporary.stat().st_size > MAX_ARTIFACT_BYTES:
            raise ValueError("Embedding artifact exceeds size limit")
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def load_embeddings(
    settings: RagSettings, ingestion: IngestionResult
) -> EmbeddingArtifact:
    """Read non-pickle arrays, rejecting stale source order and corrupt data."""
    target = _target(settings)
    if not target.is_file() or target.stat().st_size > MAX_ARTIFACT_BYTES:
        raise ValueError("Embedding artifact missing or oversized")
    with zipfile.ZipFile(target) as archive:
        entries = archive.infolist()
        if (
            sorted(entry.filename for entry in entries) != ["metadata.npy", "vectors.npy"]
            or sum(entry.file_size for entry in entries) > MAX_ARTIFACT_BYTES
            or any(entry.compress_type != zipfile.ZIP_STORED for entry in entries)
        ):
            raise ValueError("Invalid embedding archive")
    with np.load(target, allow_pickle=False) as arrays:
        vectors = arrays["vectors"]
        raw = arrays["metadata"]
        if raw.ndim != 0 or raw.dtype.kind != "U":
            raise ValueError("Invalid metadata array")
        metadata = json.loads(raw.item())
    artifact = EmbeddingArtifact(vectors, metadata)
    validate_artifact(artifact, ingestion)
    return artifact


def semantic_smoke(
    ingestion: IngestionResult, artifact: EmbeddingArtifact, encoder: OnnxE5Encoder,
    *, batch_size: int = 4,
) -> dict:
    validate_artifact(artifact, ingestion)
    missing_ids = {row[2] for row in SMOKE_QUESTIONS} - {
        chunk.document_id for chunk in ingestion.chunks
    }
    if missing_ids:
        raise ValueError("Starter diagnostic requires the Task 02 document IDs")
    queries = encoder.encode(
        [row[1] for row in SMOKE_QUESTIONS], kind="query", batch_size=batch_size,
    )
    validate_vectors(queries.vectors, len(SMOKE_QUESTIONS))
    scores = queries.vectors @ artifact.vectors.T
    rows = []
    for (language, question, expected), score in zip(
        SMOKE_QUESTIONS, scores, strict=True
    ):
        # Rank documents by their best chunk; multiple chunks of the same
        # document must not fill all the diagnostic top-three slots.
        seen = set()
        top = []
        for index in np.argsort(-score, kind="stable"):
            doc_id = ingestion.chunks[int(index)].document_id
            if doc_id not in seen:
                seen.add(doc_id)
                top.append(doc_id)
            if len(top) == 3:
                break
        rows.append({
            "language": language, "question": question, "expected_document": expected,
            "top_3_documents": top, "top_1_hit": top[0] == expected,
            "top_3_hit": expected in top,
        })
    by_language = {
        language: sum(row["top_3_hit"] for row in rows if row["language"] == language)
        for language in ("en", "hi", "bn")
    }
    return {
        "diagnostic_only": True,
        "questions": len(rows),
        "top_1_hits": sum(row["top_1_hit"] for row in rows),
        "top_3_hits": sum(row["top_3_hit"] for row in rows),
        "top_3_hits_by_language_out_of_3": by_language,
        "review_target_met": all(hits >= 2 for hits in by_language.values()),
        "results": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate local public RAG embeddings.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--download", action="store_true", help="Allow fixed model asset download")
    parser.add_argument("--write", action="store_true", help="Save models/rag/embeddings.npz")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        settings = RagSettings(args.root)
        # Rebuild from the verified public manifest; never trust chunks.json alone.
        ingestion = ingest_public_corpus(settings)
        print("FINVOICE AI - MULTILINGUAL E5 EMBEDDINGS", flush=True)
        print(f"Model: {settings.embedding_model} | CPU ONNX", flush=True)
        encoder = OnnxE5Encoder.load(settings, allow_download=args.download)
        artifact = build_embeddings(ingestion, encoder, batch_size=args.batch_size)
        smoke = semantic_smoke(ingestion, artifact, encoder, batch_size=args.batch_size)
        if args.write:
            target = write_embeddings(settings, ingestion, artifact)
            reloaded = load_embeddings(settings, ingestion)
            if reloaded.metadata != artifact.metadata:
                raise ValueError("Embedding round-trip metadata mismatch")
            print(f"Embedding artifact saved and revalidated: {target}")
        print(json.dumps({
            "model_signature": model_signature(),
            "model_files_verified": encoder.model_files_verified,
            "documents": ingestion.document_count,
            "chunks": len(artifact.chunk_ids),
            "vector_shape": list(artifact.vectors.shape),
            "minimum_tokens": min(artifact.token_counts),
            "maximum_tokens": max(artifact.token_counts),
            "model_token_limit_validated": True,
            "normalized_vectors": True,
            "manifest_sha256": ingestion.manifest_sha256,
            "chunk_set_sha256": ingestion.chunk_set_sha256,
            "artifact_sha256": artifact.metadata["artifact_sha256"],
            "semantic_smoke": smoke,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "prototype_only": True,
        }, ensure_ascii=False, indent=4))
        print("[PASS] Embedding structure and token-limit validation")
        if not smoke["review_target_met"]:
            print("[REVIEW] Multilingual retrieval diagnostic missed the review target.")
    except (OSError, ValueError, TypeError, ImportError, RuntimeError) as exc:
        parser.exit(1, f"[FAIL] Embedding evaluation: {exc}\n")


if __name__ == "__main__":
    main()
