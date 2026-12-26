"""Build a reproducible chunk dataset from the validated public corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .chunking import CHUNKING_VERSION, ChunkSettings, RagChunk, chunk_document
from .config import RagSettings
from .corpus_manifest import load_public_corpus

ARTIFACT_SCHEMA_VERSION = 1
ARTIFACT_NAME = "chunks.json"


def _fingerprint(value: object) -> str:
    canonical = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class IngestionResult:
    corpus_version: str
    manifest_sha256: str
    chunking_settings: ChunkSettings
    document_count: int
    chunks: tuple[RagChunk, ...]

    def payload(self) -> dict:
        return {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "corpus_version": self.corpus_version,
            "manifest_sha256": self.manifest_sha256,
            "chunking_version": CHUNKING_VERSION,
            "chunking_settings": asdict(self.chunking_settings),
            "document_count": self.document_count,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }

    @property
    def chunk_set_sha256(self) -> str:
        return _fingerprint(self.payload())

    def to_dict(self) -> dict:
        payload = self.payload()
        return {**payload, "chunk_set_sha256": _fingerprint(payload)}

    def statistics(self) -> dict:
        per_document = Counter(chunk.document_id for chunk in self.chunks)
        words = [chunk.word_count for chunk in self.chunks]
        characters = [chunk.character_count for chunk in self.chunks]
        return {
            "corpus_version": self.corpus_version,
            "chunking_version": CHUNKING_VERSION,
            "documents": self.document_count,
            "documents_with_chunks": len(per_document),
            "total_chunks": len(self.chunks),
            "unique_chunk_ids": len({chunk.chunk_id for chunk in self.chunks}),
            "split_documents": sum(count > 1 for count in per_document.values()),
            "min_chunk_words": min(words),
            "max_chunk_words": max(words),
            "avg_chunk_words": round(sum(words) / len(words), 2),
            "max_chunk_chars": max(characters),
            "total_chunk_words_including_overlap": sum(words),
            "chunking_settings": asdict(self.chunking_settings),
            "manifest_sha256": self.manifest_sha256,
            "chunk_set_sha256": self.chunk_set_sha256,
            "integrity_passed": True,
            "model_token_limit_validated": False,
            "prototype_only": True,
        }


def ingest_public_corpus(
    settings: RagSettings,
    chunking: ChunkSettings | None = None,
) -> IngestionResult:
    """Revalidate every manifest document before chunking; never read other files."""
    chunking = chunking if chunking is not None else ChunkSettings()
    manifest, documents = load_public_corpus(settings)
    chunks = tuple(
        chunk
        for document in documents
        for chunk in chunk_document(document, chunking)
    )
    if not chunks or len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ValueError("Empty or duplicate-ID chunk set")
    if {chunk.document_id for chunk in chunks} != {doc.id for doc in documents}:
        raise ValueError("Not all approved documents were chunked")
    return IngestionResult(
        corpus_version=manifest["corpus_version"],
        manifest_sha256=_fingerprint(manifest),
        chunking_settings=chunking,
        document_count=len(documents),
        chunks=chunks,
    )


def write_chunk_artifact(settings: RagSettings, result: IngestionResult) -> Path:
    """Atomically replace only the dedicated generated chunk artifact."""
    directory = settings.index_directory
    if directory.resolve() != directory or directory.is_symlink():
        raise ValueError("Unsafe generated index directory")
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ARTIFACT_NAME
    if target.resolve() != target or target.is_symlink():
        raise ValueError("Unsafe generated chunk artifact path")
    # A single JSON artifact includes its own reproducibility fingerprint.
    # Future index builders must revalidate against the current source corpus,
    # not trust a mutable generated cache as the source of approval.
    data = json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n",
            dir=directory, prefix=".chunks-", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest the approved public RAG corpus.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--max-words", type=int, default=120)
    parser.add_argument("--overlap-words", type=int, default=20)
    parser.add_argument("--max-chars", type=int, default=1400)
    parser.add_argument("--write", action="store_true", help="Write models/rag/chunks.json")
    args = parser.parse_args()
    try:
        settings = RagSettings(project_root=args.root)
        chunking = ChunkSettings(
            max_words=args.max_words,
            overlap_words=args.overlap_words,
            max_chars=args.max_chars,
        )
        result = ingest_public_corpus(settings, chunking)
        print("FINVOICE AI - PUBLIC RAG DOCUMENT INGESTION")
        print(json.dumps(result.statistics(), ensure_ascii=False, indent=4))
        if args.write:
            target = write_chunk_artifact(settings, result)
            print(f"Chunk artifact saved: {target}")
        print("[PASS] Approved corpus successfully chunked.")
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(1, f"[FAIL] Ingestion: {exc}\n")


if __name__ == "__main__":
    main()
