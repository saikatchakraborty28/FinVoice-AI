"""Validate the explicitly approved, public-only RAG starter corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

from .config import RagSettings

MAX_MANIFEST_BYTES = 2_000_000
MAX_DOCUMENT_BYTES = 128_000
MAX_DOCUMENTS = 1000
ALLOWED_LANGUAGES = {"en", "hi", "bn"}
PUBLISHER_DOMAINS = {
    "Reserve Bank of India": "rbi.org.in",
    "Securities and Exchange Board of India": "sebi.gov.in",
    "National Payments Corporation of India": "npci.org.in",
    "Deposit Insurance and Credit Guarantee Corporation": "dicgc.org.in",
    "Pension Fund Regulatory and Development Authority": "pfrda.org.in",
    "Insurance Regulatory and Development Authority of India": "irdai.gov.in",
    "Income Tax Department": "incometax.gov.in",
}
CATEGORIES = {
    "personal_finance",
    "banking",
    "lending",
    "digital_payments",
    "consumer_safety",
    "investments",
    "retirement",
    "insurance",
    "taxation",
}
DOCUMENT_FIELDS = {
    "id", "title", "category", "language", "publisher",
    "source_title", "source_url", "source_reference", "source_date",
    "source_version", "retrieved_on", "approval_status", "content_type",
    "time_sensitive", "path", "sha256",
}


@dataclass(frozen=True, slots=True)
class CorpusDocument:
    id: str
    title: str
    category: str
    language: str
    publisher: str
    source_title: str
    source_url: str
    source_reference: str
    source_date: str | None
    source_version: str
    retrieved_on: str
    approval_status: str
    content_type: str
    time_sensitive: bool
    path: str
    sha256: str
    text: str


def canonical_hash(text: str) -> str:
    """Hash the UTF-8 text with LF line endings on every operating system."""
    canonical = text.replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _text_field(obj: dict, name: str) -> str:
    value = obj.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or invalid {name}")
    return value


def _parse_date(value: object, field: str) -> date:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"Invalid {field}; expected ISO calendar date")
    return date.fromisoformat(value)


def _reject_duplicate_keys(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_limited(path: Path, root: Path, limit: int) -> str:
    # Only ordinary files inside the corpus may be read, never linked records.
    if path.is_symlink() or path.resolve() != path or not path.is_relative_to(root):
        raise ValueError("Unsafe corpus path")
    if not path.is_file():
        raise ValueError(f"Missing corpus file: {path.name}")
    with path.open("rb") as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Oversized corpus file: {path.name}")
    text = data.decode("utf-8")
    if "\x00" in text or not text.strip():
        raise ValueError(f"Invalid text in {path.name}")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _validate_source(entry: dict) -> None:
    publisher = _text_field(entry, "publisher")
    expected_domain = PUBLISHER_DOMAINS.get(publisher)
    if expected_domain is None:
        raise ValueError("Publisher not on the public-source allowlist")
    url = urlsplit(_text_field(entry, "source_url"))
    host = url.hostname or ""
    if (
        url.scheme != "https"
        or url.username is not None
        or url.password is not None
        or url.port is not None
        or not (host == expected_domain or host.endswith("." + expected_domain))
    ):
        raise ValueError("Source URL is outside the approved publisher domain")


def load_public_corpus(settings: RagSettings) -> tuple[dict, tuple[CorpusDocument, ...]]:
    """Verify manifest and text before any doc can enter an index.

    This checks provenance metadata and content integrity, not whether every
    statement is current or correct. No network connection is made.
    """
    root = settings.corpus_directory
    if root.resolve() != root or root.is_symlink():
        raise ValueError("Corpus directory must not redirect outside its location")
    raw = _read_limited(settings.manifest_path, root, MAX_MANIFEST_BYTES)
    manifest = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be a JSON object")
    if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1:
        raise ValueError("Unsupported corpus schema")
    if manifest.get("scope") != "public_financial_education_india":
        raise ValueError("Invalid public-corpus scope")
    if manifest.get("hash_algorithm") != "sha256_utf8_lf":
        raise ValueError("Unsupported corpus hash algorithm")
    _text_field(manifest, "corpus_version")
    _text_field(manifest, "company")
    retrieved = _parse_date(manifest.get("retrieved_on"), "retrieved_on")
    entries = manifest.get("documents")
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_DOCUMENTS:
        raise ValueError("Manifest document count is invalid")
    ids: set[str] = set()
    hashes: set[str] = set()
    documents = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != DOCUMENT_FIELDS:
            raise ValueError("Invalid document schema")
        doc_id = _text_field(entry, "id")
        if not re.fullmatch(r"RAG-[0-9]{3,6}", doc_id) or doc_id in ids:
            raise ValueError("Invalid or duplicate RAG document ID")
        ids.add(doc_id)
        for field in (
            "title", "source_title", "source_reference", "source_version",
            "category", "language", "approval_status", "content_type",
        ):
            _text_field(entry, field)
        if entry["category"] not in CATEGORIES:
            raise ValueError("Unsupported financial category")
        if entry["language"] not in ALLOWED_LANGUAGES:
            raise ValueError("Unsupported document language")
        if entry["approval_status"] != "approved_public_demo":
            raise ValueError("Document is not approved for public demo indexing")
        if entry["content_type"] != "original_educational_summary":
            raise ValueError("Unsupported document content type")
        if type(entry["time_sensitive"]) is not bool:
            raise ValueError("time_sensitive must be boolean")
        if _parse_date(entry["retrieved_on"], "retrieved_on") != retrieved:
            raise ValueError("Unexpected document retrieval date")
        if entry["source_date"] is not None:
            if _parse_date(entry["source_date"], "source_date") > retrieved:
                raise ValueError("Source date is after retrieval")
        _validate_source(entry)
        relative = f"documents/{doc_id}.txt"
        if entry["path"] != relative:
            raise ValueError("Invalid document path")
        expected_hash = _text_field(entry, "sha256")
        if not re.fullmatch(r"[a-f0-9]{64}", expected_hash):
            raise ValueError("Invalid SHA-256")
        text = _read_limited(root / relative, root, MAX_DOCUMENT_BYTES)
        if text.splitlines()[0] != entry["title"]:
            raise ValueError("Document title does not match manifest")
        if canonical_hash(text) != expected_hash:
            raise ValueError(f"Content hash mismatch: {doc_id}")
        if expected_hash in hashes:
            raise ValueError("Duplicate document content")
        hashes.add(expected_hash)
        documents.append(CorpusDocument(**entry, text=text))
    return manifest, tuple(documents)


def report(settings: RagSettings) -> dict:
    manifest, documents = load_public_corpus(settings)
    return {
        "corpus_version": manifest["corpus_version"],
        "total_documents": len(documents),
        "unique_ids": len({doc.id for doc in documents}),
        "unique_content_hashes": len({doc.sha256 for doc in documents}),
        "official_publishers": len({doc.publisher for doc in documents}),
        "categories": dict(sorted(Counter(doc.category for doc in documents).items())),
        "languages": dict(sorted(Counter(doc.language for doc in documents).items())),
        "total_words": sum(len(doc.text.split()) for doc in documents),
        "time_sensitive_documents": sum(doc.time_sensitive for doc in documents),
        "integrity_passed": True,
        "prototype_only": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate the public demo corpus.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        result = report(RagSettings(project_root=args.root))
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(1, f"[FAIL] Corpus validation: {exc}\n")
    print("FINVOICE AI - PUBLIC RAG KNOWLEDGE BASE")
    print(json.dumps(result, ensure_ascii=False, indent=4))
    print("[PASS] Manifest and document integrity validated.")


if __name__ == "__main__":
    main()
