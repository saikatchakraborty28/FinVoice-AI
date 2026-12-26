"""Regression tests for deterministic public RAG ingestion."""

import hashlib
import json
import re
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finvoice_ai.rag.chunking import ChunkSettings, chunk_document
from finvoice_ai.rag.config import RagSettings
from finvoice_ai.rag.corpus_manifest import canonical_hash, load_public_corpus
from finvoice_ai.rag.ingestion import (
    ingest_public_corpus,
    write_chunk_artifact,
)


class TestChunking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, documents = load_public_corpus(RagSettings(ROOT))
        cls.document = documents[0]

    def doc(self, body, **changes):
        source = f"{self.document.title}\n\n{body}\n"
        return replace(
            self.document, text=source, sha256=canonical_hash(source), **changes
        )

    def assert_coverage(self, document, settings, chunks):
        text = document.text.replace("\r\n", "\n").replace("\r", "\n")
        words = list(re.finditer(r"\S+", text[len(document.title) + 1:]))
        expected = [word.group() for word in words]
        previous_end = 0
        for ordinal, chunk in enumerate(chunks, 1):
            self.assertEqual(chunk.ordinal, ordinal)
            self.assertEqual(chunk.document_id, document.id)
            self.assertLessEqual(chunk.start_word, previous_end)
            self.assertGreater(chunk.end_word, previous_end)
            self.assertLessEqual(previous_end - chunk.start_word, settings.overlap_words)
            self.assertLessEqual(chunk.word_count, settings.max_words)
            self.assertLessEqual(len(chunk.text), settings.max_chars)
            self.assertEqual(chunk.text, text[chunk.start_char:chunk.end_char])
            self.assertEqual(
                re.findall(r"\S+", chunk.text),
                expected[chunk.start_word:chunk.end_word],
            )
            self.assertEqual(chunk.sha256, canonical_hash(chunk.text))
            self.assertEqual(chunk.document_sha256, document.sha256)
            previous_end = chunk.end_word
        self.assertEqual(chunks[0].start_word, 0)
        self.assertEqual(previous_end, len(expected))
        self.assertEqual(len({chunk.chunk_id for chunk in chunks}), len(chunks))

    def test_invalid_bounds(self):
        for values in (
            {"max_words": 1}, {"max_words": 513}, {"overlap_words": -1},
            {"max_chars": 31}, {"max_chars": 8001},
            {"max_words": 5, "overlap_words": 5},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ChunkSettings(**values)

    def test_invalid_types(self):
        for values in (
            {"max_words": True}, {"max_chars": 50.0}, {"overlap_words": "2"},
        ):
            with self.subTest(values=values), self.assertRaises(TypeError):
                ChunkSettings(**values)

    def test_short_document_kept_intact(self):
        doc = self.doc("A short sentence. Another short sentence.")
        chunks = chunk_document(doc)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "A short sentence. Another short sentence.")
        self.assertEqual(chunks[0].embedding_text, f"{doc.title}\n\n{chunks[0].text}")

    def test_long_document_complete_word_coverage(self):
        doc = self.doc(" ".join(f"word{i}" for i in range(1000)))
        settings = ChunkSettings(max_words=40, overlap_words=10)
        chunks = chunk_document(doc, settings)
        self.assertGreater(len(chunks), 1)
        self.assert_coverage(doc, settings, chunks)
        self.assertEqual(chunks[0].end_word - chunks[1].start_word, 10)

    def test_prefer_sentence_boundary(self):
        doc = self.doc("One two three four. Five six seven eight. Nine ten eleven twelve.")
        settings = ChunkSettings(max_words=6, overlap_words=1)
        chunks = chunk_document(doc, settings)
        self.assertTrue(chunks[0].text.endswith("four."))
        self.assert_coverage(doc, settings, chunks)

    def test_prefer_paragraph_boundary(self):
        doc = self.doc("One two three four\n\nFive six. Seven eight nine ten eleven.")
        settings = ChunkSettings(max_words=6, overlap_words=0)
        chunks = chunk_document(doc, settings)
        self.assertEqual(chunks[0].text, "One two three four")
        self.assert_coverage(doc, settings, chunks)

    def test_multilingual_boundaries(self):
        for language, sentence in (
            ("hi", "एक दो तीन चार। पाँच छह सात आठ।"),
            ("bn", "এক দুই তিন চার। পাঁচ ছয় সাত আট।"),
        ):
            with self.subTest(language=language):
                doc = self.doc(" ".join([sentence] * 5), language=language)
                settings = ChunkSettings(max_words=6, overlap_words=1)
                chunks = chunk_document(doc, settings)
                self.assertTrue(chunks[0].text.endswith("।"))
                self.assertTrue(all(chunk.language == language for chunk in chunks))
                self.assert_coverage(doc, settings, chunks)

    def test_character_limit_and_overlap_progress(self):
        doc = self.doc(" ".join(["a", "b", "c", "d", "x" * 32] * 10))
        settings = ChunkSettings(max_words=8, overlap_words=5, max_chars=32)
        self.assert_coverage(doc, settings, chunk_document(doc, settings))

    def test_zero_overlap(self):
        doc = self.doc(" ".join(["word"] * 50))
        settings = ChunkSettings(max_words=10, overlap_words=0)
        chunks = chunk_document(doc, settings)
        self.assertEqual(len(chunks), 5)
        self.assert_coverage(doc, settings, chunks)

    def test_oversized_unbroken_word_rejected(self):
        doc = self.doc("x" * 33)
        with self.assertRaises(ValueError):
            chunk_document(doc, ChunkSettings(max_chars=32))

    def test_windows_line_endings_keep_offsets_and_hashes(self):
        doc = self.doc("One two three.\n\nFour five six.")
        crlf = replace(doc, text=doc.text.replace("\n", "\r\n"))
        self.assertEqual(chunk_document(doc), chunk_document(crlf))

    def test_invalid_title_rejected(self):
        with self.assertRaises(ValueError):
            chunk_document(replace(self.doc("A sentence."), title="Different title"))

    def test_empty_body_rejected(self):
        with self.assertRaises(ValueError):
            chunk_document(self.doc("  "))

    def test_changed_document_rejected(self):
        doc = self.doc("A sentence.")
        with self.assertRaises(ValueError):
            chunk_document(replace(doc, text=doc.text + "Changed"))

    def test_unapproved_document_rejected(self):
        doc = self.doc("A sentence.", approval_status="private")
        with self.assertRaises(ValueError):
            chunk_document(doc)

    def test_metadata_copied_exactly(self):
        doc = self.doc("A sentence.")
        chunk = chunk_document(doc)[0]
        for field in (
            "title", "category", "language", "publisher", "source_title",
            "source_url", "source_reference", "source_date", "source_version",
            "retrieved_on", "approval_status", "content_type", "time_sensitive", "path",
        ):
            self.assertEqual(getattr(chunk, field), getattr(doc, field))


class TestIngestion(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = RagSettings(Path(folder.name))
        self.settings.corpus_directory.parent.mkdir()
        shutil.copytree(ROOT / "knowledge_base" / "rag", self.settings.corpus_directory)

    def test_complete_default_corpus(self):
        result = ingest_public_corpus(self.settings)
        stats = result.statistics()
        self.assertEqual(stats["documents"], 29)
        self.assertEqual(stats["documents_with_chunks"], 29)
        self.assertEqual(stats["total_chunks"], 29)
        self.assertEqual(stats["unique_chunk_ids"], 29)
        self.assertTrue(stats["integrity_passed"])
        self.assertFalse(stats["model_token_limit_validated"])
        self.assertTrue(stats["prototype_only"])
        self.assertFalse(self.settings.index_directory.exists())
        _, docs = load_public_corpus(self.settings)
        for chunk, doc in zip(result.chunks, docs, strict=True):
            self.assertEqual(chunk.text, doc.text.partition("\n")[2].strip())
            self.assertEqual(chunk.document_id, doc.id)

    def test_repeatable_fingerprints(self):
        first = ingest_public_corpus(self.settings)
        second = ingest_public_corpus(self.settings)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.chunk_set_sha256, second.chunk_set_sha256)
        changed = ingest_public_corpus(self.settings, ChunkSettings(max_words=100))
        self.assertNotEqual(first.chunk_set_sha256, changed.chunk_set_sha256)
        self.assertEqual(first.manifest_sha256, changed.manifest_sha256)

    def test_artifact_write_and_hash(self):
        result = ingest_public_corpus(self.settings)
        target = write_chunk_artifact(self.settings, result)
        first = target.read_bytes()
        loaded = json.loads(first)
        fingerprint = loaded.pop("chunk_set_sha256")
        canonical = json.dumps(
            loaded, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        self.assertEqual(fingerprint, hashlib.sha256(canonical).hexdigest())
        self.assertEqual(fingerprint, result.chunk_set_sha256)
        self.assertEqual(target, self.settings.index_directory / "chunks.json")
        self.assertEqual(write_chunk_artifact(self.settings, result).read_bytes(), first)
        self.assertEqual(sorted(p.name for p in target.parent.iterdir()), ["chunks.json"])

    def test_invalidation_before_artifact_write(self):
        source = self.settings.corpus_directory / "documents" / "RAG-001.txt"
        with source.open("a", encoding="utf-8") as handle:
            handle.write("Changed document.")
        with self.assertRaises(ValueError):
            ingest_public_corpus(self.settings)
        self.assertFalse(self.settings.index_directory.exists())

    def test_unlisted_file_not_ingested(self):
        (self.settings.corpus_directory / "documents" / "private.txt").write_text(
            "SYNTHETIC_PRIVATE_SENTINEL", encoding="utf-8"
        )
        result = ingest_public_corpus(self.settings)
        self.assertNotIn("SYNTHETIC_PRIVATE_SENTINEL", json.dumps(result.to_dict()))
        self.assertEqual(result.document_count, 29)


if __name__ == "__main__":
    unittest.main()
