"""Public corpus integrity regression tests."""

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finvoice_ai.rag.config import RagSettings
from finvoice_ai.rag.corpus_manifest import (
    canonical_hash,
    load_public_corpus,
    report,
)


class TestPublicCorpus(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = RagSettings(Path(folder.name))
        self.settings.corpus_directory.parent.mkdir()
        shutil.copytree(ROOT / "knowledge_base" / "rag", self.settings.corpus_directory)

    def mutate(self, callback):
        manifest = json.loads(self.settings.manifest_path.read_text(encoding="utf-8"))
        callback(manifest)
        self.settings.manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False), encoding="utf-8"
        )

    def assert_invalid(self):
        with self.assertRaises(ValueError):
            load_public_corpus(self.settings)

    def test_corpus_statistics(self):
        stats = report(self.settings)
        self.assertEqual(stats["total_documents"], 29)
        self.assertEqual(stats["unique_ids"], 29)
        self.assertEqual(stats["unique_content_hashes"], 29)
        self.assertEqual(stats["official_publishers"], 7)
        self.assertEqual(len(stats["categories"]), 9)
        self.assertEqual(stats["languages"], {"en": 29})
        self.assertTrue(stats["integrity_passed"])
        self.assertTrue(stats["prototype_only"])

    def test_metadata_and_read_only_paths(self):
        _, docs = load_public_corpus(self.settings)
        self.assertTrue(all(doc.id.startswith("RAG-") for doc in docs))
        self.assertTrue(all(doc.source_url.startswith("https://") for doc in docs))
        self.assertTrue(all(doc.approval_status == "approved_public_demo" for doc in docs))
        self.assertFalse(self.settings.index_directory.exists())

    def test_unlisted_files_are_not_loaded(self):
        (self.settings.corpus_directory / "documents" / "private.txt").write_text(
            "synthetic sentinel", encoding="utf-8"
        )
        self.assertEqual(len(load_public_corpus(self.settings)[1]), 29)

    def test_windows_line_ending_equivalence(self):
        path = self.settings.corpus_directory / "documents" / "RAG-001.txt"
        text = path.read_text(encoding="utf-8")
        path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
        self.assertEqual(len(load_public_corpus(self.settings)[1]), 29)
        self.assertEqual(canonical_hash("a\r\nb"), canonical_hash("a\nb"))

    def test_content_tampering(self):
        path = self.settings.corpus_directory / "documents" / "RAG-001.txt"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(" Unauthorized edit.")
        self.assert_invalid()

    def test_missing_document(self):
        (self.settings.corpus_directory / "documents" / "RAG-001.txt").unlink()
        self.assert_invalid()

    def test_duplicate_id(self):
        self.mutate(lambda m: m["documents"].append(dict(m["documents"][0])))
        self.assert_invalid()

    def test_duplicate_content(self):
        _, docs = load_public_corpus(self.settings)
        first = docs[0]
        new_path = self.settings.corpus_directory / "documents" / "RAG-030.txt"
        new_path.write_text(first.text, encoding="utf-8")
        self.mutate(
            lambda m: m["documents"].append({
                **m["documents"][0], "id": "RAG-030", "path": "documents/RAG-030.txt"
            })
        )
        self.assert_invalid()

    def test_path_traversal_rejected(self):
        self.mutate(lambda m: m["documents"][0].update(path="../financial_kb.json"))
        self.assert_invalid()

    def test_legacy_id_rejected(self):
        self.mutate(lambda m: m["documents"][0].update(id="KB001"))
        self.assert_invalid()

    def test_unapproved_document_rejected(self):
        self.mutate(lambda m: m["documents"][0].update(approval_status="private"))
        self.assert_invalid()

    def test_untrusted_publisher_rejected(self):
        self.mutate(lambda m: m["documents"][0].update(publisher="Unapproved lender"))
        self.assert_invalid()

    def test_forged_source_domain_rejected(self):
        self.mutate(
            lambda m: m["documents"][0].update(source_url="https://sebi.gov.in.example.com/")
        )
        self.assert_invalid()

    def test_insecure_url_rejected(self):
        self.mutate(lambda m: m["documents"][0].update(source_url="http://sebi.gov.in/"))
        self.assert_invalid()

    def test_url_with_credentials_rejected(self):
        self.mutate(lambda m: m["documents"][0].update(source_url="https://x@sebi.gov.in/"))
        self.assert_invalid()

    def test_invalid_metadata_date(self):
        self.mutate(lambda m: m["documents"][0].update(source_date="2026-99-99"))
        self.assert_invalid()

    def test_future_source_date(self):
        self.mutate(lambda m: m["documents"][0].update(source_date="2027-01-01"))
        self.assert_invalid()

    def test_unapproved_content_type(self):
        self.mutate(lambda m: m["documents"][0].update(content_type="customer_record"))
        self.assert_invalid()

    def test_unsupported_schema(self):
        self.mutate(lambda m: m.update(schema_version=99))
        self.assert_invalid()

    def test_missing_metadata(self):
        self.mutate(lambda m: m["documents"][0].pop("source_reference"))
        self.assert_invalid()

    def test_duplicate_json_keys(self):
        raw = self.settings.manifest_path.read_text(encoding="utf-8")
        self.settings.manifest_path.write_text(
            raw.replace('{', '{"schema_version": 1,', 1), encoding="utf-8"
        )
        self.assert_invalid()

    def test_symlink_rejected_where_supported(self):
        path = self.settings.corpus_directory / "documents" / "RAG-001.txt"
        target = self.settings.project_root / "outside.txt"
        shutil.copyfile(path, target)
        path.unlink()
        try:
            path.symlink_to(target)
        except (OSError, NotImplementedError):
            # Windows may prohibit symlinks; path-traversal checks still run.
            path.write_bytes(target.read_bytes())
            self.assertEqual(len(load_public_corpus(self.settings)[1]), 29)
        else:
            self.assert_invalid()


if __name__ == "__main__":
    unittest.main()
