"""Task 01 foundation tests; intentionally require no RAG dependencies."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from finvoice_ai.rag import RagSettings


class TestRagSettings(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name).resolve()

    def test_disabled_by_default(self):
        self.assertFalse(RagSettings.from_env(self.root, {}).enabled)

    def test_explicit_enable(self):
        settings = RagSettings.from_env(self.root, {"FINVOICE_RAG_ENABLED": "true"})
        self.assertTrue(settings.enabled)

    def test_explicit_disable(self):
        self.assertFalse(
            RagSettings.from_env(self.root, {"FINVOICE_RAG_ENABLED": "0"}).enabled
        )

    def test_invalid_flag_fails_closed(self):
        with self.assertRaises(ValueError):
            RagSettings.from_env(self.root, {"FINVOICE_RAG_ENABLED": "yes"})

    def test_non_boolean_flag_rejected(self):
        with self.assertRaises(TypeError):
            RagSettings(self.root, enabled="true")

    def test_invalid_candidate_count(self):
        with self.assertRaises(ValueError):
            RagSettings(self.root, candidate_k=0)

    def test_invalid_top_k(self):
        with self.assertRaises(ValueError):
            RagSettings(self.root, top_k=0)

    def test_invalid_rrf_k(self):
        with self.assertRaises(ValueError):
            RagSettings(self.root, rrf_k=0)

    def test_top_k_cannot_exceed_candidates(self):
        with self.assertRaises(ValueError):
            RagSettings(self.root, candidate_k=2, top_k=3)

    def test_boolean_count_rejected(self):
        with self.assertRaises(TypeError):
            RagSettings(self.root, top_k=True)

    def test_paths_and_defaults(self):
        settings = RagSettings.from_env(self.root, {})
        self.assertEqual(settings.corpus_directory, self.root / "knowledge_base" / "rag")
        self.assertEqual(
            settings.manifest_path, self.root / "knowledge_base" / "rag" / "manifest.json"
        )
        self.assertEqual(settings.index_directory, self.root / "models" / "rag")
        self.assertEqual(settings.embedding_model, "intfloat/multilingual-e5-small")
        self.assertEqual((settings.candidate_k, settings.top_k, settings.rrf_k), (12, 5, 60))

    def test_configuration_creates_no_files(self):
        RagSettings.from_env(self.root, {"FINVOICE_RAG_ENABLED": "1"})
        self.assertEqual(list(self.root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
