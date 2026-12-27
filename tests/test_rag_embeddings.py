"""Offline regression tests. Fake model inference is never a live E5 claim."""

from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finvoice_ai.rag import embeddings
from finvoice_ai.rag.chunking import ChunkSettings
from finvoice_ai.rag.config import RagSettings
from finvoice_ai.rag.embedding_index import (
    SMOKE_QUESTIONS,
    build_embeddings,
    load_embeddings,
    semantic_smoke,
    validate_artifact,
    write_embeddings,
)
from finvoice_ai.rag.embeddings import (
    DIMENSION,
    MAX_TOKENS,
    EmbeddingBatch,
    OnnxE5Encoder,
    mean_pool_normalize,
    prepare_texts,
    validate_vectors,
    verify_file,
)
from finvoice_ai.rag.ingestion import ingest_public_corpus


class FakeTokenizer:
    def __init__(self):
        self.seen = []
        self.truncation_disabled = False
        self.padding_disabled = False

    def no_truncation(self):
        self.truncation_disabled = True

    def no_padding(self):
        self.padding_disabled = True

    def token_to_id(self, token):
        return 1 if token == "<pad>" else None

    def encode_batch(self, texts, add_special_tokens):
        assert add_special_tokens is True
        self.seen.extend(texts)
        result = []
        for text in texts:
            ids = [0] + [3 + len(word) % 13 for word in text.split()] + [2]
            result.append(SimpleNamespace(
                ids=ids, attention_mask=[1] * len(ids), type_ids=[0] * len(ids)
            ))
        return result


class FakeSession:
    def __init__(self):
        self.feeds = []

    def get_inputs(self):
        return [
            SimpleNamespace(name=name, type="tensor(int64)")
            for name in ("input_ids", "attention_mask", "token_type_ids")
        ]

    def get_outputs(self):
        return [SimpleNamespace(name="last_hidden_state")]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, outputs, feed):
        assert outputs == ["last_hidden_state"]
        self.feeds.append(feed)
        ids = feed["input_ids"]
        hidden = np.zeros((*ids.shape, DIMENSION), dtype=np.float32)
        hidden[..., 0] = 1
        hidden[..., 1] = ids
        return [hidden]


def fake_encoder():
    encoder = OnnxE5Encoder(FakeTokenizer(), FakeSession())
    # Simulate a verified loader only inside this test suite.
    encoder.model_files_verified = True
    return encoder


class TestEmbeddingMath(unittest.TestCase):
    def test_prefixes_in_all_languages(self):
        texts = ["Financial education", "बैंक जमा", "ব্যাংক আমানত"]
        self.assertEqual(prepare_texts(texts, "query"), [f"query: {t}" for t in texts])
        self.assertEqual(prepare_texts(texts, "passage"), [f"passage: {t}" for t in texts])

    def test_invalid_inputs(self):
        for texts, kind, error in (
            ([], "query", ValueError),
            ("text", "query", ValueError),
            (["  "], "query", ValueError),
            (["a\x00b"], "query", ValueError),
            (["a" * 16001], "query", ValueError),
            ([7], "query", TypeError),
            (["text"], "other", ValueError),
        ):
            with self.subTest(texts_type=type(texts).__name__, kind=kind):
                with self.assertRaises(error):
                    prepare_texts(texts, kind)

    def test_masked_pooling_excludes_padding(self):
        hidden = np.zeros((1, 3, DIMENSION), dtype=np.float32)
        hidden[0, 0, 0] = 3
        hidden[0, 1, 1] = 4
        hidden[0, 2, 2] = 999
        result = mean_pool_normalize(hidden, np.array([[1, 1, 0]]))
        self.assertAlmostEqual(float(result[0, 0]), 0.6, places=6)
        self.assertAlmostEqual(float(result[0, 1]), 0.8, places=6)
        self.assertEqual(result[0, 2], 0)
        validate_vectors(result, 1)

    def test_invalid_masks(self):
        hidden = np.ones((1, 2, DIMENSION), dtype=np.float32)
        for mask in (np.array([[0, 0]]), np.array([[1, 2]]), np.array([[1]])):
            with self.subTest(mask=mask.tolist()), self.assertRaises(ValueError):
                mean_pool_normalize(hidden, mask)

    def test_nonfinite_hidden_rejected(self):
        hidden = np.ones((1, 2, DIMENSION), dtype=np.float32)
        hidden[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            mean_pool_normalize(hidden, np.ones((1, 2), dtype=np.int64))

    def test_zero_norm_rejected(self):
        with self.assertRaises(ValueError):
            mean_pool_normalize(
                np.zeros((1, 2, DIMENSION), dtype=np.float32),
                np.ones((1, 2), dtype=np.int64),
            )

    def test_bad_vector_shape_dtype_and_norm(self):
        for data in (
            np.ones((1, 383), dtype=np.float32),
            np.ones((1, DIMENSION), dtype=np.float64),
            np.ones((1, DIMENSION), dtype=np.float32),
            np.full((1, DIMENSION), np.nan, dtype=np.float32),
        ):
            with self.subTest(shape=data.shape, dtype=data.dtype):
                with self.assertRaises(ValueError):
                    validate_vectors(data, 1)


class TestEncoder(unittest.TestCase):
    def test_batching_and_unicode(self):
        encoder = fake_encoder()
        result = encoder.encode(["bank", "बैंक ऋण", "ব্যাংক ঋণ"], kind="query", batch_size=2)
        self.assertEqual(result.vectors.shape, (3, DIMENSION))
        self.assertEqual(result.token_counts, (4, 5, 5))
        self.assertEqual(len(encoder.session.feeds), 2)
        self.assertEqual(encoder.tokenizer.seen, [
            "query: bank", "query: बैंक ऋण", "query: ব্যাংক ঋণ",
        ])
        self.assertTrue(encoder.tokenizer.truncation_disabled)
        self.assertTrue(encoder.tokenizer.padding_disabled)
        first = encoder.session.feeds[0]
        self.assertEqual(first["input_ids"][0, -1], 1)
        self.assertEqual(first["attention_mask"][0, -1], 0)
        validate_vectors(result.vectors, 3)

    def test_passage_prefix_and_title(self):
        encoder = fake_encoder()
        encoder.encode(["A title\n\nA document"], kind="passage")
        self.assertEqual(encoder.tokenizer.seen, ["passage: A title\n\nA document"])

    def test_maximum_token_budget(self):
        encoder = fake_encoder()
        # Fake tokenizer adds a prefix token and two special tokens.
        result = encoder.encode(["x " * (MAX_TOKENS - 3)], kind="query")
        self.assertEqual(result.token_counts, (MAX_TOKENS,))

    def test_token_overflow_never_runs_model(self):
        encoder = fake_encoder()
        with self.assertRaises(ValueError):
            encoder.encode(["x " * (MAX_TOKENS - 2)], kind="query")
        self.assertEqual(encoder.session.feeds, [])

    def test_invalid_batch_sizes(self):
        for batch in (0, 17, True, 2.5):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                fake_encoder().encode(["x"], kind="query", batch_size=batch)

    def test_wrong_provider_rejected(self):
        session = FakeSession()
        with patch.object(session, "get_providers", return_value=["CUDAExecutionProvider"]):
            with self.assertRaises(ValueError):
                OnnxE5Encoder(FakeTokenizer(), session)

    def test_wrong_graph_output_rejected(self):
        session = FakeSession()
        with patch.object(session, "get_outputs", return_value=[SimpleNamespace(name="other")]):
            with self.assertRaises(ValueError):
                OnnxE5Encoder(FakeTokenizer(), session)

    def test_bad_pad_token_rejected(self):
        tokenizer = FakeTokenizer()
        with patch.object(tokenizer, "token_to_id", return_value=None):
            with self.assertRaises(ValueError):
                OnnxE5Encoder(tokenizer, FakeSession())

    def test_file_hash_verification(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.onnx"
            path.write_bytes(b"test fixture")
            verify_file(path, hashlib.sha256(b"test fixture").hexdigest())
            with self.assertRaises(ValueError):
                verify_file(path, "0" * 64)

    def test_loader_uses_fixed_revision_and_offline_default(self):
        with tempfile.TemporaryDirectory() as folder:
            settings = RagSettings(Path(folder))
            asset = Path(folder) / "fixture"
            asset.write_bytes(b"test fixture")
            digest = hashlib.sha256(b"test fixture").hexdigest()
            calls = []

            def download(**kwargs):
                calls.append(kwargs)
                return str(asset)

            fake_modules = {
                "huggingface_hub": SimpleNamespace(hf_hub_download=download),
                "tokenizers": SimpleNamespace(
                    Tokenizer=SimpleNamespace(from_file=lambda _path: FakeTokenizer())
                ),
                "onnxruntime": SimpleNamespace(
                    InferenceSession=lambda *args, **kwargs: FakeSession(),
                    SessionOptions=SimpleNamespace,
                ),
            }
            with (
                patch.dict(sys.modules, fake_modules),
                patch.object(embeddings, "MODEL_SHA256", digest),
                patch.object(embeddings, "TOKENIZER_SHA256", digest),
            ):
                encoder = OnnxE5Encoder.load(settings)
                self.assertTrue(encoder.model_files_verified)
                OnnxE5Encoder.load(settings, allow_download=True)
            self.assertEqual(len(calls), 4)
            self.assertEqual([c["local_files_only"] for c in calls], [True, True, False, False])
            for call in calls:
                self.assertEqual(call["repo_id"], settings.embedding_model)
                self.assertEqual(call["revision"], embeddings.MODEL_REVISION)
                self.assertIs(call["token"], False)
                self.assertEqual(call["endpoint"], "https://huggingface.co")
                self.assertEqual(call["cache_dir"], str(settings.index_directory / "hf_cache"))


class TestEmbeddingArtifact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ingestion = ingest_public_corpus(RagSettings(ROOT))
        cls.artifact = build_embeddings(cls.ingestion, fake_encoder())

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.settings = RagSettings(Path(folder.name))

    def test_one_vector_per_chunk(self):
        self.assertEqual(self.artifact.vectors.shape, (29, DIMENSION))
        self.assertEqual(self.artifact.chunk_ids, tuple(c.chunk_id for c in self.ingestion.chunks))
        self.assertEqual(len(self.artifact.token_counts), 29)
        validate_artifact(self.artifact, self.ingestion)

    def test_unverified_encoder_rejected(self):
        encoder = OnnxE5Encoder(FakeTokenizer(), FakeSession())
        with self.assertRaises(ValueError):
            build_embeddings(self.ingestion, encoder)

    def test_roundtrip_without_pickle(self):
        target = write_embeddings(self.settings, self.ingestion, self.artifact)
        output = load_embeddings(self.settings, self.ingestion)
        self.assertEqual(target.name, "embeddings.npz")
        self.assertEqual(output.metadata, self.artifact.metadata)
        np.testing.assert_array_equal(output.vectors, self.artifact.vectors)
        self.assertEqual([p.name for p in target.parent.iterdir()], ["embeddings.npz"])

    def test_vector_tampering_checks_hash(self):
        vectors = self.artifact.vectors.copy()
        vectors[0] *= -1
        with self.assertRaises(ValueError):
            validate_artifact(replace(self.artifact, vectors=vectors), self.ingestion)

    def test_token_count_tampering(self):
        counts = list(self.artifact.token_counts)
        counts[0] += 1
        metadata = {**self.artifact.metadata, "token_counts": counts}
        with self.assertRaises(ValueError):
            validate_artifact(replace(self.artifact, metadata=metadata), self.ingestion)

    def test_out_of_range_token_metadata(self):
        counts = list(self.artifact.token_counts)
        counts[0] = MAX_TOKENS + 1
        with self.assertRaises(ValueError):
            validate_artifact(
                replace(self.artifact, metadata={**self.artifact.metadata, "token_counts": counts}),
                self.ingestion,
            )

    def test_stale_chunking_settings_rejected(self):
        changed = ingest_public_corpus(RagSettings(ROOT), ChunkSettings(max_words=110))
        with self.assertRaises(ValueError):
            validate_artifact(self.artifact, changed)

    def test_changed_chunk_order_rejected(self):
        changed = replace(self.ingestion, chunks=tuple(reversed(self.ingestion.chunks)))
        with self.assertRaises(ValueError):
            validate_artifact(self.artifact, changed)

    def test_unsafe_pickle_archive_rejected(self):
        target = self.settings.index_directory / "embeddings.npz"
        target.parent.mkdir(parents=True)
        np.savez(target, vectors=np.array([{}], dtype=object), metadata=np.asarray("{}"))
        with self.assertRaises(ValueError):
            load_embeddings(self.settings, self.ingestion)

    def test_manifest_tampering_prevents_embedding(self):
        folder = self.settings.corpus_directory.parent
        folder.mkdir()
        shutil.copytree(ROOT / "knowledge_base" / "rag", self.settings.corpus_directory)
        path = self.settings.corpus_directory / "documents" / "RAG-001.txt"
        with path.open("a", encoding="utf-8") as handle:
            handle.write("Changed text")
        with self.assertRaises(ValueError):
            ingest_public_corpus(self.settings)

    def test_smoke_scoring_with_simulated_semantics(self):
        ids = {c.embedding_text: i for i, c in enumerate(self.ingestion.chunks)}
        by_doc = {c.document_id: i for i, c in enumerate(self.ingestion.chunks)}
        query_to_doc = {query: doc for _, query, doc in SMOKE_QUESTIONS}

        class FixtureEncoder:
            model_files_verified = True

            def encode(self, texts, *, kind, batch_size):
                vectors = np.zeros((len(texts), DIMENSION), dtype=np.float32)
                for index, text in enumerate(texts):
                    location = ids[text] if kind == "passage" else by_doc[query_to_doc[text]]
                    vectors[index, location] = 1.0
                return EmbeddingBatch(vectors, (10,) * len(texts))

        encoder = FixtureEncoder()
        artifact = build_embeddings(self.ingestion, encoder)
        summary = semantic_smoke(self.ingestion, artifact, encoder)
        self.assertEqual(summary["top_1_hits"], 9)
        self.assertEqual(summary["top_3_hits"], 9)
        self.assertTrue(summary["review_target_met"])
        self.assertTrue(summary["diagnostic_only"])


if __name__ == "__main__":
    unittest.main()
