"""Local CPU multilingual E5 inference, without silent token truncation."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import EMBEDDING_MODEL, RagSettings

MODEL_REVISION = "fd1525a9fd15316a2d503bf26ab031a61d056e98"
MODEL_FILE = "onnx/model.onnx"
TOKENIZER_FILE = "onnx/tokenizer.json"
MODEL_SHA256 = "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665"
TOKENIZER_SHA256 = "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"
DIMENSION = 384
MAX_TOKENS = 512
MAX_INPUT_CHARS = 16_000
EMBEDDING_VERSION = "e5-onnx-mean-l2-v1"
PROVIDER = "CPUExecutionProvider"


def model_signature() -> dict:
    return {
        "model": EMBEDDING_MODEL,
        "revision": MODEL_REVISION,
        "model_sha256": MODEL_SHA256,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "embedding_version": EMBEDDING_VERSION,
        "dimension": DIMENSION,
        "max_tokens": MAX_TOKENS,
        "provider": PROVIDER,
        "dtype": "float32",
        "normalized": True,
    }


def verify_file(path: Path, expected: str) -> None:
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"Model asset SHA-256 mismatch: {path.name}")


def prepare_texts(texts: Sequence[str], kind: str) -> list[str]:
    """E5 requires English role prefixes even on non-English inputs."""
    if kind not in ("query", "passage"):
        raise ValueError("Embedding kind must be query or passage")
    if not isinstance(texts, (tuple, list)) or not texts:
        raise ValueError("Expected a non-empty list or tuple of texts")
    result = []
    for text in texts:
        if not isinstance(text, str):
            raise TypeError("Embedding text must be a string")
        if not text.strip() or len(text) > MAX_INPUT_CHARS or "\x00" in text:
            raise ValueError("Empty, oversized or invalid embedding text")
        result.append(f"{kind}: {text.strip()}")
    return result


def validate_vectors(vectors: np.ndarray, count: int) -> None:
    if (
        not isinstance(vectors, np.ndarray)
        or vectors.shape != (count, DIMENSION)
        or vectors.dtype != np.dtype("float32")
        or not np.isfinite(vectors).all()
    ):
        raise ValueError("Invalid embedding shape, dtype or numeric values")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=0, atol=2e-5):
        raise ValueError("Embeddings must have unit L2 norm")


def mean_pool_normalize(hidden: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Attention-masked mean pooling followed by L2 normalization."""
    if (
        hidden.ndim != 3
        or hidden.shape[:2] != mask.shape
        or hidden.shape[2] != DIMENSION
        or not np.isfinite(hidden).all()
        or not np.isin(mask, (0, 1)).all()
    ):
        raise ValueError("Unexpected model output or attention mask")
    counts = mask.sum(axis=1)
    if (counts == 0).any():
        raise ValueError("Empty attention mask")
    pooled = np.sum(
        np.where(mask[..., None].astype(bool), hidden, 0),
        axis=1, dtype=np.float32,
    ) / counts[:, None].astype(np.float32)
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Zero or non-finite embedding norm")
    vectors = np.ascontiguousarray(pooled / norms, dtype=np.float32)
    validate_vectors(vectors, hidden.shape[0])
    return vectors


@dataclass(frozen=True, slots=True)
class EmbeddingBatch:
    vectors: np.ndarray
    token_counts: tuple[int, ...]


class OnnxE5Encoder:
    """Injectable tokenizer/session for offline tests; load() verifies real assets."""

    def __init__(self, tokenizer, session) -> None:
        self.tokenizer = tokenizer
        self.session = session
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.pad_id = self.tokenizer.token_to_id("<pad>")
        if self.pad_id is None:
            raise ValueError("Tokenizer is missing the expected padding token")
        inputs = {node.name: node.type for node in session.get_inputs()}
        required = {"input_ids", "attention_mask"}
        if not required <= inputs.keys() or not inputs.keys() <= (
            required | {"token_type_ids"}
        ):
            raise ValueError("Unexpected ONNX input names")
        self.input_dtypes = {}
        for name, type_name in inputs.items():
            if type_name not in ("tensor(int64)", "tensor(int32)"):
                raise ValueError("Unexpected ONNX input dtype")
            self.input_dtypes[name] = (
                np.int64 if type_name == "tensor(int64)" else np.int32
            )
        outputs = {node.name for node in session.get_outputs()}
        if "last_hidden_state" not in outputs:
            raise ValueError("ONNX model does not expose expected token hidden states")
        if session.get_providers() != [PROVIDER]:
            raise ValueError("Expected CPU-only ONNX execution")
        self.model_files_verified = False

    @classmethod
    def load(
        cls, settings: RagSettings, *, allow_download: bool = False
    ) -> OnnxE5Encoder:
        """Only fixed, hash-verified public model files may be downloaded."""
        # Imports are lazy: neither legacy assistant startup nor mock unit
        # testing requires a neural model or even the ONNX dependencies.
        from huggingface_hub import hf_hub_download
        from onnxruntime import InferenceSession, SessionOptions
        from tokenizers import Tokenizer

        cache = settings.index_directory / "hf_cache"
        if cache.resolve() != cache or cache.is_symlink():
            raise ValueError("Unsafe RAG model cache location")
        common = {
            "repo_id": EMBEDDING_MODEL,
            "revision": MODEL_REVISION,
            "cache_dir": str(cache),
            "local_files_only": not allow_download,
            "token": False,
            "endpoint": "https://huggingface.co",
        }
        paths = {}
        for filename, digest in (
            (MODEL_FILE, MODEL_SHA256), (TOKENIZER_FILE, TOKENIZER_SHA256)
        ):
            path = Path(hf_hub_download(filename=filename, **common))
            verify_file(path, digest)
            paths[filename] = path
        tokenizer = Tokenizer.from_file(str(paths[TOKENIZER_FILE]))
        options = SessionOptions()
        # A small bounded CPU thread pool is suitable for the target laptop.
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        session = InferenceSession(
            str(paths[MODEL_FILE]), sess_options=options, providers=[PROVIDER]
        )
        encoder = cls(tokenizer, session)
        encoder.model_files_verified = True
        return encoder

    def encode(
        self, texts: Sequence[str], *, kind: str, batch_size: int = 4
    ) -> EmbeddingBatch:
        if type(batch_size) is not int or not 1 <= batch_size <= 16:
            raise ValueError("batch_size must be an integer between 1 and 16")
        prefixed = prepare_texts(texts, kind)
        rows = []
        all_counts = []
        for start in range(0, len(prefixed), batch_size):
            batch = prefixed[start:start + batch_size]
            encodings = self.tokenizer.encode_batch(batch, add_special_tokens=True)
            if len(encodings) != len(batch):
                raise ValueError("Tokenizer returned wrong number of rows")
            counts = [len(item.ids) for item in encodings]
            if min(counts) < 1 or max(counts) > MAX_TOKENS:
                raise ValueError(
                    f"Embedding input exceeds token budget ({MAX_TOKENS}) "
                    "or is empty; adjust source chunking instead of truncating"
                )
            width = max(counts)
            ids = np.full((len(batch), width), self.pad_id, dtype=np.int64)
            mask = np.zeros_like(ids)
            types = np.zeros_like(ids)
            for row, (item, count) in enumerate(zip(encodings, counts, strict=True)):
                if (
                    len(item.attention_mask) != count
                    or len(item.type_ids) != count
                    or any(flag != 1 for flag in item.attention_mask)
                ):
                    raise ValueError("Tokenizer unexpectedly padded or masked input")
                ids[row, :count] = item.ids
                mask[row, :count] = item.attention_mask
                types[row, :count] = item.type_ids
            arrays = {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}
            feed = {
                name: arrays[name].astype(dtype, copy=False)
                for name, dtype in self.input_dtypes.items()
            }
            hidden, = self.session.run(["last_hidden_state"], feed)
            rows.append(mean_pool_normalize(hidden, mask))
            all_counts.extend(counts)
        vectors = np.ascontiguousarray(np.concatenate(rows, axis=0), dtype=np.float32)
        validate_vectors(vectors, len(prefixed))
        return EmbeddingBatch(vectors, tuple(all_counts))
