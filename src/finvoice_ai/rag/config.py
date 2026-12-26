"""Dependency-free, opt-in configuration for the public RAG subsystem."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


@dataclass(frozen=True, slots=True)
class RagSettings:
    """Configuration only; loading it performs no network or database I/O."""

    project_root: Path
    enabled: bool = False
    candidate_k: int = 12
    top_k: int = 5
    rrf_k: int = 60

    def __post_init__(self) -> None:
        object.__setattr__(self, "project_root", Path(self.project_root).resolve())
        if type(self.enabled) is not bool:
            raise TypeError("enabled must be a boolean")
        for name, value, maximum in (
            ("candidate_k", self.candidate_k, 100),
            ("top_k", self.top_k, 20),
            ("rrf_k", self.rrf_k, 1000),
        ):
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")
            if not 1 <= value <= maximum:
                raise ValueError(f"{name} must be between 1 and {maximum}")
        if self.top_k > self.candidate_k:
            raise ValueError("top_k must not exceed candidate_k")

    @property
    def embedding_model(self) -> str:
        return EMBEDDING_MODEL

    @property
    def corpus_directory(self) -> Path:
        return self.project_root / "knowledge_base" / "rag"

    @property
    def manifest_path(self) -> Path:
        return self.corpus_directory / "manifest.json"

    @property
    def index_directory(self) -> Path:
        return self.project_root / "models" / "rag"

    @classmethod
    def from_env(
        cls,
        project_root: Path,
        environ: Mapping[str, str] | None = None,
    ) -> RagSettings:
        """Read only the RAG flag; do not read or expose credentials."""
        values = os.environ if environ is None else environ
        raw = values.get("FINVOICE_RAG_ENABLED", "false").strip().casefold()
        if raw in {"1", "true"}:
            enabled = True
        elif raw in {"0", "false"}:
            enabled = False
        else:
            raise ValueError("FINVOICE_RAG_ENABLED must be true/false or 1/0")
        return cls(project_root=project_root, enabled=enabled)
