"""Deterministic sentence/paragraph-aware chunking of approved public text."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .corpus_manifest import CorpusDocument, canonical_hash

CHUNKING_VERSION = "sentence-word-v1"
_WORDS = re.compile(r"\S+")
_SENTENCE_END = re.compile(r"""[.!?।॥！？…]["'”’»\)\]]*$""")
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")


@dataclass(frozen=True, slots=True)
class ChunkSettings:
    max_words: int = 120
    overlap_words: int = 20
    max_chars: int = 1400

    def __post_init__(self) -> None:
        for name, lower, upper in (
            ("max_words", 2, 512),
            ("max_chars", 32, 8000),
            ("overlap_words", 0, 511),
        ):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an integer")
            if not lower <= value <= upper:
                raise ValueError(f"{name} must be from {lower} to {upper}")
        if self.overlap_words >= self.max_words:
            raise ValueError("overlap_words must be smaller than max_words")


@dataclass(frozen=True, slots=True)
class RagChunk:
    chunk_id: str
    document_id: str
    ordinal: int
    text: str
    start_char: int
    end_char: int
    start_word: int
    end_word: int
    sha256: str
    document_sha256: str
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

    @property
    def word_count(self) -> int:
        return self.end_word - self.start_word

    @property
    def character_count(self) -> int:
        return len(self.text)

    @property
    def embedding_text(self) -> str:
        """A title supplies context without changing the verbatim body span."""
        return f"{self.title}\n\n{self.text}"

    def to_dict(self) -> dict:
        values = asdict(self)
        values["word_count"] = self.word_count
        values["character_count"] = self.character_count
        return values


def _boundaries(text: str, words: list[re.Match]) -> tuple[set[int], set[int]]:
    paragraphs = set()
    sentences = set()
    for index, word in enumerate(words):
        end = index + 1  # exclusive word index
        if _SENTENCE_END.search(word.group()):
            sentences.add(end)
        if end < len(words):
            gap = text[word.end():words[end].start()]
            if _PARAGRAPH_BREAK.search(gap):
                paragraphs.add(end)
                sentences.add(end)
    return paragraphs, sentences


def _choose_end(
    start: int,
    limit: int,
    previous_end: int,
    total: int,
    paragraphs: set[int],
    sentences: set[int],
) -> int:
    if limit == total:
        return total
    # Prefer a complete paragraph/sentence near the budget. Never return
    # overlap alone, and never force a very early boundary that wastes space.
    lower = max(previous_end + 1, start + (3 * (limit - start) + 4) // 5)
    for boundaries in (paragraphs, sentences):
        candidates = [i for i in range(lower, limit + 1) if i in boundaries]
        if candidates:
            return candidates[-1]
    return limit


def chunk_document(
    document: CorpusDocument,
    settings: ChunkSettings | None = None,
) -> tuple[RagChunk, ...]:
    """Return exact body slices with zero-based exclusive-end offsets.

    The input should come from load_public_corpus. The title is kept separate
    and included in embedding_text. A word is a non-whitespace Unicode span.
    Word/character bounds are NOT a model-token limit; Task 04 must measure
    the actual embedding tokenizer (including title and passage prefix).
    """
    settings = settings if settings is not None else ChunkSettings()
    if (
        document.approval_status != "approved_public_demo"
        or document.content_type != "original_educational_summary"
    ):
        raise ValueError("Chunking requires an approved public summary")
    text = document.text.replace("\r\n", "\n").replace("\r", "\n")
    if canonical_hash(text) != document.sha256:
        raise ValueError("Document content hash changed before chunking")
    title, sep, _ = text.partition("\n")
    if not sep or title != document.title:
        raise ValueError("Document title does not match the first source line")
    words = list(_WORDS.finditer(text, len(title) + 1))
    if not words:
        raise ValueError("Document has no body text")
    for word in words:
        if word.end() - word.start() > settings.max_chars:
            raise ValueError("One unbroken word exceeds the chunk character limit")
    paragraphs, sentences = _boundaries(text, words)
    result = []
    previous_end = 0
    start = 0
    total = len(words)
    while start < total:
        limit = min(start + settings.max_words, total)
        while words[limit - 1].end() - words[start].start() > settings.max_chars:
            limit -= 1
        if limit <= previous_end:
            # Character constraints can prevent an overlapping window from
            # including fresh text. Drop its overlap to guarantee progress.
            start = previous_end
            continue
        end = _choose_end(start, limit, previous_end, total, paragraphs, sentences)
        first_char = words[start].start()
        last_char = words[end - 1].end()
        body = text[first_char:last_char]
        content_hash = canonical_hash(body)
        ordinal = len(result) + 1
        result.append(
            RagChunk(
                chunk_id=f"{document.id}-C{ordinal:04d}-{content_hash[:12]}",
                document_id=document.id,
                ordinal=ordinal,
                text=body,
                start_char=first_char,
                end_char=last_char,
                start_word=start,
                end_word=end,
                sha256=content_hash,
                document_sha256=document.sha256,
                title=document.title,
                category=document.category,
                language=document.language,
                publisher=document.publisher,
                source_title=document.source_title,
                source_url=document.source_url,
                source_reference=document.source_reference,
                source_date=document.source_date,
                source_version=document.source_version,
                retrieved_on=document.retrieved_on,
                approval_status=document.approval_status,
                content_type=document.content_type,
                time_sensitive=document.time_sensitive,
                path=document.path,
            )
        )
        if end == total:
            break
        # Keep bounded overlap and ensure each next chunk covers new words.
        overlap = min(settings.overlap_words, (end - start) // 3)
        previous_end = end
        start = end - overlap
    return tuple(result)
