import json
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

# =========================================================
# CONFIGURATION
# =========================================================

VERSION = "1.0"

ROOT = Path(__file__).resolve().parents[1]

KB_PATH = ROOT / "knowledge_base" / "financial_kb.json"

REPORT_DIR = ROOT / "reports" / "knowledge"

REQUIRED_METADATA = {
    "company",
    "version",
    "data_type",
}

REQUIRED_DOCUMENT_FIELDS = {
    "id",
    "intent",
    "title",
    "content",
}

SUPPORTED_INTENTS = {
    "greeting",
    "personal_loan",
    "gold_loan",
    "loan_eligibility",
    "interest_rate",
    "emi_calculation",
    "emi_status",
    "payment_due",
    "loan_status",
    "loan_documents",
    "loan_foreclosure",
    "complaint",
    "human_agent",
    "goodbye",
    "out_of_scope",
}

REQUIRED_KNOWLEDGE_INTENTS = SUPPORTED_INTENTS - {"greeting", "goodbye"}


# =========================================================
# KNOWLEDGE BASE LOADER
# =========================================================


class KnowledgeLoader:
    def __init__(self, file_path=None):

        self.file_path = Path(file_path) if file_path is not None else KB_PATH

        self.metadata = {}
        self.documents = []
        self.document_index = {}
        self.intent_index = {}
        self.load_time = 0.0

        self.load()

    @staticmethod
    def validate_nonempty_string(value, field):

        if not isinstance(value, str):
            raise TypeError(f"{field} must be a string.")

        if not value.strip():
            raise ValueError(f"{field} cannot be empty.")

        return value.strip()

    def load(self):

        start = time.perf_counter()

        # -------------------------------------------------
        # 1. Validate file
        # -------------------------------------------------

        if not self.file_path.is_file():
            raise FileNotFoundError(f"Knowledge base not found: {self.file_path}")

        try:
            with self.file_path.open(
                "r",
                encoding="utf-8-sig",
            ) as file:
                data = json.load(file)

        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid knowledge base JSON: {error}") from error

        if not isinstance(data, dict):
            raise TypeError("Knowledge base must be a JSON object.")

        # -------------------------------------------------
        # 2. Validate metadata
        # Supports nested and top-level metadata.
        # -------------------------------------------------

        metadata = data.get("metadata", data)

        if not isinstance(metadata, dict):
            raise TypeError("Metadata must be a dictionary.")

        missing_metadata = REQUIRED_METADATA - metadata.keys()

        if missing_metadata:
            raise ValueError(f"Missing metadata fields: {sorted(missing_metadata)}")

        validated_metadata = {}

        for field in sorted(REQUIRED_METADATA):
            validated_metadata[field] = self.validate_nonempty_string(
                metadata[field],
                field,
            )

        if validated_metadata["data_type"] != "synthetic_demo":
            raise ValueError("Only synthetic demo knowledge bases are supported.")

        # -------------------------------------------------
        # 3. Validate document collection
        # -------------------------------------------------

        documents = data.get("documents")

        if not isinstance(documents, list):
            raise TypeError("Documents must be a list.")

        if not documents:
            raise ValueError("Knowledge base contains no documents.")

        validated_documents = []
        document_index = {}
        intent_index = {}

        # -------------------------------------------------
        # 4. Validate individual documents
        # -------------------------------------------------

        for position, document in enumerate(
            documents,
            start=1,
        ):
            if not isinstance(document, dict):
                raise TypeError(f"Document {position} must be a dictionary.")

            missing_fields = REQUIRED_DOCUMENT_FIELDS - document.keys()

            if missing_fields:
                raise ValueError(
                    f"Document {position} is missing fields: {sorted(missing_fields)}"
                )

            clean_document = {}

            for field in sorted(REQUIRED_DOCUMENT_FIELDS):
                clean_document[field] = self.validate_nonempty_string(
                    document[field],
                    f"Document {position}.{field}",
                )

            document_id = clean_document["id"]
            intent = clean_document["intent"]

            # ---------------------------------------------
            # 5. Detect duplicate IDs
            # ---------------------------------------------

            if document_id in document_index:
                raise ValueError(f"Duplicate document ID: {document_id}")

            # ---------------------------------------------
            # 6. Validate supported intent
            # ---------------------------------------------

            if intent not in SUPPORTED_INTENTS:
                raise ValueError(f"Unsupported intent: {intent}")

            validated_documents.append(clean_document)

            document_index[document_id] = clean_document

            intent_index.setdefault(
                intent,
                [],
            ).append(clean_document)

        # -------------------------------------------------
        # 7. Validate intent coverage
        # -------------------------------------------------

        missing_intents = REQUIRED_KNOWLEDGE_INTENTS - intent_index.keys()

        if missing_intents:
            raise ValueError(
                f"Missing knowledge base intents: {sorted(missing_intents)}"
            )

        # -------------------------------------------------
        # 8. Commit validated knowledge base
        # -------------------------------------------------

        self.metadata = validated_metadata

        self.documents = validated_documents

        self.document_index = document_index

        self.intent_index = intent_index

        self.load_time = time.perf_counter() - start

    # =====================================================
    # PUBLIC RETRIEVAL METHODS
    # =====================================================

    def get_all_documents(self):

        return deepcopy(self.documents)

    def get_document_by_id(self, document_id):

        document = self.document_index.get(document_id)

        return deepcopy(document)

    def get_documents_by_intent(self, intent):

        documents = self.intent_index.get(
            intent,
            [],
        )

        return deepcopy(documents)

    def get_available_intents(self):

        return sorted(self.intent_index)

    def get_metadata(self):

        return deepcopy(self.metadata)

    # =====================================================
    # VALIDATION STATISTICS
    # =====================================================

    def get_statistics(self):

        intent_counts = Counter(document["intent"] for document in self.documents)

        total_words = sum(
            len(document["content"].split()) for document in self.documents
        )

        total_characters = sum(len(document["content"]) for document in self.documents)

        total_documents = len(self.documents)

        return {
            "loader_version": VERSION,
            "knowledge_base_version": (self.metadata["version"]),
            "company": self.metadata["company"],
            "data_type": self.metadata["data_type"],
            "file_path": str(self.file_path),
            "file_size_bytes": (self.file_path.stat().st_size),
            "total_documents": total_documents,
            "unique_document_ids": len(self.document_index),
            "unique_intents": len(self.intent_index),
            "required_intents": len(REQUIRED_KNOWLEDGE_INTENTS),
            "intent_coverage_percentage": round(
                len(REQUIRED_KNOWLEDGE_INTENTS & self.intent_index.keys())
                / len(REQUIRED_KNOWLEDGE_INTENTS)
                * 100,
                2,
            ),
            "duplicate_ids": 0,
            "total_words": total_words,
            "total_characters": total_characters,
            "average_words_per_document": round(
                total_words / total_documents,
                2,
            ),
            "intent_distribution": dict(sorted(intent_counts.items())),
            "load_time_seconds": round(
                self.load_time,
                6,
            ),
            "validation_passed": True,
        }

    def save_report(self):

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        report_path = REPORT_DIR / "knowledge_validation_report.json"

        report_path.write_text(
            json.dumps(
                self.get_statistics(),
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        return report_path


# =========================================================
# MAIN VALIDATION PROGRAM
# =========================================================


def main():

    print("=" * 65)
    print("FINVOICE AI - KNOWLEDGE BASE LOADER V1.0")
    print("=" * 65)

    try:
        loader = KnowledgeLoader()

        stats = loader.get_statistics()

        print("\nKNOWLEDGE BASE INFORMATION")

        print(f"Company: {stats['company']}")

        print(f"Knowledge base version: {stats['knowledge_base_version']}")

        print(f"Data type: {stats['data_type']}")

        print(f"Total documents: {stats['total_documents']}")

        print(f"Unique document IDs: {stats['unique_document_ids']}")

        print(f"Unique intents: {stats['unique_intents']}")

        print(f"Intent coverage: {stats['intent_coverage_percentage']:.2f}%")

        print(f"Duplicate IDs: {stats['duplicate_ids']}")

        print(f"Total words: {stats['total_words']}")

        print(f"Average words per document: {stats['average_words_per_document']}")

        print(f"Loading time: {stats['load_time_seconds']}s")

        print("\nDOCUMENT DISTRIBUTION")

        for intent, count in stats["intent_distribution"].items():
            print(f"{intent:<25}: {count}")

        print("\nRETRIEVAL TEST 1 - DOCUMENT ID")

        document = loader.get_document_by_id("KB001")

        print(
            json.dumps(
                document,
                indent=4,
                ensure_ascii=False,
            )
        )

        print("\nRETRIEVAL TEST 2 - FINANCIAL INTENT")

        documents = loader.get_documents_by_intent("interest_rate")

        print(
            json.dumps(
                documents,
                indent=4,
                ensure_ascii=False,
            )
        )

        print("\nRETRIEVAL TEST 3 - UNKNOWN INTENT")

        unknown = loader.get_documents_by_intent("unknown_intent")

        print(f"Retrieved documents: {len(unknown)}")

        print("\nVALIDATION SUMMARY")

        checks = {
            "Knowledge base loaded": True,
            "Metadata validated": True,
            "Document fields validated": True,
            "Duplicate IDs absent": (stats["duplicate_ids"] == 0),
            "Required intents covered": (stats["intent_coverage_percentage"] == 100.0),
            "Document ID retrieval": (document is not None),
            "Intent-based retrieval": (len(documents) > 0),
            "Unknown intent handling": (len(unknown) == 0),
        }

        for name, passed in checks.items():
            status = "PASS" if passed else "FAIL"

            print(f"[{status}] {name}")

        if not all(checks.values()):
            raise RuntimeError("Knowledge base validation failed.")

        report_path = loader.save_report()

        print("\nALL VALIDATION CHECKS PASSED")

        print(f"Report saved: {report_path}")

    except (
        OSError,
        TypeError,
        ValueError,
        RuntimeError,
    ) as error:
        print(f"\n[FAIL] {error}")

        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
