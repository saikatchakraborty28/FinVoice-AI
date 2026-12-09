import json
import time
import unicodedata
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

from knowledge_loader import KnowledgeLoader

VERSION = "1.0"
ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "knowledge"
SUPPORTED_LANGUAGES = {"en", "hi", "bn"}
DEFAULT_TOP_K = 3
MIN_SIMILARITY = 0.10
MAX_QUERY_LENGTH = 1000
CONVERSATIONAL_INTENTS = {"greeting", "goodbye"}
ALLOWED_ACTIONS = {
    "provide_information",
    "request_verification",
    "request_confirmation",
}


def normalize_text(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(text.split())


class KnowledgeRetriever:
    def __init__(self, loader=None):
        self.loader = loader if loader is not None else KnowledgeLoader()
        self.documents = self.loader.get_all_documents()
        self.vectorizer = None
        self.document_matrix = None
        self.indexing_time = 0.0
        self.build_index()

    def build_index(self):
        start = time.perf_counter()
        corpus = [
            normalize_text(
                f"{doc['title']} {doc['intent'].replace('_', ' ')} {doc['content']}"
            )
            for doc in self.documents
        ]
        self.vectorizer = FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                    ),
                ),
                (
                    "character",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(2, 5),
                        sublinear_tf=True,
                    ),
                ),
            ]
        )
        self.document_matrix = self.vectorizer.fit_transform(corpus)
        self.indexing_time = time.perf_counter() - start

    @staticmethod
    def build_result(
        query,
        intent,
        language,
        documents=None,
        status="no_match",
        reason="",
        method="none",
        processing_time=0.0,
    ):
        documents = documents if documents is not None else []
        return {
            "retriever_version": VERSION,
            "query": query,
            "intent": intent,
            "language": language,
            "status": status,
            "reason": reason,
            "retrieval_method": method,
            "retrieved_count": len(documents),
            "documents": documents,
            "source_ids": [doc["id"] for doc in documents],
            "processing_time_seconds": round(processing_time, 6),
            "can_access_customer_data": False,
            "can_modify_database": False,
            "can_execute_financial_action": False,
        }

    def calculate_similarity(self, query):
        query_vector = self.vectorizer.transform([normalize_text(query)])
        scores = cosine_similarity(
            query_vector,
            self.document_matrix,
        ).ravel()
        return np.clip(scores, 0.0, 1.0)

    def retrieve(
        self,
        query,
        intent=None,
        language="en",
        top_k=DEFAULT_TOP_K,
        min_similarity=MIN_SIMILARITY,
    ):
        start = time.perf_counter()
        if not isinstance(query, str):
            raise TypeError("Query must be a string.")
        if len(query) > MAX_QUERY_LENGTH:
            raise ValueError("Query exceeds maximum length.")
        query = normalize_text(query)
        if not query or not any(c.isalpha() for c in query):
            raise ValueError("Invalid or empty query.")
        if language not in SUPPORTED_LANGUAGES:
            raise ValueError("Unsupported language.")
        if intent is not None and not isinstance(intent, str):
            raise TypeError("Intent must be a string or None.")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if not 0.0 < min_similarity <= 1.0:
            raise ValueError("Invalid similarity threshold.")

        def result(
            status,
            reason,
            documents=None,
            method="none",
        ):
            return self.build_result(
                query=query,
                intent=intent,
                language=language,
                documents=documents,
                status=status,
                reason=reason,
                method=method,
                processing_time=time.perf_counter() - start,
            )

        if intent in CONVERSATIONAL_INTENTS:
            return result(
                "not_required",
                "conversational_intent",
            )
        if intent == "out_of_scope":
            return result("blocked", "out_of_scope_query")
        if intent is not None:
            eligible = [
                i for i, doc in enumerate(self.documents) if doc["intent"] == intent
            ]
        else:
            eligible = [
                i
                for i, doc in enumerate(self.documents)
                if doc["intent"] != "out_of_scope"
            ]
        if not eligible:
            return result(
                "no_match",
                "unknown_knowledge_intent",
            )
        if language != "en" and intent is None:
            return result(
                "no_match",
                "multilingual_intent_required",
            )
        if language == "en":
            scores = self.calculate_similarity(query)
            ranked = sorted(
                eligible,
                key=lambda i: (
                    -float(scores[i]),
                    self.documents[i]["id"],
                ),
            )
            method = "intent_filtered_tfidf" if intent is not None else "tfidf_cosine"
        else:
            scores = None
            ranked = sorted(
                eligible,
                key=lambda i: self.documents[i]["id"],
            )
            method = "multilingual_intent_lookup"
        retrieved = []
        for index in ranked:
            doc = dict(self.documents[index])
            similarity = float(scores[index]) if scores is not None else None
            if (
                intent is None
                and similarity is not None
                and similarity < min_similarity
            ):
                continue
            doc.update(
                {
                    "similarity_score": (
                        round(similarity, 6) if similarity is not None else None
                    ),
                    "intent_match": (
                        doc["intent"] == intent if intent is not None else None
                    ),
                    "lexical_threshold_met": (
                        similarity >= min_similarity if similarity is not None else None
                    ),
                    "rank": len(retrieved) + 1,
                }
            )
            retrieved.append(doc)
            if len(retrieved) >= top_k:
                break
        return result(
            "retrieved" if retrieved else "no_match",
            "knowledge_retrieved" if retrieved else "no_relevant_document",
            retrieved,
            method,
        )

    def retrieve_from_pipeline(self, pipeline_result):
        if not isinstance(pipeline_result, dict):
            raise TypeError("Invalid pipeline result.")
        input_result = pipeline_result.get("input") or {}
        classification = pipeline_result.get("classification") or {}
        if not isinstance(input_result, dict):
            raise TypeError("Invalid input result.")
        if not isinstance(classification, dict):
            raise TypeError("Invalid classification result.")
        query = input_result.get("text", "")
        language = input_result.get("language", "en")
        intent = classification.get("intent")
        action = pipeline_result.get("next_action")

        def blocked(reason):
            return self.build_result(
                query=query,
                intent=intent,
                language=language,
                status="blocked",
                reason=reason,
            )

        if pipeline_result.get("status") != "classified":
            return blocked("pipeline_not_classified")
        if input_result.get("accepted") is not True:
            return blocked("input_not_accepted")
        if input_result.get("customer_confirmed") is not True:
            return blocked("input_not_confirmed")
        if classification.get("accepted") is not True:
            return blocked("classification_not_accepted")
        if action not in ALLOWED_ACTIONS:
            return blocked("restricted_pipeline_action")
        if classification.get("next_action") != action:
            return blocked("inconsistent_pipeline_action")
        if not isinstance(intent, str) or not intent:
            return blocked("missing_classified_intent")
        return self.retrieve(
            query=query,
            intent=intent,
            language=language,
        )

    def get_statistics(self):
        rows, columns = self.document_matrix.shape
        nonzero = self.document_matrix.nnz
        return {
            "retriever_version": VERSION,
            "total_documents": rows,
            "total_features": columns,
            "nonzero_features": nonzero,
            "matrix_density_percentage": round(nonzero / (rows * columns) * 100, 4),
            "indexing_time_seconds": round(self.indexing_time, 6),
            "default_top_k": DEFAULT_TOP_K,
            "minimum_similarity": MIN_SIMILARITY,
            "indexing_method": "Word and character TF-IDF",
            "similarity_method": "Cosine similarity",
            "multilingual_method": "Intent-based lookup",
        }


def main():
    print("=" * 65)
    print("FINVOICE AI - KNOWLEDGE RETRIEVER V1.0")
    print("=" * 65)
    retriever = KnowledgeRetriever()
    stats = retriever.get_statistics()
    print("\nINDEX STATISTICS")
    for key, value in stats.items():
        print(f"{key}: {value}")
    tests = [
        (
            "KR001",
            "What is a personal loan?",
            "personal_loan",
            "en",
            "KB001",
            "retrieved",
        ),
        (
            "KR002",
            "What is the interest rate?",
            "interest_rate",
            "en",
            "KB004",
            "retrieved",
        ),
        (
            "KR003",
            "मेरी अगली ईएमआई कब देनी है?",
            "payment_due",
            "hi",
            "KB007",
            "retrieved",
        ),
        (
            "KR004",
            "আমার ঋণের সুদের হার কত?",
            "interest_rate",
            "bn",
            "KB004",
            "retrieved",
        ),
        (
            "KR005",
            "Which documents are required?",
            "loan_documents",
            "en",
            "KB009",
            "retrieved",
        ),
        (
            "KR006",
            "Hello",
            "greeting",
            "en",
            None,
            "not_required",
        ),
        (
            "KR007",
            "How to bake a cake?",
            "out_of_scope",
            "en",
            None,
            "blocked",
        ),
        (
            "KR008",
            "Unknown financial query",
            "unknown_intent",
            "en",
            None,
            "no_match",
        ),
        (
            "KR009",
            "Personal loan",
            None,
            "en",
            "KB001",
            "retrieved",
        ),
        (
            "KR010",
            "আমার ঋণের তথ্য চাই",
            None,
            "bn",
            None,
            "no_match",
        ),
        (
            "KR011",
            "zzzzzzzzzzzzzzzz",
            None,
            "en",
            None,
            "no_match",
        ),
    ]
    results = []
    print("\nRETRIEVAL TESTS")
    for test_id, query, intent, lang, source, status in tests:
        result = retriever.retrieve(
            query=query,
            intent=intent,
            language=lang,
        )
        source_passed = (
            result["source_ids"][:1] == [source]
            if source is not None
            else not result["source_ids"]
        )
        passed = result["status"] == status and source_passed
        result.update(
            {
                "test_id": test_id,
                "expected_source": source,
                "expected_status": status,
                "test_passed": passed,
            }
        )
        results.append(result)
        label = "PASS" if passed else "FAIL"
        print(f"\n[{label}] {test_id}")
        print(f"Query: {query}")
        print(f"Intent: {intent}")
        print(f"Method: {result['retrieval_method']}")
        print(f"Sources: {result['source_ids']}")
        print(f"Status: {result['status']}")
        for doc in result["documents"]:
            print(
                f"  {doc['id']} | {doc['title']} | "
                f"Similarity: {doc['similarity_score']}"
            )
    passed_count = sum(r["test_passed"] for r in results)
    total = len(results)
    average_latency = float(np.mean([r["processing_time_seconds"] for r in results]))
    report = {
        "project": "FinVoice AI",
        "retriever_version": VERSION,
        "index_statistics": stats,
        "test_summary": {
            "total_tests": total,
            "passed": passed_count,
            "failed": total - passed_count,
            "success_rate": round(passed_count / total * 100, 2),
            "average_retrieval_time_seconds": round(average_latency, 6),
        },
        "test_results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "knowledge_retrieval_report.json"
    report_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    print("\n" + "=" * 65)
    print("FINAL RETRIEVAL TEST SUMMARY")
    print("=" * 65)
    print(f"Total tests: {total}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {total - passed_count}")
    print(f"Success rate: {passed_count / total * 100:.2f}%")
    print(f"Average retrieval time: {average_latency:.6f}s")
    print(f"Report saved: {report_path}")
    if passed_count != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
