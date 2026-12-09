import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = ROOT / "data" / "finvoice.db"
REPORT_DIR = ROOT / "reports" / "business"
VERSION = "1.0"
REQUIRED_SCHEMA = {
    "customers": {
        "customer_id",
        "name",
        "preferred_language",
    },
    "loans": {
        "loan_id",
        "customer_id",
        "loan_type",
        "principal",
        "annual_interest",
        "tenure_months",
        "emi_amount",
        "outstanding_balance",
        "next_due_date",
        "payment_status",
        "loan_status",
    },
    "complaints": {
        "complaint_id",
        "customer_id",
        "description",
        "status",
        "created_at",
    },
}


class DatabaseService:
    def __init__(self, database_path=None):
        start = time.perf_counter()
        self.database_path = Path(database_path or DATABASE_PATH).resolve()
        if not self.database_path.is_file():
            raise FileNotFoundError(f"Database not found: {self.database_path}")
        self.validate_schema()
        self.initialization_time = round(time.perf_counter() - start, 6)

    @contextmanager
    def connection(self):
        connection = sqlite3.connect(
            self.database_path.as_uri() + "?mode=ro",
            uri=True,
            timeout=5,
        )
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA query_only = ON")
            yield connection
        finally:
            connection.close()

    @staticmethod
    def validate_identifier(value, field_name):
        if not isinstance(value, str):
            raise TypeError(f"{field_name} must be a string")
        value = value.strip().upper()
        if not value or len(value) > 50:
            raise ValueError(f"Invalid {field_name}")
        if not value.isascii() or not value.isalnum():
            raise ValueError(f"Invalid {field_name}")
        return value

    def validate_schema(self):
        with self.connection() as connection:
            for table, required_columns in REQUIRED_SCHEMA.items():
                rows = connection.execute(f"PRAGMA table_info({table})").fetchall()
                actual_columns = {row["name"] for row in rows}
                missing = required_columns - actual_columns
                if missing:
                    raise RuntimeError(f"Missing columns in {table}: {missing}")
            integrity = connection.execute("PRAGMA integrity_check").fetchall()
            if [row[0] for row in integrity] != ["ok"]:
                raise RuntimeError("Database integrity check failed")
            violations = connection.execute("PRAGMA foreign_key_check").fetchall()
            if violations:
                raise RuntimeError("Foreign key validation failed")
        return True

    def get_customer(self, customer_id):
        customer_id = self.validate_identifier(customer_id, "customer_id")
        with self.connection() as connection:
            row = connection.execute(
                """
                SELECT customer_id, name, preferred_language
                FROM customers
                WHERE customer_id = ?
                """,
                (customer_id,),
            ).fetchone()
        return dict(row) if row else None

    def customer_exists(self, customer_id):
        return self.get_customer(customer_id) is not None

    def get_customer_loans(self, customer_id):
        customer_id = self.validate_identifier(customer_id, "customer_id")
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM loans
                WHERE customer_id = ?
                ORDER BY loan_id
                """,
                (customer_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_loan(self, customer_id, loan_id):
        customer_id = self.validate_identifier(customer_id, "customer_id")
        loan_id = self.validate_identifier(loan_id, "loan_id")
        with self.connection() as connection:
            row = connection.execute(
                """
                SELECT *
                FROM loans
                WHERE customer_id = ?
                AND loan_id = ?
                """,
                (customer_id, loan_id),
            ).fetchone()
        return dict(row) if row else None

    def get_customer_complaints(self, customer_id):
        customer_id = self.validate_identifier(customer_id, "customer_id")
        with self.connection() as connection:
            rows = connection.execute(
                """
                SELECT *
                FROM complaints
                WHERE customer_id = ?
                ORDER BY complaint_id DESC
                """,
                (customer_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_statistics(self):
        counts = {}
        with self.connection() as connection:
            for table in REQUIRED_SCHEMA:
                counts[table] = connection.execute(
                    f"SELECT COUNT(*) FROM {table}"
                ).fetchone()[0]
        return {
            "database_service_version": VERSION,
            "database_path": str(self.database_path),
            "database_size_bytes": (self.database_path.stat().st_size),
            "total_customers": counts["customers"],
            "total_loans": counts["loans"],
            "total_complaints": counts["complaints"],
            "schema_validated": True,
            "integrity_check_passed": True,
            "foreign_key_check_passed": True,
            "read_only": True,
            "initialization_time_seconds": (self.initialization_time),
        }


def main():
    print("=" * 65)
    print("FINVOICE AI - DATABASE SERVICE V1.0")
    print("=" * 65)
    service = DatabaseService()
    results = []

    def check(name, function):
        start = time.perf_counter()
        try:
            passed = bool(function())
            error = None
        except (sqlite3.Error, ValueError, TypeError, RuntimeError, OSError) as exc:
            passed = False
            error = type(exc).__name__
        results.append(
            {
                "test": name,
                "passed": passed,
                "error": error,
                "duration_seconds": round(time.perf_counter() - start, 6),
            }
        )
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    def injection_rejected():
        try:
            service.get_customer("' OR 1=1 --")
        except ValueError:
            return True
        return False

    def write_blocked():
        try:
            with service.connection() as connection:
                connection.execute("UPDATE customers SET name = name WHERE 0")
        except sqlite3.OperationalError as exc:
            return "readonly" in str(exc).lower()
        return False

    check(
        "Database schema and integrity",
        service.validate_schema,
    )
    check(
        "Existing customer lookup",
        lambda: service.get_customer("C1001") is not None,
    )
    check(
        "Unknown customer rejection",
        lambda: service.get_customer("C9999") is None,
    )
    check(
        "Customer identifier normalization",
        lambda: service.customer_exists(" c1001 "),
    )
    check(
        "Customer loan retrieval",
        lambda: len(service.get_customer_loans("C1001")) == 1,
    )
    check(
        "Valid customer and loan relationship",
        lambda: service.get_loan("C1001", "L1001") is not None,
    )
    check(
        "Cross-customer loan lookup blocked",
        lambda: service.get_loan("C1001", "L1002") is None,
    )
    check(
        "Unknown loan rejection",
        lambda: service.get_loan("C1001", "L9999") is None,
    )
    check(
        "Unknown customer loan list",
        lambda: service.get_customer_loans("C9999") == [],
    )
    check(
        "Complaint retrieval",
        lambda: isinstance(service.get_customer_complaints("C1001"), list),
    )
    check(
        "SQL injection input rejection",
        injection_rejected,
    )
    check(
        "Read-only database protection",
        write_blocked,
    )
    check(
        "Expected synthetic customer count",
        lambda: service.get_statistics()["total_customers"] == 5,
    )
    check(
        "Expected synthetic loan count",
        lambda: service.get_statistics()["total_loans"] == 5,
    )
    passed = sum(result["passed"] for result in results)
    total = len(results)
    report = {
        "project": "FinVoice AI",
        "task": "06.1",
        "component": "SQLite Database Service",
        "statistics": service.get_statistics(),
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "success_rate": round(passed / total * 100, 2),
            "approved": passed == total,
        },
        "results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "database_service_report.json"
    report_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\nDATABASE STATISTICS")
    print(json.dumps(report["statistics"], indent=4))
    print("\nTEST SUMMARY")
    print(json.dumps(report["summary"], indent=4))
    print(f"\nReport saved: {report_path}")
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
