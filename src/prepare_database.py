
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "finvoice.db"

DB_PATH.parent.mkdir(exist_ok=True)

with sqlite3.connect(DB_PATH) as conn:
    cursor = conn.cursor()

    cursor.execute("PRAGMA foreign_keys = ON")

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            customer_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            preferred_language TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS loans (
            loan_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            loan_type TEXT NOT NULL,
            principal REAL NOT NULL,
            annual_interest REAL NOT NULL,
            tenure_months INTEGER NOT NULL,
            emi_amount REAL NOT NULL,
            outstanding_balance REAL NOT NULL,
            next_due_date TEXT,
            payment_status TEXT NOT NULL,
            loan_status TEXT NOT NULL,
            FOREIGN KEY (customer_id)
                REFERENCES customers(customer_id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS complaints (
            complaint_id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id TEXT NOT NULL,
            description TEXT NOT NULL,
            status TEXT DEFAULT 'OPEN',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (customer_id)
                REFERENCES customers(customer_id)
        )
    """)

    customers = [
        ("C1001", "Demo Customer One", "en"),
        ("C1002", "Demo Customer Two", "hi"),
        ("C1003", "Demo Customer Three", "bn"),
        ("C1004", "Demo Customer Four", "en"),
        ("C1005", "Demo Customer Five", "hi")
    ]

    def calculate_emi(principal, annual_rate, months):
        r = annual_rate / (12 * 100)
        if r == 0:
            return round(principal / months, 2)
        return round(
            principal * r * (1 + r) ** months
            / ((1 + r) ** months - 1), 2
        )

    loan_specs = [
        ("L1001", "C1001", "Personal", 100000, 12, 24,
         85000, "2026-12-15", "PAID", "DISBURSED"),

        ("L1002", "C1002", "Gold", 50000, 10, 12,
         42000, "2026-12-20", "DUE", "DISBURSED"),

        ("L1003", "C1003", "Personal", 200000, 14, 36,
         180000, "2026-12-25", "DUE", "DISBURSED"),

        ("L1004", "C1004", "Gold", 75000, 11, 12,
         75000, None, "NOT_STARTED", "APPROVED"),

        ("L1005", "C1005", "Personal", 150000, 13, 24,
         0, None, "NOT_STARTED", "UNDER_REVIEW")
    ]

    loans = []

    for loan in loan_specs:
        loan_id, cid, kind, p, rate, months, balance, due, payment, status = loan

        emi = calculate_emi(p, rate, months)

        loans.append((
            loan_id, cid, kind, p, rate, months,
            emi, balance, due, payment, status
        ))

    cursor.executemany("""
        INSERT OR IGNORE INTO customers
        VALUES (?, ?, ?)
    """, customers)

    cursor.executemany("""
        INSERT OR IGNORE INTO loans
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, loans)

    conn.commit()

    print("=" * 50)
    print("FINVOICE AI - DATABASE INITIALIZATION")
    print("=" * 50)

    for table in ["customers", "loans", "complaints"]:
        count = cursor.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        print(f"{table}: {count} records")

    print("\nDatabase created:", DB_PATH)
