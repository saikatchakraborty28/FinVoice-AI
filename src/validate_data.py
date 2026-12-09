
import json
import sqlite3
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

# 1. Validate intent dataset
df = pd.read_csv(ROOT / "data" / "financial_intents.csv")

assert len(df) == 225
assert df["intent"].nunique() == 15
assert df["language"].nunique() == 3
assert df.isnull().sum().sum() == 0
assert df["text"].duplicated().sum() == 0
assert set(df["language"]) == {"en", "hi", "bn"}
assert (df.groupby(["intent", "language"]).size() == 5).all()

print("[PASS] Intent dataset validation")

# 2. Validate knowledge base
with open(
    ROOT / "knowledge_base" / "financial_kb.json",
    encoding="utf-8"
) as file:
    kb = json.load(file)

documents = kb["documents"]

assert len(documents) == 13
assert len({doc["id"] for doc in documents}) == len(documents)

for doc in documents:
    assert doc["content"].strip()
    assert doc["intent"] in set(df["intent"])

print("[PASS] Knowledge base validation")

# 3. Validate SQLite database
db_path = ROOT / "data" / "finvoice.db"

assert db_path.is_file(), "Database file is missing"

with sqlite3.connect(db_path) as conn:
    assert conn.execute(
        "SELECT COUNT(*) FROM customers"
    ).fetchone()[0] == 5

    assert conn.execute(
        "SELECT COUNT(*) FROM loans"
    ).fetchone()[0] == 5

    assert conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0] == "ok"

    assert not conn.execute(
        "PRAGMA foreign_key_check"
    ).fetchall()

print("[PASS] Database validation")

print("\n" + "=" * 50)
print("ALL DATA VALIDATION CHECKS PASSED")
print("=" * 50)
