import hashlib
import hmac
import json
import secrets
import time
from pathlib import Path

from database_service import DatabaseService

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "business"
VERSION = "1.0"
MAX_ATTEMPTS = 3
SESSION_TTL = 300
HASH_ITERATIONS = 600_000
# Synthetic credentials for demonstration only.
DEMO_PINS = {
    "C1001": "4821",
    "C1002": "7359",
    "C1003": "2964",
    "C1004": "8517",
    "C1005": "6438",
}


class CustomerVerification:
    def __init__(self, database=None, clock=None):
        self.database = database or DatabaseService()
        self.clock = clock or time.monotonic
        self.failed_attempts = 0
        self.locked = False
        self.session = None
        self.credentials = {}
        for customer_id, pin in DEMO_PINS.items():
            salt = secrets.token_bytes(16)
            self.credentials[customer_id] = {
                "salt": salt,
                "hash": self.hash_pin(pin, salt),
            }
        self.dummy_salt = secrets.token_bytes(16)
        self.dummy_hash = self.hash_pin("0000", self.dummy_salt)

    @staticmethod
    def hash_pin(pin, salt):
        return hashlib.pbkdf2_hmac(
            "sha256",
            pin.encode("utf-8"),
            salt,
            HASH_ITERATIONS,
        )

    @staticmethod
    def normalize_customer_id(customer_id):
        if not isinstance(customer_id, str):
            return None
        customer_id = customer_id.strip().upper()
        if (
            len(customer_id) != 5
            or not customer_id.startswith("C")
            or not customer_id[1:].isascii()
            or not customer_id[1:].isdigit()
        ):
            return None
        return customer_id

    @staticmethod
    def valid_pin(pin):
        return (
            isinstance(pin, str) and len(pin) == 4 and pin.isascii() and pin.isdigit()
        )

    def build_result(
        self,
        verified=False,
        reason="verification_failed",
        token=None,
        customer_id=None,
    ):
        return {
            "verification_version": VERSION,
            "verified": verified,
            "reason": reason,
            "customer_id": customer_id if verified else None,
            "session_token": token if verified else None,
            "expires_in_seconds": (SESSION_TTL if verified else 0),
            "remaining_attempts": max(0, MAX_ATTEMPTS - self.failed_attempts),
            "locked": self.locked,
            "can_access_customer_data": verified,
            "can_modify_database": False,
            "can_execute_financial_action": False,
        }

    def record_failure(self):
        self.failed_attempts += 1
        if self.failed_attempts >= MAX_ATTEMPTS:
            self.locked = True
        return self.build_result(
            reason=(
                "maximum_attempts_exceeded" if self.locked else "verification_failed"
            )
        )

    def verify(self, customer_id, pin):
        # Invalidate any previous authorization.
        self.logout()
        if self.locked:
            return self.build_result(reason="verification_locked")
        customer_id = self.normalize_customer_id(customer_id)
        if not customer_id or not self.valid_pin(pin):
            return self.record_failure()
        credential = self.credentials.get(customer_id)
        salt = credential["salt"] if credential else self.dummy_salt
        expected_hash = credential["hash"] if credential else self.dummy_hash
        candidate_hash = self.hash_pin(pin, salt)
        matches = hmac.compare_digest(candidate_hash, expected_hash)
        if credential is None or not matches:
            return self.record_failure()
        if not self.database.customer_exists(customer_id):
            return self.record_failure()
        token = secrets.token_urlsafe(32)
        self.session = {
            "customer_id": customer_id,
            "token": token,
            "expires_at": self.clock() + SESSION_TTL,
        }
        self.failed_attempts = 0
        return self.build_result(
            verified=True,
            reason="identity_verified",
            token=token,
            customer_id=customer_id,
        )

    def authorize(self, token, customer_id):
        if self.locked or self.session is None:
            return False
        if self.clock() >= self.session["expires_at"]:
            self.logout()
            return False
        if not isinstance(token, str):
            return False
        if not token.isascii() or len(token) > 128:
            return False
        customer_id = self.normalize_customer_id(customer_id)
        if customer_id != self.session["customer_id"]:
            return False
        return hmac.compare_digest(token, self.session["token"])

    def logout(self):
        self.session = None


def main():
    print("=" * 65)
    print("FINVOICE AI - CUSTOMER VERIFICATION V1.0")
    print("=" * 65)
    start = time.perf_counter()
    simulated_time = [1000.0]
    engine = CustomerVerification(clock=lambda: simulated_time[0])
    results = []

    def check(name, passed):
        passed = bool(passed)
        results.append(
            {
                "test": name,
                "passed": passed,
            }
        )
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")

    result = engine.verify("C1001", "4821")
    token = result["session_token"]
    check(
        "Valid customer authentication",
        result["verified"] is True,
    )
    check(
        "Secure session token generated",
        isinstance(token, str) and len(token) >= 32,
    )
    check(
        "Authorized customer access",
        engine.authorize(token, "C1001"),
    )
    check(
        "Cross-customer access rejected",
        not engine.authorize(token, "C1002"),
    )
    check(
        "Invalid session token rejected",
        not engine.authorize("invalid-token", "C1001"),
    )
    check(
        "Missing session token rejected",
        not engine.authorize(None, "C1001"),
    )
    check(
        "Non-ASCII token rejected",
        not engine.authorize("invalid-\u00e9", "C1001"),
    )
    check(
        "Database modification permission disabled",
        result["can_modify_database"] is False,
    )
    check(
        "Financial transaction permission disabled",
        result["can_execute_financial_action"] is False,
    )
    simulated_time[0] += SESSION_TTL
    check(
        "Expired session rejected",
        not engine.authorize(token, "C1001"),
    )
    result = engine.verify(" c1001 ", "4821")
    new_token = result["session_token"]
    check(
        "Customer ID normalization",
        result["verified"] is True,
    )
    check(
        "New session token generated",
        new_token is not None and new_token != token,
    )
    check(
        "Old session token invalidated",
        not engine.authorize(token, "C1001"),
    )
    engine.logout()
    check(
        "Logout invalidates authorization",
        not engine.authorize(new_token, "C1001"),
    )
    result = engine.verify("C9999", "1234")
    check(
        "Unknown customer rejected",
        not result["verified"],
    )
    check(
        "Unknown customer identity not disclosed",
        result["customer_id"] is None,
    )
    result = engine.verify("C1001", "0000")
    check(
        "Incorrect PIN rejected",
        not result["verified"],
    )
    check(
        "Failed attempt counter",
        result["remaining_attempts"] == 1,
    )
    result = engine.verify("C1001", "abcd")
    check(
        "Malformed PIN rejected",
        not result["verified"],
    )
    check(
        "Maximum attempt lockout",
        result["locked"] is True,
    )
    result = engine.verify("C1001", "4821")
    check(
        "Correct PIN rejected after lockout",
        not result["verified"] and result["reason"] == "verification_locked",
    )
    check(
        "Locked session cannot access customer data",
        not engine.authorize(new_token, "C1001"),
    )
    passed = sum(item["passed"] for item in results)
    total = len(results)
    report = {
        "project": "FinVoice AI",
        "task": "06.2",
        "component": "Customer Identity Verification",
        "version": VERSION,
        "configuration": {
            "authentication_type": "synthetic_demo_pin",
            "hash_algorithm": "PBKDF2-HMAC-SHA256",
            "hash_iterations": HASH_ITERATIONS,
            "maximum_attempts": MAX_ATTEMPTS,
            "session_ttl_seconds": SESSION_TTL,
            "persistent_lockout": False,
            "real_customer_authentication": False,
        },
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "success_rate": round(passed / total * 100, 2),
            "execution_time_seconds": round(time.perf_counter() - start, 6),
            "approved": passed == total,
        },
        "results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "customer_verification_report.json"
    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8",
    )
    print("\nTEST SUMMARY")
    print(json.dumps(report["summary"], indent=4))
    print(f"\nReport saved: {report_path}")
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
