import hmac
import secrets
import sqlite3
import time
import unicodedata

from customer_verification import CustomerVerification
from database_service import DatabaseService

VERSION = "1.0"
CONFIRMATION_TTL = 120


class ComplaintService:
    def __init__(self, database=None, verification=None):
        self.database = database or DatabaseService()
        self.verification = verification or CustomerVerification(database=self.database)
        self.pending = None

    @staticmethod
    def result(status, reason, data=None, modified=False):
        return {
            "complaint_service_version": VERSION,
            "status": status,
            "reason": reason,
            "data": data,
            "database_modified": modified,
            "can_execute_financial_action": False,
        }

    @staticmethod
    def normalize_description(description):
        if not isinstance(description, str):
            return ""
        description = unicodedata.normalize("NFKC", description)
        return " ".join(description.split())

    def prepare_complaint(
        self,
        customer_id,
        session_token,
        description,
    ):
        self.pending = None
        if not self.verification.authorize(session_token, customer_id):
            return self.result("rejected", "authorization_required")
        description = self.normalize_description(description)
        if not 10 <= len(description) <= 1000 or not any(
            c.isalpha() for c in description
        ):
            return self.result("rejected", "invalid_description")
        confirmation_token = secrets.token_urlsafe(32)
        self.pending = {
            "customer_id": customer_id.strip().upper(),
            "session_token": session_token,
            "description": description,
            "confirmation_token": confirmation_token,
            "expires_at": (time.monotonic() + CONFIRMATION_TTL),
        }
        return self.result(
            "confirmation_required",
            "complaint_prepared",
            {
                "description": description,
                "confirmation_token": confirmation_token,
                "expires_in_seconds": CONFIRMATION_TTL,
            },
        )

    def confirm_complaint(
        self,
        customer_id,
        session_token,
        confirmation_token,
        confirmed=False,
    ):
        pending = self.pending
        self.pending = None
        if not self.verification.authorize(session_token, customer_id):
            return self.result("rejected", "authorization_required")
        if pending is None:
            return self.result("rejected", "no_pending_complaint")
        if confirmed is not True:
            return self.result("cancelled", "customer_did_not_confirm")
        if time.monotonic() >= pending["expires_at"]:
            return self.result("rejected", "confirmation_expired")
        if (
            customer_id.strip().upper() != pending["customer_id"]
            or session_token != pending["session_token"]
        ):
            return self.result("rejected", "session_mismatch")
        if (
            not isinstance(confirmation_token, str)
            or not confirmation_token.isascii()
            or len(confirmation_token) > 128
            or not hmac.compare_digest(
                confirmation_token,
                pending["confirmation_token"],
            )
        ):
            return self.result("rejected", "invalid_confirmation_token")
        customer_id = pending["customer_id"]
        description = pending["description"]
        connection = None
        try:
            connection = sqlite3.connect(
                self.database.database_path.as_uri() + "?mode=rw",
                uri=True,
                timeout=5,
            )
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                """
                SELECT complaint_id, description
                FROM complaints
                WHERE customer_id = ?
                AND status = 'OPEN'
                """,
                (customer_id,),
            ).fetchall()
            for complaint_id, existing_description in existing:
                normalized = self.normalize_description(existing_description)
                if normalized.casefold() == description.casefold():
                    connection.rollback()
                    return self.result(
                        "duplicate",
                        "existing_open_complaint",
                        {
                            "reference": f"CMP-{complaint_id:06d}",
                        },
                    )
            if not self.verification.authorize(session_token, customer_id):
                connection.rollback()
                return self.result("rejected", "authorization_required")
            cursor = connection.execute(
                """
                INSERT INTO complaints
                (customer_id, description, status)
                VALUES (?, ?, 'OPEN')
                """,
                (customer_id, description),
            )
            complaint_id = cursor.lastrowid
            connection.commit()
            return self.result(
                "success",
                "complaint_registered",
                {
                    "reference": f"CMP-{complaint_id:06d}",
                    "status": "OPEN",
                },
                modified=True,
            )
        except sqlite3.Error:
            if connection is not None:
                connection.rollback()
            return self.result("error", "database_operation_failed")
        finally:
            if connection is not None:
                connection.close()

    def get_complaints(self, customer_id, session_token):
        if not self.verification.authorize(session_token, customer_id):
            return self.result("rejected", "authorization_required")
        try:
            complaints = self.database.get_customer_complaints(customer_id)
        except (sqlite3.Error, ValueError, TypeError):
            return self.result("error", "complaint_retrieval_failed")
        data = [
            {
                "reference": f"CMP-{item['complaint_id']:06d}",
                "description": item["description"],
                "status": item["status"],
                "created_at": item["created_at"],
            }
            for item in complaints
        ]
        return self.result("success", "complaints_retrieved", data)

    def cancel_pending(self):
        self.pending = None
        return self.result("cancelled", "pending_complaint_cancelled")
