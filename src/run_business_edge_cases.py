import ast
import re
import tempfile
from pathlib import Path
from unittest.mock import patch

import evaluate_business_edge_cases as edge

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = [
    ROOT / "src" / "customer_verification.py",
    ROOT / "src" / "evaluate_integrated_assistant.py",
    ROOT / "src" / "evaluate_customer_verification.py",
]


def literal(node):
    if isinstance(node, ast.Constant):
        return node.value
    return None


def is_pin(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9]{3,8}", value) is not None


def find_demo_pin(customer_id):
    for path in SOURCE_FILES:
        if not path.is_file():
            continue
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        candidates = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for key, value in zip(
                    node.keys,
                    node.values,
                    strict=True,
                ):
                    if literal(key) != customer_id:
                        continue
                    pin = literal(value)
                    if is_pin(pin):
                        candidates.add(pin)
                    if isinstance(value, ast.Dict):
                        for subkey, subvalue in zip(
                            value.keys,
                            value.values,
                            strict=True,
                        ):
                            pin = literal(subvalue)
                            if literal(subkey) in {
                                "pin",
                                "demo_pin",
                                "test_pin",
                            } and is_pin(pin):
                                candidates.add(pin)
            if isinstance(node, ast.Call):
                name = getattr(node.func, "attr", "")
                if (
                    name == "submit_credentials"
                    and len(node.args) >= 2
                    and literal(node.args[0]) == customer_id
                ):
                    pin = literal(node.args[1])
                    if is_pin(pin):
                        candidates.add(pin)
        if len(candidates) == 1:
            print(f"[PASS] Demo credential located for {customer_id} in {path.name}")
            return next(iter(candidates))
    return None


def verify_customer(path, customer, pin):
    customer_id, balance = customer
    assistant, router = edge.create_assistant(path)
    edge.query(
        assistant,
        edge.BALANCE_QUERY,
    )
    result = assistant.submit_credentials(
        customer_id,
        pin,
    )
    balance_match = edge.contains_balance(
        result,
        balance,
    )
    print(f"\nCUSTOMER: {customer_id}")
    print(f"Status: {result.get('status')}")
    print(f"Reason: {result.get('reason')}")
    print(f"Next action: {result.get('next_action')}")
    print(f"Session state: {router.memory.state}")
    print(f"Correct balance returned: {balance_match}")
    return balance_match


def main():
    print("=" * 65)
    print("FINVOICE AI - AUTHENTICATION DIAGNOSTIC")
    print("=" * 65)
    credentials = {}
    with tempfile.TemporaryDirectory(prefix="finvoice_auth_diagnostic_") as directory:
        test_db = Path(directory) / "diagnostic.db"
        edge.copy_database(test_db)
        customers = edge.select_demo_customers(test_db)
        for customer in customers:
            customer_id = customer[0]
            pin = find_demo_pin(customer_id)
            if pin is None:
                print(
                    f"[FAIL] Could not locate an unambiguous "
                    f"demo PIN for {customer_id}."
                )
                print(
                    "Inspect the configured demo credentials "
                    "in customer_verification.py."
                )
                raise SystemExit(1)
            credentials[customer_id] = pin
            if not verify_customer(
                test_db,
                customer,
                pin,
            ):
                print(
                    "[FAIL] Authentication or account retrieval requires investigation."
                )
                raise SystemExit(1)
    print("\n[PASS] Both demo customers verified")
    print("[PASS] Authentication preflight completed")

    def demo_input(prompt=""):
        for customer_id, pin in credentials.items():
            if customer_id in prompt:
                print(f"[PASS] Configured demo credential supplied for {customer_id}")
                return pin
        raise RuntimeError("Unexpected interactive input.")

    with (
        patch(
            "builtins.input",
            side_effect=demo_input,
        ),
        patch.object(
            edge,
            "getpass",
            demo_input,
            create=True,
        ),
    ):
        edge.main()


if __name__ == "__main__":
    main()
