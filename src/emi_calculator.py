import json
import time
from decimal import (
    ROUND_HALF_UP,
    Decimal,
    InvalidOperation,
    localcontext,
)
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "business"
VERSION = "1.0"
MIN_PRINCIPAL = Decimal(1000)
MAX_PRINCIPAL = Decimal(100000000)
MAX_INTEREST = Decimal(60)
MIN_TENURE = 1
MAX_TENURE = 360
MONEY_PRECISION = Decimal("0.01")


class EMICalculator:
    @staticmethod
    def to_decimal(value, field_name):
        if isinstance(value, bool):
            raise TypeError(f"Invalid {field_name}")
        try:
            result = Decimal(str(value))
        except (InvalidOperation, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid {field_name}") from exc
        if not result.is_finite():
            raise ValueError(f"Invalid {field_name}")
        return result

    @staticmethod
    def round_money(value):
        return value.quantize(
            MONEY_PRECISION,
            rounding=ROUND_HALF_UP,
        )

    def validate_inputs(
        self,
        principal,
        annual_interest,
        tenure_months,
    ):
        principal = self.to_decimal(principal, "principal")
        annual_interest = self.to_decimal(annual_interest, "annual_interest")
        tenure = self.to_decimal(tenure_months, "tenure_months")
        if not MIN_PRINCIPAL <= principal <= MAX_PRINCIPAL:
            raise ValueError("Principal outside supported range")
        if principal != self.round_money(principal):
            raise ValueError("Principal must have at most two decimal places")
        if not Decimal(0) <= annual_interest <= MAX_INTEREST:
            raise ValueError("Interest rate outside supported range")
        if tenure != tenure.to_integral_value():
            raise ValueError("Tenure must be a whole number")
        if not MIN_TENURE <= tenure <= MAX_TENURE:
            raise ValueError("Tenure outside supported range")
        return principal, annual_interest, int(tenure)

    def calculate(
        self,
        principal,
        annual_interest,
        tenure_months,
        include_schedule=True,
    ):
        start = time.perf_counter()
        principal, annual_interest, tenure = self.validate_inputs(
            principal,
            annual_interest,
            tenure_months,
        )
        with localcontext() as context:
            context.prec = 50
            monthly_rate = annual_interest / Decimal(1200)
            if monthly_rate == 0:
                exact_emi = principal / Decimal(tenure)
            else:
                # Equivalent formula using negative exponent.
                denominator = Decimal(1) - (Decimal(1) + monthly_rate) ** (-tenure)
                if denominator == 0:
                    exact_emi = principal / Decimal(tenure)
                else:
                    exact_emi = principal * monthly_rate / denominator
            monthly_emi = self.round_money(exact_emi)
            balance = principal
            total_interest = Decimal(0)
            total_payment = Decimal(0)
            schedule = []
            for month in range(1, tenure + 1):
                opening_balance = balance
                interest = self.round_money(balance * monthly_rate)
                if month == tenure:
                    principal_payment = balance
                    payment = principal_payment + interest
                else:
                    principal_payment = min(
                        balance,
                        max(
                            Decimal(0),
                            monthly_emi - interest,
                        ),
                    )
                    payment = principal_payment + interest
                balance = self.round_money(balance - principal_payment)
                total_interest += interest
                total_payment += payment
                schedule.append(
                    {
                        "month": month,
                        "opening_balance": float(opening_balance),
                        "payment": float(payment),
                        "principal_component": float(principal_payment),
                        "interest_component": float(interest),
                        "closing_balance": float(balance),
                    }
                )
            return {
                "calculator_version": VERSION,
                "currency": "INR",
                "calculation_type": "reducing_balance",
                "principal": float(principal),
                "annual_interest_rate": float(annual_interest),
                "tenure_months": tenure,
                "monthly_emi": float(monthly_emi),
                "final_installment": schedule[-1]["payment"],
                "total_interest": float(total_interest),
                "total_repayment": float(total_payment),
                "remaining_balance": float(balance),
                "amortization_schedule": (schedule if include_schedule else []),
                "processing_time_seconds": round(time.perf_counter() - start, 6),
                "estimated_payment": True,
                "can_access_customer_data": False,
                "can_modify_database": False,
                "can_execute_financial_action": False,
            }


def main():
    print("=" * 65)
    print("FINVOICE AI - EMI CALCULATOR V1.0")
    print("=" * 65)
    start = time.perf_counter()
    calculator = EMICalculator()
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

    def rejects(principal, interest, tenure):
        try:
            calculator.calculate(principal, interest, tenure)
        except (ValueError, TypeError):
            return True
        return False

    example = calculator.calculate(100000, 12, 24)
    check(
        "Standard EMI calculation",
        abs(example["monthly_emi"] - 4707.35) < 0.01,
    )
    check(
        "Amortization schedule length",
        len(example["amortization_schedule"]) == 24,
    )
    check(
        "Final balance is zero",
        example["remaining_balance"] == 0,
    )
    check(
        "Total repayment reconciliation",
        abs(
            example["total_repayment"]
            - example["principal"]
            - example["total_interest"]
        )
        < 0.01,
    )
    check(
        "Principal component reconciliation",
        abs(
            sum(row["principal_component"] for row in example["amortization_schedule"])
            - 100000
        )
        < 0.01,
    )
    check(
        "Interest component reconciliation",
        abs(
            sum(row["interest_component"] for row in example["amortization_schedule"])
            - example["total_interest"]
        )
        < 0.01,
    )
    check(
        "Non-negative remaining balances",
        all(row["closing_balance"] >= 0 for row in example["amortization_schedule"]),
    )
    check(
        "Monthly payment reconciliation",
        all(
            abs(row["payment"] - row["principal_component"] - row["interest_component"])
            < 0.01
            for row in example["amortization_schedule"]
        ),
    )
    zero = calculator.calculate(120000, 0, 12)
    check(
        "Zero-interest EMI",
        zero["monthly_emi"] == 10000,
    )
    check(
        "Zero-interest repayment",
        zero["total_repayment"] == 120000,
    )
    check(
        "Zero-interest total interest",
        zero["total_interest"] == 0,
    )
    single = calculator.calculate(100000, 12, 1)
    check(
        "Single-month loan",
        single["monthly_emi"] == 101000,
    )
    check(
        "Maximum tenure supported",
        len(calculator.calculate(100000, 12, 360)["amortization_schedule"]) == 360,
    )
    check(
        "Minimum principal supported",
        calculator.calculate(1000, 12, 12)["remaining_balance"] == 0,
    )
    check(
        "Maximum principal supported",
        calculator.calculate(100000000, 12, 12)["remaining_balance"] == 0,
    )
    check(
        "Maximum interest supported",
        calculator.calculate(100000, 60, 12)["remaining_balance"] == 0,
    )
    invalid_cases = [
        ("Negative principal rejected", -1000, 12, 12),
        ("Zero principal rejected", 0, 12, 12),
        ("Excessive principal rejected", 100000001, 12, 12),
        ("Negative interest rejected", 100000, -1, 12),
        ("Excessive interest rejected", 100000, 61, 12),
        ("Zero tenure rejected", 100000, 12, 0),
        ("Negative tenure rejected", 100000, 12, -1),
        ("Excessive tenure rejected", 100000, 12, 361),
        ("Fractional tenure rejected", 100000, 12, 12.5),
        ("Invalid text rejected", "invalid", 12, 12),
        ("NaN rejected", "NaN", 12, 12),
        ("Infinity rejected", "Infinity", 12, 12),
        ("Boolean rejected", True, 12, 12),
        ("Missing value rejected", None, 12, 12),
        ("Excess principal precision rejected", 1000.001, 12, 12),
    ]
    for name, principal, interest, tenure in invalid_cases:
        check(
            name,
            rejects(principal, interest, tenure),
        )
    compact = calculator.calculate(
        100000,
        12,
        24,
        include_schedule=False,
    )
    check(
        "Compact response supported",
        compact["amortization_schedule"] == [],
    )
    check(
        "Compact calculation consistency",
        compact["total_repayment"] == example["total_repayment"],
    )
    check(
        "Customer data permission disabled",
        not example["can_access_customer_data"],
    )
    check(
        "Database modification disabled",
        not example["can_modify_database"],
    )
    check(
        "Financial transaction disabled",
        not example["can_execute_financial_action"],
    )
    rounded = calculator.calculate(1000, 0, 3)
    check(
        "Final installment rounding adjustment",
        rounded["final_installment"] == 333.34 and rounded["total_repayment"] == 1000,
    )
    check(
        "Higher interest increases EMI",
        calculator.calculate(100000, 15, 24)["monthly_emi"] > example["monthly_emi"],
    )
    check(
        "Longer tenure reduces EMI",
        calculator.calculate(100000, 12, 36)["monthly_emi"] < example["monthly_emi"],
    )
    passed = sum(item["passed"] for item in results)
    total = len(results)
    report = {
        "project": "FinVoice AI",
        "task": "06.3",
        "component": "Financial EMI Calculation Engine",
        "version": VERSION,
        "configuration": {
            "currency": "INR",
            "precision": "Decimal",
            "rounding": "ROUND_HALF_UP",
            "minimum_principal": float(MIN_PRINCIPAL),
            "maximum_principal": float(MAX_PRINCIPAL),
            "maximum_annual_interest": float(MAX_INTEREST),
            "minimum_tenure_months": MIN_TENURE,
            "maximum_tenure_months": MAX_TENURE,
        },
        "summary": {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "success_rate": round(passed / total * 100, 2),
            "execution_time_seconds": round(time.perf_counter() - start, 6),
            "approved": passed == total,
        },
        "example_calculation": example,
        "results": results,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "emi_calculator_report.json"
    report_path.write_text(
        json.dumps(report, indent=4, allow_nan=False),
        encoding="utf-8",
    )
    print("\nEXAMPLE CALCULATION")
    for key in (
        "principal",
        "annual_interest_rate",
        "tenure_months",
        "monthly_emi",
        "total_interest",
        "total_repayment",
        "remaining_balance",
    ):
        print(f"{key}: {example[key]}")
    print("\nTEST SUMMARY")
    print(json.dumps(report["summary"], indent=4))
    print(f"\nReport saved: {report_path}")
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
