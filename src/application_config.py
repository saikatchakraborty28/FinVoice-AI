import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

VERSION = "1.0"

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SUPPORTED_LANGUAGES = ("auto", "en", "hi", "bn")
SUPPORTED_INPUT_MODES = ("menu", "voice", "text")


@dataclass(frozen=True, slots=True)
class ApplicationConfig:
    project_root: Path = PROJECT_ROOT

    language: str = "auto"
    input_mode: str = "menu"

    speech_enabled: bool = True
    offline_only: bool = False
    private_text_only: bool = True

    def __post_init__(self):
        object.__setattr__(
            self,
            "project_root",
            Path(self.project_root).resolve(),
        )

        if self.language not in SUPPORTED_LANGUAGES:
            raise ValueError("Unsupported application language.")

        if self.input_mode not in SUPPORTED_INPUT_MODES:
            raise ValueError("Unsupported input mode.")

        for value in (
            self.speech_enabled,
            self.offline_only,
            self.private_text_only,
        ):
            if not isinstance(value, bool):
                raise TypeError("Configuration flags must be boolean.")

        # Legacy options must never enable private or robotic speech.
        object.__setattr__(self, "private_text_only", True)

    @property
    def database_path(self):
        return self.project_root / "data" / "finvoice.db"

    @property
    def knowledge_base_path(self):
        return self.project_root / "knowledge_base" / "financial_kb.json"

    @property
    def intent_model_directory(self):
        return self.project_root / "models" / "v2.2"

    @property
    def stt_model_directory(self):
        return self.project_root / "models" / "stt" / "base"

    @property
    def audio_runtime_directory(self):
        return self.project_root / "audio" / "tts_runtime"

    @property
    def report_directory(self):
        return self.project_root / "reports" / "application"

    @property
    def online_public_tts_enabled(self):
        return self.speech_enabled and not self.offline_only

    @property
    def private_offline_tts_enabled(self):
        return False

    @property
    def online_private_tts_enabled(self):
        return False

    @property
    def financial_transactions_enabled(self):
        return False

    @property
    def synthetic_demo_only(self):
        return True

    @property
    def input_language(self):
        if self.language == "auto":
            return None

        return self.language

    def to_dict(self):
        return {
            "project": "FinVoice AI",
            "version": VERSION,
            "project_root": str(self.project_root),
            "language": self.language,
            "input_mode": self.input_mode,
            "supported_languages": list(SUPPORTED_LANGUAGES),
            "speech_enabled": self.speech_enabled,
            "offline_only": self.offline_only,
            "private_text_only": self.private_text_only,
            "online_public_tts_enabled": (self.online_public_tts_enabled),
            "private_offline_tts_enabled": (self.private_offline_tts_enabled),
            "online_private_tts_enabled": (self.online_private_tts_enabled),
            "financial_transactions_enabled": (self.financial_transactions_enabled),
            "synthetic_demo_only": (self.synthetic_demo_only),
            "database_path": str(self.database_path),
            "knowledge_base_path": str(self.knowledge_base_path),
            "intent_model_directory": str(self.intent_model_directory),
            "stt_model_directory": str(self.stt_model_directory),
            "audio_runtime_directory": str(self.audio_runtime_directory),
            "report_directory": str(self.report_directory),
        }


def parse_config(arguments=None, project_root=None):
    parser = argparse.ArgumentParser(description="FinVoice AI configuration")

    parser.add_argument(
        "--language",
        choices=SUPPORTED_LANGUAGES,
        default="auto",
    )

    parser.add_argument(
        "--input-mode",
        choices=SUPPORTED_INPUT_MODES,
        default="menu",
    )

    parser.add_argument(
        "--mute",
        action="store_true",
        help="Disable all assistant speech output.",
    )

    parser.add_argument(
        "--offline",
        action="store_true",
        help="Disable neural speech; use text only.",
    )

    parser.add_argument(
        "--private-text-only",
        action="store_true",
        default=True,
        help="Private responses are always text-only (legacy flag).",
    )

    args = parser.parse_args(arguments)

    return ApplicationConfig(
        project_root=(PROJECT_ROOT if project_root is None else project_root),
        language=args.language,
        input_mode=args.input_mode,
        speech_enabled=not args.mute,
        offline_only=args.offline,
        private_text_only=args.private_text_only,
    )


def required_files(config):
    source = config.project_root / "src"

    return {
        "financial_database": config.database_path,
        "knowledge_base": config.knowledge_base_path,
        "stt_model_weights": (config.stt_model_directory / "model.bin"),
        "stt_model_configuration": (config.stt_model_directory / "config.json"),
        "stt_tokenizer": (config.stt_model_directory / "tokenizer.json"),
        "intent_classifier": (source / "intent_classifier.py"),
        "integrated_assistant": (source / "integrated_assistant.py"),
        "speech_to_text": (source / "speech_to_text_v131.py"),
        "text_to_speech": (source / "text_to_speech.py"),
        "financial_normalizer": (source / "financial_text_normalizer.py"),
        "normalized_tts": (source / "normalized_tts.py"),
    }


def nonempty_file(path):
    return path.is_file() and path.stat().st_size > 0


def run_preflight(config):
    started = time.perf_counter()

    results = []

    for name, path in required_files(config).items():
        passed = nonempty_file(path)

        results.append(
            {
                "check": name,
                "path": str(path),
                "passed": passed,
            }
        )

    model_directory = config.intent_model_directory

    model_artifacts_present = model_directory.is_dir() and any(
        nonempty_file(path) for path in model_directory.rglob("*.joblib")
    )

    results.append(
        {
            "check": "intent_model_artifacts",
            "path": str(model_directory),
            "passed": model_artifacts_present,
        }
    )

    results.extend(
        [
            {
                "check": "financial_transactions_disabled",
                "passed": (not config.financial_transactions_enabled),
            },
            {
                "check": "private_cloud_tts_disabled",
                "passed": (not config.online_private_tts_enabled),
            },
            {
                "check": "synthetic_demo_restriction",
                "passed": config.synthetic_demo_only,
            },
        ]
    )

    total = len(results)

    passed = sum(result["passed"] for result in results)

    return {
        "project": "FinVoice AI",
        "task": "08.1",
        "component": "Application Configuration",
        "version": VERSION,
        "configuration": config.to_dict(),
        "summary": {
            "total_checks": total,
            "passed": passed,
            "failed": total - passed,
            "success_rate": round(
                passed / total * 100,
                2,
            ),
            "execution_time_seconds": round(
                time.perf_counter() - started,
                6,
            ),
            "approved": passed == total,
        },
        "results": results,
    }


def prepare_runtime(config):
    config.audio_runtime_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    config.report_directory.mkdir(
        parents=True,
        exist_ok=True,
    )


def main():
    config = parse_config()

    print("=" * 65)
    print("FINVOICE AI - APPLICATION CONFIGURATION V1.0")
    print("=" * 65)

    print("\nAPPLICATION SETTINGS")

    for key, value in config.to_dict().items():
        print(f"{key}: {value}")

    print("\nSTARTUP VALIDATION")

    report = run_preflight(config)

    for result in report["results"]:
        status = "PASS" if result["passed"] else "FAIL"

        print(f"[{status}] {result['check']}")

    prepare_runtime(config)

    report_path = config.report_directory / "application_config_report.json"

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 65)
    print("FINAL CONFIGURATION SUMMARY")
    print("=" * 65)

    for key, value in report["summary"].items():
        print(f"{key}: {value}")

    print(f"\nReport saved: {report_path}")

    if not report["summary"]["approved"]:
        print("\nAPPLICATION CONFIGURATION NEEDS REVIEW")
        return 1

    print("\nAPPLICATION CONFIGURATION APPROVED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
