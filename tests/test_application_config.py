import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))

from application_config import (
    ApplicationConfig,
    parse_config,
    prepare_runtime,
    required_files,
    run_preflight,
)


@pytest.fixture
def demo_config(tmp_path):
    config = ApplicationConfig(project_root=tmp_path)

    for path in required_files(config).values():
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        path.write_bytes(b"synthetic-test-fixture")

    config.intent_model_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = config.intent_model_directory / "test_model.joblib"

    model_path.write_bytes(b"synthetic-model-fixture")

    return config


def test_default_configuration():
    config = ApplicationConfig()

    assert config.language == "auto"
    assert config.input_mode == "menu"
    assert config.speech_enabled is True
    assert config.online_public_tts_enabled is True
    assert config.online_private_tts_enabled is False
    assert config.private_text_only is True
    assert config.private_offline_tts_enabled is False
    assert ApplicationConfig(private_text_only=False).private_text_only is True
    assert config.financial_transactions_enabled is False
    assert config.synthetic_demo_only is True


@pytest.mark.parametrize(
    "language",
    ["auto", "en", "hi", "bn"],
)
def test_supported_languages(language):
    config = parse_config(["--language", language])

    assert config.language == language

    expected = None if language == "auto" else language

    assert config.input_language == expected


@pytest.mark.parametrize(
    "mode",
    ["menu", "text", "voice"],
)
def test_supported_input_modes(mode):
    config = parse_config(["--input-mode", mode])

    assert config.input_mode == mode


@pytest.mark.parametrize(
    ("argument", "expected"),
    [
        ("--offline", (True, False, False)),
        ("--mute", (False, False, False)),
        ("--private-text-only", (True, True, False)),
    ],
)
def test_speech_configuration(argument, expected):
    config = parse_config([argument])

    actual = (
        config.speech_enabled,
        config.online_public_tts_enabled,
        config.private_offline_tts_enabled,
    )

    assert actual == expected


def test_invalid_language():
    with pytest.raises(ValueError):
        ApplicationConfig(language="fr")


def test_invalid_input_mode():
    with pytest.raises(ValueError):
        ApplicationConfig(input_mode="video")


def test_invalid_boolean_configuration():
    with pytest.raises(TypeError):
        ApplicationConfig(speech_enabled="yes")


def test_project_paths(tmp_path):
    config = ApplicationConfig(project_root=tmp_path)

    assert config.database_path == (tmp_path / "data" / "finvoice.db")

    assert config.intent_model_directory == (tmp_path / "models" / "v2.2")

    assert config.stt_model_directory == (tmp_path / "models" / "stt" / "base")

    assert config.report_directory == (tmp_path / "reports" / "application")


def test_successful_preflight(demo_config):
    report = run_preflight(demo_config)

    assert report["summary"]["total_checks"] == 15
    assert report["summary"]["passed"] == 15
    assert report["summary"]["failed"] == 0
    assert report["summary"]["approved"] is True


def test_missing_required_file(demo_config):
    demo_config.database_path.unlink()

    report = run_preflight(demo_config)

    assert report["summary"]["approved"] is False
    assert report["summary"]["failed"] == 1


def test_empty_required_file(demo_config):
    demo_config.knowledge_base_path.write_bytes(b"")

    report = run_preflight(demo_config)

    assert report["summary"]["approved"] is False
    assert report["summary"]["failed"] == 1


def test_missing_model_artifact(demo_config):
    model_path = demo_config.intent_model_directory / "test_model.joblib"

    model_path.unlink()

    report = run_preflight(demo_config)

    assert report["summary"]["approved"] is False
    assert report["summary"]["failed"] == 1


def test_runtime_directory_creation(tmp_path):
    config = ApplicationConfig(project_root=tmp_path)

    prepare_runtime(config)

    assert config.audio_runtime_directory.is_dir()
    assert config.report_directory.is_dir()

    # Runtime initialization must not create
    # or modify the financial database.
    assert not config.database_path.exists()


def test_configuration_serialization():
    config = ApplicationConfig()

    serialized = json.dumps(config.to_dict())

    restored = json.loads(serialized)

    assert restored["project"] == "FinVoice AI"
    assert restored["online_private_tts_enabled"] is False
    assert restored["financial_transactions_enabled"] is False
    assert restored["synthetic_demo_only"] is True
