from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from roque.cli import app
from roque.config import AppConfig, load_backbones, load_config

REPO = Path(__file__).resolve().parents[1]


def test_default_config_loads():
    cfg = load_config(REPO / "configs" / "default.yaml")
    assert cfg.encoder.revision is None
    assert len(cfg.routing.candidates) == 2


def test_fractions_must_leave_room_for_training(config):
    raw = config.model_dump()
    raw["training"]["validation_fraction"] = 0.6
    raw["training"]["test_fraction"] = 0.5
    with pytest.raises(ValidationError):
        AppConfig.model_validate(raw)


def test_candidate_ids_must_be_unique(config):
    raw = config.model_dump()
    raw["routing"]["candidates"][1]["id"] = raw["routing"]["candidates"][0]["id"]
    with pytest.raises(ValidationError):
        AppConfig.model_validate(raw)


def test_backbones_file_is_loaded():
    ids = [b.id for b in load_backbones(REPO / "configs" / "backbones.yaml")]
    assert "BAAI/bge-base-en-v1.5" in ids


def test_cli_validate_and_backbones():
    runner = CliRunner()
    result = runner.invoke(app, ["validate", "--config", str(REPO / "configs" / "default.yaml")])
    assert result.exit_code == 0
    assert "Valid configuration" in result.output

    result = runner.invoke(app, ["backbones", "--path", str(REPO / "configs" / "backbones.yaml")])
    assert result.exit_code == 0
    assert "BAAI/bge-base-en-v1.5" in result.output
