import json

import pytest
import torch

from roque.evaluate import evaluate
from roque.train import train


def test_train_writes_checkpoint_metrics_and_manifest(
    config, pairwise_path, fake_encoder, tmp_path
):
    out = tmp_path / "run"
    report = train(config, str(pairwise_path), str(out))

    ckpt = torch.load(out / "best.pt", weights_only=True)
    assert set(ckpt["model_ids"]) == {c.id for c in config.routing.candidates}
    assert ckpt["encoder_name"] == "fake/encoder"
    assert ckpt["encoder_revision"] is None
    assert ckpt["text_dim"] == 16  # FakeEncoder dimension (conftest.DIM)
    assert 1 <= len(report["history"]) <= config.training.epochs
    assert 0.0 <= report["test"]["accuracy"] <= 1.0

    saved = json.loads((out / "metrics.json").read_text())
    assert "validation_calibrated_threshold" in saved
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["encoder_revision"] is None
    assert manifest["unique_prompts"] == 30


def test_train_rejects_models_missing_from_config(config, tmp_path, fake_encoder):
    data = tmp_path / "bad.jsonl"
    rows = [
        {
            "prompt_id": f"p{i}",
            "prompt": f"q{i}",
            "model_a": "provider/unknown",
            "model_b": "provider/model-mid",
            "winner": "a",
        }
        for i in range(6)
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with pytest.raises(ValueError, match="absent from config"):
        train(config, str(data), str(tmp_path / "run"))


def test_evaluate_reports_baselines_and_prompt_level_bootstrap(
    trained_checkpoint, score_matrix_path, tmp_path, fake_encoder
):
    out = tmp_path / "eval.json"
    result = evaluate(str(trained_checkpoint), str(score_matrix_path), str(out))

    assert result["n_prompts"] == 12
    assert result["bootstrap"]["resampling_unit"] == "prompt_id"
    assert set(result["baselines"]) == {"random", "cheapest", "best_global", "learned", "oracle"}
    assert result["baselines"]["oracle"]["oracle_regret"] == 0.0
    assert result["baselines"]["oracle"]["oracle_match_rate"] == 1.0
    assert json.loads(out.read_text()) == result


def test_evaluate_requires_prompt_id_column(trained_checkpoint, tmp_path, fake_encoder):
    import pandas as pd

    path = tmp_path / "no_id.csv"
    pd.DataFrame(
        {
            "prompt": ["a"],
            "provider/model-premium": [0.5],
            "provider/model-mid": [0.4],
            "provider/model-budget": [0.3],
        }
    ).to_csv(path, index=False)
    with pytest.raises(ValueError, match="prompt_id"):
        evaluate(str(trained_checkpoint), str(path), str(tmp_path / "e.json"))
