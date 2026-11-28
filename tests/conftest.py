import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from roque.config import AppConfig

REPO = Path(__file__).resolve().parents[1]
DIM = 16
CANDIDATES = [
    {"id": "provider/model-premium", "cost_per_1k_tokens": 0.010, "relative_strength": 1.0},
    {"id": "provider/model-mid", "cost_per_1k_tokens": 0.003, "relative_strength": 0.85},
    {"id": "provider/model-budget", "cost_per_1k_tokens": 0.001, "relative_strength": 0.7},
]
QUALITY = {"provider/model-premium": 0.9, "provider/model-mid": 0.6, "provider/model-budget": 0.3}


class FakeEncoder:
    """Deterministic stand-in for HFTextEncoder: no network, no model weights."""

    def __init__(self, model_name, max_length=512, device=None, revision=None):
        self.dimension = DIM

    def encode(self, texts, batch_size=32, normalize=True):
        rows = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
            vec = torch.from_numpy(np.random.default_rng(seed).standard_normal(DIM)).float()
            rows.append(torch.nn.functional.normalize(vec, dim=0) if normalize else vec)
        return torch.stack(rows) if rows else torch.empty((0, DIM))


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    # Keep MLflow's ./mlruns and any relative outputs out of the repository.
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def fake_encoder(monkeypatch):
    for module in ("roque.train", "roque.evaluate", "roque.api"):
        monkeypatch.setattr(f"{module}.HFTextEncoder", FakeEncoder)
    return FakeEncoder


@pytest.fixture
def config() -> AppConfig:
    return AppConfig.model_validate(
        {
            "seed": 42,
            "encoder": {"model_name": "fake/encoder"},
            "model": {"model_embedding_dim": 8, "hidden_dim": 16, "dropout": 0.0},
            "training": {"epochs": 3, "batch_size": 16, "patience": 3},
            "routing": {"candidates": CANDIDATES},
        }
    )


def make_pairwise_rows(n_prompts: int = 30, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    ids = list(QUALITY)
    rows = []
    for p in range(n_prompts):
        for _ in range(2):
            a, b = rng.choice(len(ids), size=2, replace=False)
            qa = QUALITY[ids[a]] + rng.normal(0, 0.1)
            qb = QUALITY[ids[b]] + rng.normal(0, 0.1)
            rows.append(
                {
                    "prompt_id": f"p{p:03d}",
                    "prompt": f"question {p} about topic {p % 7}",
                    "model_a": ids[a],
                    "model_b": ids[b],
                    "winner": "a" if qa > qb else "b",
                }
            )
    return rows


@pytest.fixture
def pairwise_path(tmp_path) -> Path:
    path = tmp_path / "pairwise.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in make_pairwise_rows()) + "\n")
    return path


@pytest.fixture
def score_matrix_path(tmp_path) -> Path:
    rng = np.random.default_rng(1)
    rows = []
    for p in range(12):
        row = {"prompt_id": f"p{p:03d}", "prompt": f"question {p} about topic {p % 7}"}
        for model, quality in QUALITY.items():
            row[model] = round(float(quality + rng.normal(0, 0.1)), 4)
        rows.append(row)
    path = tmp_path / "scores.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture
def trained_checkpoint(config, pairwise_path, fake_encoder, tmp_path) -> Path:
    from roque.train import train

    out = tmp_path / "run"
    train(config, str(pairwise_path), str(out))
    return out / "best.pt"
