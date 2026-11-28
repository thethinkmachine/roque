from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator


class EncoderConfig(BaseModel):
    model_name: str = "BAAI/bge-base-en-v1.5"
    # Pin a Hugging Face commit hash or tag so training and serving load identical weights.
    revision: str | None = None
    max_length: int = Field(default=512, ge=8, le=8192)
    batch_size: int = Field(default=32, ge=1)
    normalize_embeddings: bool = True


class ModelConfig(BaseModel):
    model_embedding_dim: int = Field(default=128, ge=2)
    hidden_dim: int = Field(default=256, ge=2)
    dropout: float = Field(default=0.1, ge=0, lt=1)


class TrainingConfig(BaseModel):
    epochs: int = Field(default=10, ge=1)
    learning_rate: float = Field(default=3e-4, gt=0)
    weight_decay: float = Field(default=0.01, ge=0)
    batch_size: int = Field(default=64, ge=1)
    patience: int = Field(default=3, ge=1)
    validation_fraction: float = Field(default=0.15, gt=0, lt=1)
    test_fraction: float = Field(default=0.15, gt=0, lt=1)
    threshold_target_share: float = Field(default=0.5, ge=0, le=1)

    @model_validator(mode="after")
    def fractions_fit(self):
        if self.validation_fraction + self.test_fraction >= 1:
            raise ValueError("validation_fraction + test_fraction must be less than 1")
        return self


class Candidate(BaseModel):
    id: str = Field(min_length=1)
    cost_per_1k_tokens: float = Field(ge=0)
    relative_strength: float = 1.0


class RoutingConfig(BaseModel):
    candidates: list[Candidate] = Field(min_length=2)

    @model_validator(mode="after")
    def unique_ids(self):
        ids = [x.id for x in self.candidates]
        if len(ids) != len(set(ids)):
            raise ValueError("candidate model IDs must be unique")
        return self


class AppConfig(BaseModel):
    seed: int = 42
    encoder: EncoderConfig = Field(default_factory=EncoderConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    routing: RoutingConfig


def load_config(path: str | Path) -> AppConfig:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text())
    return AppConfig.model_validate(raw)


class Backbone(BaseModel):
    id: str = Field(min_length=1)
    role: str = ""


def load_backbones(path: str | Path = "configs/backbones.yaml") -> list[Backbone]:
    """Candidate encoders to benchmark (not a ranking); see configs/backbones.yaml."""
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text()) or {}
    return [Backbone.model_validate(item) for item in raw.get("backbones", [])]
