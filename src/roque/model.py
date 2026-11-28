import torch
from torch import nn


class PairwiseRouter(nn.Module):
    """Prompt-conditioned model utility; pairwise logits are exactly antisymmetric."""

    def __init__(
        self,
        num_models: int,
        text_dim: int,
        model_dim: int = 128,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.model_embeddings = nn.Embedding(num_models, model_dim)
        self.prompt_projection = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, model_dim),
            nn.LayerNorm(model_dim),
        )
        self.utility = nn.Sequential(
            nn.Linear(model_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def score(self, prompt: torch.Tensor, model_ids: torch.Tensor) -> torch.Tensor:
        prompt_vec = self.prompt_projection(prompt)
        model_vec = self.model_embeddings(model_ids)
        expanded = (
            prompt_vec.unsqueeze(1).expand_as(model_vec) if model_vec.ndim == 3 else prompt_vec
        )
        return self.utility(torch.cat([expanded, model_vec], dim=-1)).squeeze(-1)

    def forward(
        self, prompt: torch.Tensor, model_a: torch.Tensor, model_b: torch.Tensor
    ) -> torch.Tensor:
        return self.score(prompt, model_a) - self.score(prompt, model_b)
