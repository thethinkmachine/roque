import torch
from transformers import AutoModel, AutoTokenizer


class HFTextEncoder:
    """Frozen Hugging Face transformer with attention-mask mean pooling."""

    def __init__(
        self,
        model_name: str,
        max_length: int = 512,
        device: str | None = None,
        revision: str | None = None,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.model = AutoModel.from_pretrained(model_name, revision=revision).to(self.device).eval()
        self.max_length = max_length
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.dimension = int(self.model.config.hidden_size)

    @torch.inference_mode()
    def encode(
        self, texts: list[str], batch_size: int = 32, normalize: bool = True
    ) -> torch.Tensor:
        chunks = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            output = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(output.dtype)
            pooled = (output * mask).sum(1) / mask.sum(1).clamp(min=1)
            if normalize:
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            chunks.append(pooled.cpu())
        return torch.cat(chunks) if chunks else torch.empty((0, self.dimension))
