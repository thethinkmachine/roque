import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .encoder import HFTextEncoder
from .metrics import bootstrap_mean_ci
from .model import PairwiseRouter


def evaluate(checkpoint: str, data_path: str, output_path: str):
    """Evaluate a score matrix CSV: prompt_id,prompt,<one numeric column per model ID>.

    Each row is one scored prompt. Confidence intervals resample by prompt_id (cluster bootstrap),
    so repeated rows for the same prompt are not treated as independent evidence.
    """
    # weights_only=True: checkpoints contain only tensors and plain Python containers.
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    frame = pd.read_csv(data_path)
    if not {"prompt_id", "prompt"} <= set(frame.columns):
        raise ValueError("score matrix needs prompt_id and prompt columns")
    model_ids = ckpt["model_ids"]
    missing = set(model_ids) - set(frame.columns)
    if missing:
        raise ValueError(f"score matrix missing model columns: {sorted(missing)}")
    scores = frame[list(model_ids)].astype(float).to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError("score matrix must contain finite numeric scores")
    enc_cfg = ckpt["config"]["encoder"]
    encoder = HFTextEncoder(
        ckpt["encoder_name"],
        max_length=enc_cfg["max_length"],
        revision=ckpt.get("encoder_revision"),
    )
    embeddings = encoder.encode(
        frame.prompt.astype(str).tolist(),
        batch_size=enc_cfg["batch_size"],
        normalize=enc_cfg["normalize_embeddings"],
    )
    model_cfg = ckpt["config"]["model"]
    router = PairwiseRouter(
        len(model_ids),
        ckpt["text_dim"],
        model_cfg["model_embedding_dim"],
        model_cfg["hidden_dim"],
        model_cfg["dropout"],
    )
    router.load_state_dict(ckpt["state_dict"])
    router.eval()
    with torch.no_grad():
        ids = torch.arange(len(model_ids)).repeat(len(frame), 1)
        utilities = router.score(embeddings, ids)
    predicted = utilities.argmax(1).numpy()
    oracle = scores.argmax(1)
    costs = {c["id"]: c["cost_per_1k_tokens"] for c in ckpt["config"]["routing"]["candidates"]}
    cost_vec = np.array([costs[k] for k in model_ids])
    cheapest = int(cost_vec.argmin())
    global_best = int(scores.mean(0).argmax())
    rng = np.random.default_rng(42)
    random_choices = rng.integers(0, len(model_ids), len(frame))
    groups = frame["prompt_id"].astype(str).to_numpy()

    def summarize(choice):
        chosen = scores[np.arange(len(frame)), choice]
        mean, low, high = bootstrap_mean_ci(chosen, groups=groups)
        return {
            "mean_quality": mean,
            "quality_95ci": [low, high],
            "oracle_regret": float(np.mean(scores.max(1) - chosen)),
            "estimated_cost_per_1k_tokens": float(cost_vec[choice].mean()),
            "oracle_match_rate": float(np.mean(choice == oracle)),
        }

    result = {
        "n_prompts": int(frame["prompt_id"].nunique()),
        "n_rows": len(frame),
        "models": list(model_ids),
        "bootstrap": {"resampling_unit": "prompt_id", "samples": 2000, "confidence": 0.95},
        "baselines": {
            "random": summarize(random_choices),
            "cheapest": summarize(np.full(len(frame), cheapest)),
            "best_global": summarize(np.full(len(frame), global_best)),
            "learned": summarize(predicted),
            "oracle": summarize(oracle),
        },
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(result, indent=2))
    return result
