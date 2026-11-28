import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .encoder import HFTextEncoder
from .model import PairwiseRouter


class RouteRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=50000)
    candidate_models: list[str] | None = Field(
        default=None, description="Subset of trained model IDs; omit to rank all of them."
    )
    max_cost_per_1k_tokens: float | None = Field(
        default=None, ge=0, description="Drop candidates whose catalog cost exceeds this value."
    )
    cost_weight: float = Field(
        default=0.0,
        ge=0,
        description="Adjusted score = utility - cost_weight * cost_per_1k_tokens. "
        "0 ranks by quality only. Utility is on the pairwise logit scale.",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    checkpoint_path = Path(os.environ.get("ROQUE_CHECKPOINT", "artifacts/best.pt"))
    app.state.encoder = app.state.router = app.state.ckpt = None
    app.state.costs = {}
    if checkpoint_path.exists():
        # weights_only=True: refuse to unpickle arbitrary objects from the checkpoint file.
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        enc_cfg = ckpt["config"]["encoder"]
        encoder = HFTextEncoder(
            ckpt["encoder_name"],
            max_length=enc_cfg["max_length"],
            revision=ckpt.get("encoder_revision"),
        )
        model_cfg = ckpt["config"]["model"]
        router = PairwiseRouter(
            len(ckpt["model_ids"]),
            ckpt["text_dim"],
            model_cfg["model_embedding_dim"],
            model_cfg["hidden_dim"],
            model_cfg["dropout"],
        )
        router.load_state_dict(ckpt["state_dict"])
        router.eval()
        app.state.encoder, app.state.router, app.state.ckpt = encoder, router, ckpt
        app.state.costs = {
            c["id"]: float(c["cost_per_1k_tokens"]) for c in ckpt["config"]["routing"]["candidates"]
        }
    yield


app = FastAPI(title="ROQUE Router", version="2.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    """Liveness: the process is up. Reports whether a checkpoint is loaded."""
    ckpt = app.state.ckpt
    return {
        "status": "ok",
        "model_loaded": app.state.router is not None,
        "calibrated_threshold": ckpt["threshold"] if ckpt else None,
    }


@app.get("/ready")
def ready():
    """Readiness: 200 only when a checkpoint is loaded and the router can serve /route."""
    if app.state.router is None:
        raise HTTPException(
            status_code=503, detail="router checkpoint not loaded; set ROQUE_CHECKPOINT"
        )
    return {"status": "ready"}


@app.post("/route")
def route(request: RouteRequest):
    if app.state.router is None:
        raise HTTPException(
            status_code=503, detail="router checkpoint not loaded; set ROQUE_CHECKPOINT"
        )
    known = app.state.ckpt["model_ids"]
    costs = app.state.costs
    if request.candidate_models is None:
        candidates = list(known)
    else:
        candidates = request.candidate_models
        if not candidates:
            raise HTTPException(status_code=400, detail="candidate_models cannot be empty")
        if len(set(candidates)) != len(candidates):
            raise HTTPException(status_code=400, detail="candidate_models contains duplicates")
        unknown = set(candidates) - set(known)
        if unknown:
            raise HTTPException(
                status_code=400, detail=f"unknown candidate models: {sorted(unknown)}"
            )
    if request.max_cost_per_1k_tokens is not None:
        candidates = [c for c in candidates if costs[c] <= request.max_cost_per_1k_tokens]
        if not candidates:
            raise HTTPException(
                status_code=422, detail="no candidate models within max_cost_per_1k_tokens"
            )

    embedding = app.state.encoder.encode(
        [request.prompt], normalize=app.state.ckpt["config"]["encoder"]["normalize_embeddings"]
    )
    indices = torch.tensor([[known[x] for x in candidates]], dtype=torch.long)
    cost_vec = torch.tensor([costs[c] for c in candidates], dtype=torch.float32)
    with torch.inference_mode():
        utilities = app.state.router.score(embedding, indices).squeeze(0)
        adjusted = utilities - request.cost_weight * cost_vec
        order = torch.argsort(adjusted, descending=True).tolist()
    return {
        "selected_model": candidates[order[0]],
        "ranking": [
            {
                "model": candidates[i],
                "utility": float(utilities[i]),
                "cost_per_1k_tokens": costs[candidates[i]],
                "score": float(adjusted[i]),
            }
            for i in order
        ],
    }
