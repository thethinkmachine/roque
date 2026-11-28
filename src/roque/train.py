import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import AppConfig
from .data import grouped_split, load_pairwise
from .encoder import HFTextEncoder
from .metrics import classification_metrics, threshold_for_share
from .model import PairwiseRouter


def _seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(config: AppConfig, data_path: str, output_dir: str):
    _seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frame = load_pairwise(data_path)
    train_df, val_df, test_df = grouped_split(
        frame, config.training.validation_fraction, config.training.test_fraction, config.seed
    )
    model_ids = {candidate.id: i for i, candidate in enumerate(config.routing.candidates)}
    unknown = (set(frame.model_a) | set(frame.model_b)) - set(model_ids)
    if unknown:
        raise ValueError(f"data contains models absent from config: {sorted(unknown)}")
    encoder = HFTextEncoder(
        config.encoder.model_name,
        config.encoder.max_length,
        str(device),
        revision=config.encoder.revision,
    )
    cache = {
        p: e
        for p, e in zip(
            frame.prompt,
            encoder.encode(
                frame.prompt.tolist(),
                config.encoder.batch_size,
                config.encoder.normalize_embeddings,
            ),
            strict=True,
        )
    }

    def tensors(part):
        x = torch.stack([cache[p] for p in part.prompt]).to(device)
        a = torch.tensor([model_ids[x] for x in part.model_a], dtype=torch.long, device=device)
        b = torch.tensor([model_ids[x] for x in part.model_b], dtype=torch.long, device=device)
        y = torch.tensor(
            (part.winner == "a").astype(float).to_numpy(), dtype=torch.float32, device=device
        )
        return TensorDataset(x, a, b, y)

    train_ds, val_ds, test_ds = tensors(train_df), tensors(val_df), tensors(test_df)
    loader = DataLoader(train_ds, batch_size=config.training.batch_size, shuffle=True)
    router = PairwiseRouter(
        len(model_ids),
        encoder.dimension,
        config.model.model_embedding_dim,
        config.model.hidden_dim,
        config.model.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        router.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best_loss, best_state, stale = float("inf"), None, 0
    history = []
    for epoch in range(config.training.epochs):
        router.train()
        train_losses = []
        for x, a, b, y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(router(x, a, b), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())
        router.eval()
        with torch.no_grad():
            vx, va, vb, vy = [t for t in val_ds.tensors]
            val_logits = router(vx, va, vb)
            val_loss = loss_fn(val_logits, vy).item()
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(train_losses)),
                "validation_loss": val_loss,
            }
        )
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in router.state_dict().items()}
        else:
            stale += 1
            if stale >= config.training.patience:
                break
    if best_state is None:
        raise RuntimeError("training did not produce a checkpoint")
    router.load_state_dict(best_state)
    router.eval()
    with torch.no_grad():
        vx, va, vb, vy = [t for t in val_ds.tensors]
        val_prob = torch.sigmoid(router(vx, va, vb)).cpu().numpy()
        tx, ta, tb, ty = [t for t in test_ds.tensors]
        test_prob = torch.sigmoid(router(tx, ta, tb)).cpu().numpy()
    threshold = threshold_for_share(val_prob, config.training.threshold_target_share)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": router.state_dict(),
            "model_ids": model_ids,
            "text_dim": encoder.dimension,
            "config": config.model_dump(),
            "encoder_name": config.encoder.model_name,
            "encoder_revision": config.encoder.revision,
            "threshold": threshold,
        },
        out / "best.pt",
    )
    report = {
        "history": history,
        "validation": classification_metrics(vy.cpu().numpy(), val_prob),
        "test": classification_metrics(ty.cpu().numpy(), test_prob),
        "validation_calibrated_threshold": threshold,
        "test_positive_share_at_threshold": float((test_prob >= threshold).mean()),
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=True))
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "seed": config.seed,
                "rows": len(frame),
                "unique_prompts": int(frame.prompt_id.nunique()),
                "model_ids": model_ids,
                "encoder": config.encoder.model_name,
                "encoder_revision": config.encoder.revision,
            },
            indent=2,
        )
    )
    try:
        import mlflow

        if mlflow.active_run() is None:
            with mlflow.start_run(run_name=out.name):
                mlflow.log_params(
                    {
                        "encoder": config.encoder.model_name,
                        "seed": config.seed,
                        "epochs_requested": config.training.epochs,
                    }
                )
                mlflow.log_metrics(
                    {f"test_{k}": v for k, v in report["test"].items() if np.isfinite(v)}
                )
                mlflow.log_artifacts(str(out))
    except Exception as exc:
        (out / "mlflow_note.txt").write_text(f"MLflow logging skipped: {exc}\n")
    return report
