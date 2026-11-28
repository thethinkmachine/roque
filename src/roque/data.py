import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

REQUIRED_PAIR_FIELDS = {"prompt_id", "prompt", "model_a", "model_b", "winner"}


def load_pairwise(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        frame = pd.DataFrame(rows)
    elif path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError("pairwise data must be .jsonl or .csv")
    missing = REQUIRED_PAIR_FIELDS - set(frame.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    frame = frame.dropna(subset=list(REQUIRED_PAIR_FIELDS)).copy()
    frame["winner"] = frame["winner"].astype(str).str.lower()
    invalid = ~frame["winner"].isin(["a", "b"])
    if invalid.any():
        raise ValueError("winner must be 'a' or 'b'; resolve or exclude ties explicitly")
    if (frame["model_a"] == frame["model_b"]).any():
        raise ValueError("model_a and model_b must differ")
    return frame.reset_index(drop=True)


def grouped_split(frame: pd.DataFrame, validation_fraction: float, test_fraction: float, seed: int):
    groups = frame["prompt_id"].astype(str)
    if groups.nunique() < 5:
        raise ValueError("at least five unique prompt_id groups are required for grouped splitting")
    first = GroupShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
    train_val_idx, test_idx = next(first.split(frame, groups=groups))
    train_val = frame.iloc[train_val_idx].reset_index(drop=True)
    test = frame.iloc[test_idx].reset_index(drop=True)
    relative_val = validation_fraction / (1 - test_fraction)
    second = GroupShuffleSplit(n_splits=1, test_size=relative_val, random_state=seed + 1)
    train_idx, val_idx = next(second.split(train_val, groups=train_val["prompt_id"].astype(str)))
    return (
        train_val.iloc[train_idx].reset_index(drop=True),
        train_val.iloc[val_idx].reset_index(drop=True),
        test,
    )
