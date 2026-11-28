import json

import pandas as pd
import pytest

from roque.data import grouped_split, load_pairwise

ROW = {"prompt_id": "p1", "prompt": "hello", "model_a": "a", "model_b": "b", "winner": "a"}


def test_load_pairwise(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps(ROW) + "\n")
    frame = load_pairwise(p)
    assert len(frame) == 1 and frame.iloc[0].winner == "a"


def test_ties_are_rejected(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps({**ROW, "winner": "tie"}) + "\n")
    with pytest.raises(ValueError, match="ties"):
        load_pairwise(p)


def test_missing_columns_are_rejected(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps({k: v for k, v in ROW.items() if k != "winner"}) + "\n")
    with pytest.raises(ValueError, match="winner"):
        load_pairwise(p)


def test_grouped_split_keeps_prompts_in_one_partition():
    rows = [{**ROW, "prompt_id": f"p{i % 12}", "prompt": f"q{i % 12}"} for i in range(48)]
    frame = pd.DataFrame(rows)
    train, val, test = grouped_split(frame, 0.2, 0.2, seed=42)
    sets = [set(train.prompt_id), set(val.prompt_id), set(test.prompt_id)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert len(train) + len(val) + len(test) == len(frame)


def test_grouped_split_needs_five_prompts():
    frame = pd.DataFrame([{**ROW, "prompt_id": f"p{i}"} for i in range(4)])
    with pytest.raises(ValueError, match="five"):
        grouped_split(frame, 0.15, 0.15, seed=1)
