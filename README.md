# ROQUE

**ROQUE: Routing Over Query-conditioned Utility Estimates.**

ROQUE is a research framework for query-conditioned LLM routing. Given a prompt and a set of candidate models, it predicts which model will answer best and ranks the candidates by predicted quality and, optionally, cost.

## How it works

1. A frozen Hugging Face encoder maps the prompt to a vector.
2. Each candidate model has a learned embedding.
3. A utility network scores each (prompt, model) pair.
4. The pairwise logit is `u(q,A) - u(q,B)`, so `P(A beats B | q) = sigmoid(u(q,A) - u(q,B))`. This is a prompt-conditioned Bradley-Terry model (Bradley and Terry, 1952). Swapping A and B negates the logit.
5. Binary cross-entropy trains the model on pairwise preference labels.

The encoder, utility head and routing policy are separate modules, so each can change without altering the data format.

## Quick start

Requires Python 3.11+. Install PyTorch for your platform first, then:

```bash
pip install -e '.[dev]'
roque validate --config configs/default.yaml
roque train --config configs/default.yaml --data path/to/pairwise.jsonl --output artifacts/run-001
roque evaluate --checkpoint artifacts/run-001/best.pt --data path/to/scores.csv --output artifacts/run-001/eval.json
roque serve --checkpoint artifacts/run-001/best.pt --port 8000
pytest
```

## Data

- **Training** (`roque train`): pairwise rows with `prompt_id, prompt, model_a, model_b, winner` (`a` or `b`), as `.jsonl` or `.csv`. Ties are rejected. Every model must appear in the config.
- **Evaluation** (`roque evaluate`): a score matrix CSV with `prompt_id, prompt` and one numeric column per model ID.

Splits are grouped by `prompt_id`, and evaluation confidence intervals resample prompts. Do not evaluate on training prompts. Details: [docs/data.md](docs/data.md).

## API

```bash
curl -X POST http://localhost:8000/route \
  -H 'content-type: application/json' \
  -d '{"prompt":"Explain vector databases","candidate_models":["provider/model-a","provider/model-b"]}'
```

Request fields:

- `prompt` (required)
- `candidate_models` (optional): a non-empty, duplicate-free subset of trained model IDs
- `max_cost_per_1k_tokens` (optional): drop candidates above this cost (422 if none remain)
- `cost_weight` (default `0`): rank by `utility - cost_weight * cost_per_1k_tokens`

The response contains `selected_model` and a `ranking` with each model's utility, cost and adjusted score.

Health: `GET /health` (liveness) and `GET /ready` (200 only when a checkpoint is loaded).

The service only ranks models. It does not call providers, proxy prompts, or handle auth, billing or safety filtering.

## Configuration

`configs/default.yaml` sets the encoder (`model_name`, optional `revision` to pin weights, `max_length`), model and training hyperparameters, and the routing candidates with `cost_per_1k_tokens`. Costs are user-supplied estimates, not live prices.

`configs/backbones.yaml` is a shortlist of encoders to benchmark (`roque backbones`). It is not a ranking.

## Benchmarking

Report at least: oracle, random, cheapest-model, best-global-model and learned routing; quality regret against the oracle; cost; routing share; calibration; and confidence intervals. Compare methods on the same prompts and candidate pool, and record model versions, prices and judge details in the experiment manifest. The protocol is in [docs/benchmark.md](docs/benchmark.md).

## Status and limitations

- Research software. The repository ships no benchmark results and no evaluation corpus.
- The router does not model latency. Measure it in benchmarks and production telemetry.
- The encoder is frozen; fine-tuning is planned.
- Only binary pairwise labels are supported.
- Results depend on the judge and dataset. Validate important claims with human or independent judge checks.

## Documentation

- [Architecture](docs/architecture.md)
- [Data contract](docs/data.md)
- [Benchmark protocol](docs/benchmark.md)
- [Deployment](docs/deployment.md)
- [Contributing](CONTRIBUTING.md)
