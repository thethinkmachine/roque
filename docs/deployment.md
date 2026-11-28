# Deployment

## 1. Put a checkpoint where the service expects it

`roque train` writes to the output directory you give it, for example `artifacts/experiment-001/best.pt`. The container and `roque serve` expect `artifacts/best.pt`, so copy the checkpoint you intend to ship:

```bash
cp artifacts/experiment-001/best.pt artifacts/best.pt
```

On Windows PowerShell: `Copy-Item artifacts\experiment-001\best.pt artifacts\best.pt`.

Pin the encoder revision in your config before training (`encoder.revision: <commit hash>`). The checkpoint records the revision and the service loads the same one.

## 2. Build and run

```bash
docker build -t roque .
docker run --rm -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" roque
```

The image installs CPU-only PyTorch by default. For GPU serving, pass `--build-arg TORCH_INDEX_URL=<pytorch index for your CUDA version>`.

The container's `HEALTHCHECK` polls `/ready`, so Docker marks the container unhealthy until a checkpoint is loaded.

## 3. Endpoints

| Path | Purpose |
| --- | --- |
| `GET /health` | Liveness. Returns 200 whenever the process is up, and reports `model_loaded` and the calibrated threshold. |
| `GET /ready` | Readiness. 200 only when the checkpoint is loaded; 503 otherwise. Use this for load-balancer and orchestrator readiness probes. |
| `POST /route` | Ranks candidate models. Accepts `candidate_models`, `max_cost_per_1k_tokens` and `cost_weight`. |

## 4. What the repository provides

- Checkpoint loading uses `torch.load(..., weights_only=True)`, so a checkpoint file cannot run arbitrary code when loaded.
- Prompts are limited to 50,000 characters, and candidate lists are validated (non-empty, no duplicates, known IDs only).
- Encoder revisions can be pinned, so training and serving load identical weights.
- Routing is quality-only by default. Set `cost_weight` or `max_cost_per_1k_tokens` per request to trade quality against catalog cost.
- The service does not log prompt text.

## 5. What the integrating application must provide

These are deliberately outside this repository, because they depend on your infrastructure and providers. Do not expose the service publicly until each is in place:

- TLS termination at a trusted ingress.
- Authentication and authorization on `POST /route`.
- Rate limiting and request-body size limits at the ingress.
- Provider adapters, credentials and retries. Store secrets in your secret manager, never in this repository or in YAML.
- Tracing, token and cost telemetry, and monitoring of model and encoder load.
- Prompt-logging policy. If you need logs, redact or get explicit approval first.
- A rollback procedure: keep the previous checkpoint and encoder revision available, and mount checkpoints read-only.
