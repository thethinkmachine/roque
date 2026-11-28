# Benchmark protocol

1. Freeze a prompt corpus and candidate model list. Record dataset version/hash, collection date, provider/model revision, region and pricing source.
2. Collect all candidate outputs under the same prompt and comparable decoding/token limits. Record latency, input/output tokens, errors and cost from provider telemetry.
3. Score outputs with a pre-registered rubric and judge. Blind model identities where possible; calibrate judge consistency against human ratings.
4. Split by prompt, not by comparison row. Tune thresholds/hyperparameters on validation only.
5. Compare random, cheapest, strongest-global, learned router and oracle. Report mean quality, quality regret, estimated/observed cost, routing shares and confidence intervals. Report pairwise accuracy, ROC-AUC and Brier score on the held-out test split for the pairwise model. Latency percentiles come from your own telemetry; the router does not measure them.
6. Bootstrap at the prompt level (not comparison-row level) when prompts are the independent sampling unit. Report multiple seeds and subgroup performance.
7. Publish raw aggregate metrics, scripts, configs and limitations. Never present synthetic fixture data as empirical results.

`roque evaluate` resamples by `prompt_id` (cluster bootstrap), so repeated rows for one prompt count as one sampling unit. The per-row bootstrap is only used when rows are already independent prompts.
