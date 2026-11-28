# Data contract

## Pairwise training data

JSONL or CSV with columns:

- `prompt_id`: stable group key; all observations for one underlying prompt share it.
- `prompt`: exact prompt text used for the evaluated model responses.
- `model_a`, `model_b`: candidate IDs matching `routing.candidates` in config.
- `winner`: `a` or `b`, determined by a documented judge/human protocol.

One row is one comparison. Ties are not accepted by the starter loader: decide a tie policy (exclude, soft target, or dedicated tie class) before training. Avoid duplicated comparisons and judge leakage. Store response IDs, judge/model version, rubric, decoding settings and collection timestamps in your upstream provenance even if the minimal loader ignores them.

## Score-matrix evaluation data

CSV columns: `prompt_id`, `prompt`, and one numeric score column named exactly for each model ID in the checkpoint. Scores must share a common direction and scale. The current evaluator uses the same row's score argmax as its oracle and compares learned, random, cheapest and best-global choices. The oracle is an upper bound, not an achievable policy. Confidence intervals resample by `prompt_id` (cluster bootstrap), so multiple rows sharing a `prompt_id` count as one sampling unit.

## Splitting

The training pipeline splits by `prompt_id`, not by row, to avoid pairwise comparisons for one prompt leaking across partitions. Threshold calibration uses validation predictions. The test set is used only for the final reported test metrics. For a stronger paper, use a fixed external test set and repeat seeds.
