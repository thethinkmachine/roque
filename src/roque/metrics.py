import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score


def classification_metrics(y_true, probability) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probability, dtype=float), 1e-7, 1 - 1e-7)
    pred = (p >= 0.5).astype(int)
    result = {
        "accuracy": float(accuracy_score(y, pred)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
    }
    result["roc_auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
    return result


def bootstrap_mean_ci(
    values, groups=None, confidence: float = 0.95, samples: int = 2000, seed: int = 42
):
    """Bootstrap CI for the mean of `values`.

    When `groups` (e.g. prompt IDs) is given, whole groups are resampled with replacement
    (cluster bootstrap), so repeated rows for one prompt do not look like independent evidence.
    Without `groups`, each row is its own cluster (ordinary row bootstrap).
    """
    arr = np.asarray(values, dtype=float)
    if not len(arr):
        return float("nan"), float("nan"), float("nan")
    if groups is None:
        groups = np.arange(len(arr))
    groups = np.asarray(groups)
    if len(groups) != len(arr):
        raise ValueError("groups must have the same length as values")
    _, inverse = np.unique(groups, return_inverse=True)
    cluster_sums = np.bincount(inverse, weights=arr)
    cluster_sizes = np.bincount(inverse).astype(float)
    k = len(cluster_sums)
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    for i in range(samples):
        draw = rng.integers(0, k, size=k)
        means[i] = cluster_sums[draw].sum() / cluster_sizes[draw].sum()
    alpha = (1 - confidence) / 2
    return float(arr.mean()), float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def threshold_for_share(margins, target_share: float) -> float:
    values = np.asarray(margins, dtype=float)
    if not 0 <= target_share <= 1:
        raise ValueError("target_share must be between 0 and 1")
    if target_share == 0:
        return float("inf")
    if target_share == 1:
        return float("-inf")
    return float(np.quantile(values, 1 - target_share))
