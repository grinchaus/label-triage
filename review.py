"""Rank images without using any human votes from the evaluation pool."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


BUDGETS = (1, 5, 10, 20)
LEARNED = "Logistic ranker"
MULTIVIEW = "Six-view entropy"
SINGLE = "Single-view entropy"
RANDOM = "Random expectation"


def disputed(votes, *, threshold=80):
    """Compare vote shares to an integer percentage without floating point rounding."""
    if type(threshold) is not int or not 1 <= threshold <= 100:
        raise ValueError("Expected a percentage between 1 and 100")
    if np.any(votes < 0) or np.any(votes.sum(axis=1) == 0):
        raise ValueError("Each image requires a nonempty vote distribution")
    return 100 * votes.max(axis=1) < threshold * votes.sum(axis=1)


def split(labels, seed=42):
    train, test = train_test_split(
        np.arange(len(labels)), train_size=0.2, random_state=seed, stratify=labels
    )
    return np.sort(train), np.sort(test)


def entropy(p):
    return -(p * np.log(p.clip(min=1e-30))).sum(axis=-1)


def rankers(train_probs, train_targets, pool_probs):
    """Only train_targets may contain human labels. All other inputs are predictions."""
    def describe(p):
        mean = p.mean(axis=1)
        uncertainty = entropy(mean)
        spread = uncertainty - entropy(p).mean(axis=1)  # Jensen–Shannon divergence
        confidence = p.max(axis=2)
        top = np.sort(mean, axis=1)[:, -2:]
        predicted_class = np.eye(mean.shape[1])[mean.argmax(axis=1)]
        features = np.column_stack([
            entropy(p[:, 0]), uncertainty, spread, confidence.mean(axis=1),
            confidence.std(axis=1), top[:, 1] - top[:, 0], predicted_class,
        ])
        return features, spread, uncertainty

    train_x, _, _ = describe(train_probs)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train_x, train_targets)
    pool_x, spread, uncertainty = describe(pool_probs)
    return {
        "Low confidence": 1 - pool_probs[:, 0].max(axis=1),
        SINGLE: entropy(pool_probs[:, 0]),
        "View disagreement": spread,
        MULTIVIEW: uncertainty,
        LEARNED: model.predict_proba(pool_x)[:, 1],
    }


def order(score):
    # The pool is sorted by image ID, so ties always favor the lower ID.
    return np.argsort(-score, kind="stable")


def evaluate(scores, targets):
    """Return one row per queue and budget. Random hits are an exact expectation."""
    n = len(targets)
    positives = int(targets.sum())
    rows = []
    for name in [*scores, RANDOM]:
        if name != RANDOM:
            cumulative = np.cumsum(targets[order(scores[name])])
            ap = round(float(average_precision_score(targets, scores[name])), 6)
        for percent in BUDGETS:
            k = n * percent // 100
            expected = k * positives / n
            hits = expected if name == RANDOM else int(cumulative[k - 1])
            rows.append(dict(
                method=name, budget_pct=percent, reviews=k, found=hits,
                recall=round(hits / positives, 6), precision=round(hits / k, 6),
                lift=round(hits / expected, 6), ap="" if name == RANDOM else ap,
            ))
    return rows


def recall_difference(left, right, targets, k, repeats=2000):
    """Paired bootstrap over the pool. Re-rank both queues in the same resample."""
    queues = np.stack([order(left), order(right)])
    ranked_targets = targets[queues]
    n = len(targets)
    rng = np.random.default_rng(77)
    draws = []
    for _ in range(repeats):
        count = np.bincount(rng.integers(n, size=n), minlength=n)
        positives = count[targets].sum()
        if not positives:
            continue
        weights = count[queues]
        before = np.cumsum(weights, axis=1) - weights
        selected = np.minimum(weights, np.maximum(k - before, 0))
        hits = (selected * ranked_targets).sum(axis=1)
        draws.append((hits[0] - hits[1]) / positives)
    return np.quantile(draws, (0.025, 0.975))
