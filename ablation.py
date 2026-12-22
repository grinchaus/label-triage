"""Compare TTA policies at equal review budgets using the benchmark's local cache."""

import argparse
import hashlib
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark import write_csv
from review import LEARNED, disputed, entropy, order, rankers, recall_difference, split
from sources import COUNTS, verify


VIEWS = (1, 2, 6)
BUDGETS = (80, 400, 800, 1600)
SEEDS = range(42, 52)
FAMILIES = ("Confidence", "Scalar", "Shape", "Matched", "Full")
CASCADE = "Cascade"
# SHA-256 of the uint8 labels in the original binary test-batch order.
LABEL_DIGEST = "cec8a24a1e92aa2ecaa0bbd3dbfa86bf6cd8759fbd209a832824c8cf0afca9d5"


def cached_data(cache):
    """Read only local arrays. Check the image order before looking up votes."""
    counts = cache / COUNTS[0].rsplit("/", 1)[-1]
    verify(counts, COUNTS[1])
    votes = np.load(counts, allow_pickle=False)
    labels = np.load(cache / "reference_labels.npy", allow_pickle=False)
    probs = np.load(cache / "reference_probs.npy", allow_pickle=False)
    if labels.shape != (10_000,) or hashlib.sha256(labels.tobytes()).hexdigest() != LABEL_DIGEST:
        raise ValueError("Unexpected CIFAR-10 test labels or order")
    if (probs.shape != (10_000, 6, 10) or not np.isfinite(probs).all()
            or np.any(probs < 0) or not np.allclose(probs.sum(axis=2), 1)):
        raise ValueError("Expected 10,000 images with six class distributions each")
    if abs((probs[:, 0].argmax(axis=1) == labels).mean() - 0.926) > 0.001:
        raise ValueError("Unexpected original-view accuracy, check predictions and image order")
    return probs, votes, labels


def features(p):
    """Nested feature sets. Every column uses only the supplied views of one photo."""
    mean = p.mean(axis=1)
    confidence = p.max(axis=2)
    scalar = 1 - confidence.mean(axis=1)
    uncertainty = entropy(mean)
    top = np.sort(mean, axis=1)[:, -2:]
    margin = top[:, 1] - top[:, 0]
    predicted = np.eye(mean.shape[1])[mean.argmax(axis=1)]
    shape = np.column_stack([scalar, uncertainty, margin])
    matched = np.column_stack([shape, predicted])

    # With one view JS and std vanish, and a second copy of entropy would
    # change the effect of L2 regularization. Fit the matched model only once.
    full = matched
    if p.shape[1] > 1:
        # Keep review.rankers' exact column order and confidence sign.
        full = np.column_stack([
            entropy(p[:, 0]), uncertainty, uncertainty - entropy(p).mean(axis=1),
            confidence.mean(axis=1), confidence.std(axis=1), margin, predicted,
        ])
    return {"Scalar": scalar[:, None], "Shape": shape, "Matched": matched, "Full": full}


def fit(x, target):
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x, target)


def cascade(first_pass, rescore):
    """Spend five extra views only on the first fifth of the one-view queue."""
    queue = order(first_pass)
    k = len(queue) // 5
    # Restore ID order so ties on the second pass follow the same rule as elsewhere.
    chosen = np.sort(queue[:k])
    reranked = chosen[order(rescore(chosen))]
    priority = np.empty(len(queue), dtype=int)
    priority[np.r_[reranked, queue[k:]]] = np.arange(len(queue), 0, -1)
    return priority


def policies(train, train_target, pool):
    """No human annotations from the pool are available to the policy."""
    scores = {}
    for views in VIEWS:
        train_x = features(train[:, :views])
        pool_x = features(pool[:, :views])
        scores["Confidence", views] = pool_x["Scalar"][:, 0]
        for name in FAMILIES[1:]:
            if name == "Full" and views == 1:
                scores[name, views] = scores["Matched", views]
                continue
            model = fit(train_x[name], train_target)
            scores[name, views] = model.predict_proba(pool_x[name])[:, 1]
            if name == "Full" and views == 6:
                full_model = model

    def rescore(indices):
        return full_model.predict_proba(features(pool[indices])["Full"])[:, 1]

    scores[CASCADE, 0] = cascade(scores["Matched", 1], rescore)
    reference = rankers(train, train_target, pool)
    for key, name in [(("Confidence", 1), "Low confidence"), (("Full", 6), LEARNED)]:
        np.testing.assert_allclose(scores[key], reference[name], rtol=1e-10, atol=1e-12)
        np.testing.assert_array_equal(order(scores[key]), order(reference[name]))
    return scores


def metrics(seed, scores, target, train_size):
    """Training and pool cost count image-view pairs, irrespective of batching."""
    n = len(target)
    rows = []
    for (name, views), score in scores.items():
        training = views * train_size if name != "Confidence" else 0
        inference = views * n
        if name == CASCADE:
            training, inference = 6 * train_size, n + 5 * (n // 5)
        found = target[order(score)].cumsum()
        rows.append(dict(
            seed=seed, method=name, views=views or "1+5", train_predictions=training,
            pool_predictions=inference, disputed=int(target.sum()),
            **{f"found_{k}": int(found[k - 1]) for k in BUDGETS},
        ))
    return rows


def compare(left, right, target, k):
    """Count what enters and leaves the queue when moving from left to right."""
    before, after = order(left)[:k], order(right)[:k]
    entered = np.setdiff1d(after, before)
    left_out = np.setdiff1d(before, after)
    gained, lost = int(target[entered].sum()), int(target[left_out].sum())
    low, high = recall_difference(right, left, target, k)
    return dict(
        replaced=len(entered), gained=gained, lost=lost, net=gained - lost,
        recall_delta_pp=round(100 * (gained - lost) / int(target.sum()), 3),
        ci95_low_pp=round(float(100 * low), 3), ci95_high_pp=round(float(100 * high), 3),
    )


def comparisons(scores, target):
    contrasts = [
        (("Confidence", 1), ("Matched", 1)),
        (("Matched", 1), ("Matched", 2)),
        (("Matched", 1), ("Matched", 6)),
        (("Matched", 6), ("Full", 6)),
        (("Full", 1), ("Full", 6)),
        (("Full", 2), ("Full", 6)),
        (("Full", 2), (CASCADE, 0)),
        (("Full", 6), (CASCADE, 0)),
    ]
    for before, after in contrasts:
        yield dict(
            before=f"{before[0]} {before[1]}",
            after=CASCADE if after[0] == CASCADE else f"{after[0]} {after[1]}",
            reviews=400, **compare(scores[before], scores[after], target, 400),
        )


def experiment(probs, votes, labels):
    rows = []
    for seed in SEEDS:
        train, pool = split(labels, seed)
        scores = policies(probs[train], disputed(votes[train]), probs[pool])
        target = disputed(votes[pool])
        rows.extend(metrics(seed, scores, target, len(train)))
        if seed == 42:
            paired = list(comparisons(scores, target))
    return rows, paired


def chart(path, rows):
    """Show the ten outcomes rather than treating overlapping splits as independent."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, gray = "#182841", "#516680"
    blue, green, orange = "#4565ab", "#00796b", "#bb5a15"
    policies_shown = [
        ("Confidence", 1, "Low confidence", gray),
        ("Matched", 1, "Matched · 1 view", blue),
        ("Matched", 2, "Matched · 2 views", blue),
        ("Matched", 6, "Matched · 6 views", blue),
        ("Full", 2, "Full · 2 views", green),
        ("Full", 6, "Full · 6 views", green),
        (CASCADE, "1+5", "Cascade · 1 + 5", orange),
    ]
    fig = plt.figure(figsize=(10.5, 5.5))
    ax = fig.add_axes([.39, .17, .40, .56])
    fig.text(.045, .90, "What do extra views buy at 400 reviews?",
             fontsize=20, weight="bold", color=ink)
    fig.text(.045, .83, "8,000 photos per pool    /    Each dot shows one split. "
             "The dark dot marks seed 42.", fontsize=11, color=gray)
    for x, name, align in [(.045, "Queue", "left"), (.33, "Pool predictions", "right"),
                           (.59, "Disputed photos found", "center"),
                           (.86, "Seed 42", "center"), (.95, "Mean", "center")]:
        fig.text(x, .755, name, ha=align, color=ink, fontsize=10, weight="bold")
    ax.set_ylim(len(policies_shown) - .5, -.5)
    ax.set_xticks(np.arange(65, 96, 5))
    ax.set_xlim(64, 96)
    ax.set_yticks([])
    ax.grid(axis="x", color="#e2e8ef")
    ax.tick_params(colors=gray, length=0, pad=5)
    ax.spines[:].set_visible(False)
    for i, (method, count, label, color) in enumerate(policies_shown):
        subset = [r for r in rows if r["method"] == method and r["views"] == count]
        hits = np.array([r["found_400"] for r in subset])
        first = next(r for r in subset if r["seed"] == 42)
        # Stack equal counts so all ten observations remain visible.
        y = np.full(len(hits), i, dtype=float)
        for value in np.unique(hits):
            mask = hits == value
            n = mask.sum()
            y[mask] += (np.arange(n) - (n - 1) / 2) * .24
        ax.plot([hits.min(), hits.max()], [i, i], color=color, alpha=.23, lw=2)
        main = [j for j, r in enumerate(subset) if r["seed"] == 42]
        ax.scatter(hits, y, s=35, c=color, alpha=.34, edgecolors="none", zorder=3)
        ax.scatter(hits[main], y[main], s=52, c=color, edgecolors="white", zorder=4)
        center = .73 - .56 * (i + .5) / len(policies_shown)
        for x, text, align in [(.045, label, "left"), (.33, f"{first['pool_predictions']:,}", "right"),
                               (.86, first["found_400"], "center"), (.95, f"{hits.mean():.1f}", "center")]:
            fig.text(x, center, text, fontsize=11, color=color if x == .045 else ink,
                     weight="bold" if x == .95 else "normal", va="center", ha=align)
    fig.text(.045, .045, "The cascade spends five extra predictions on 1,600 photos. "
             "Costs exclude training. Splits overlap.", fontsize=10, color=gray)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(cache, output):
    os.environ.setdefault("MPLCONFIGDIR", str(cache.resolve() / "matplotlib"))
    rows, paired = experiment(*cached_data(cache))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "ablation.csv", rows)
    write_csv(output / "turnover.csv", paired)
    chart(output / "ablation.png", rows)
    for row in rows:
        if row["seed"] == 42:
            print(f"{row['method']:12s} views={row['views']!s:<3}"
                  f"  {row['pool_predictions']:>6,} predictions  {row['found_400']} found in 400")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("report"))
    args = parser.parse_args()
    try:
        run(args.cache, args.output)
    except (OSError, ValueError) as error:
        parser.error(f"{error}. Run python benchmark.py to rebuild the local cache.")
