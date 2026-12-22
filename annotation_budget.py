"""Allocate the same number of human votes across more photos or larger panels."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ablation import SEEDS, cached_data, features, fit
from benchmark import write_csv
from review import disputed, order, split

VOTES = 10_000
PANEL_SIZES = (5, 10, 20, 40)
DRAWS = 10
REVIEWS = (80, 400, 800)


def shuffle_votes(counts, n, rng):
    """Draw individual votes without replacement within each image, using counts only."""
    totals = counts.sum(axis=1)
    if n < 1 or np.any(counts < 0) or totals.min() < n:
        raise ValueError("Each image needs at least n valid votes")
    # Pad the shorter rows with a sentinel class. They can never be sampled.
    k = counts.shape[1]
    padded = np.column_stack((counts, totals.max() - totals))
    classes = np.tile(np.arange(k + 1), len(counts))
    slots = np.repeat(classes, padded.ravel()).reshape(len(counts), -1)
    keys = rng.random(slots.shape)
    keys[slots == k] = np.inf
    return np.take_along_axis(slots, np.argsort(keys, axis=1)[:, :n], axis=1)


def tally(ballots, classes):
    offsets = classes * np.arange(len(ballots))[:, None]
    counts = np.bincount((ballots + offsets).ravel(), minlength=classes * len(ballots))
    return counts.reshape(len(ballots), classes)


def pair_disagreement(counts):
    """Fraction of distinct vote pairs which name different classes."""
    n = counts.sum(axis=1)
    if np.any(n < 2) or np.any(counts < 0):
        raise ValueError("Need at least two valid votes per photo")
    return 1 - (counts * (counts - 1)).sum(axis=1) / (n * (n - 1))


def soft_scores(x, target, candidates):
    """Fit fractional logistic loss. The two weights for each example sum to one."""
    scale = StandardScaler().fit(x)
    scaled = scale.transform(x)
    model = LogisticRegression(max_iter=1000)
    model.fit(np.vstack([scaled, scaled]), np.repeat([0, 1], len(x)),
              sample_weight=np.r_[1 - target, target])
    return model.predict_proba(scale.transform(candidates))[:, 1]


def rank(x, counts, candidates):
    binary = disputed(counts)
    hard = fit(x, binary).predict_proba(candidates)[:, 1]
    soft = soft_scores(x, pair_disagreement(counts), candidates)
    return {"threshold": hard, "pair": soft}


def panel_check(pool_votes, draws=30):
    """Compare two disjoint panels per photo. No classifier involved."""
    for draw in range(draws):
        rng = np.random.default_rng([42, draw, 1])
        ballots = shuffle_votes(pool_votes, 40, rng)
        for size in (5, 10, 20):
            first = disputed(tally(ballots[:, :size], pool_votes.shape[1]))
            second = disputed(tally(ballots[:, 20:20+size], pool_votes.shape[1]))
            both = int((first & second).sum())
            either = int((first | second).sum())
            yield dict(draw=draw, votes_each=size, images=len(pool_votes),
                       first=int(first.sum()), second=int(second.sum()), both=both,
                       either=either, flips=int(np.count_nonzero(first != second)),
                       jaccard=both / either if either else 1.0)


def training_panels(counts, labels, rng):
    """Nested class-balanced image subsets, with a fixed total vote budget."""
    groups = [rng.permutation(np.flatnonzero(labels == c)) for c in np.unique(labels)]
    indices = np.stack(groups, axis=1).ravel()
    ballots = shuffle_votes(counts, max(PANEL_SIZES), rng)
    for size in PANEL_SIZES:
        ids = np.sort(indices[:VOTES // size])
        if size * len(ids) != VOTES:
            raise ValueError("Vote budget cannot be matched")
        yield ids, tally(ballots[ids, :size], counts.shape[1]), size


def experiment(probs, votes, labels):
    inputs = features(probs)["Full"]
    for seed in SEEDS:
        train, pool = split(labels, seed)
        y = disputed(votes[pool])
        x, candidates = inputs[train], inputs[pool]

        def result(score, method, draw, size, n_images, n_votes):
            hits = y[order(score)].cumsum()
            return dict(seed=seed, draw=draw, method=method, panel=size,
                        train_images=n_images, train_votes=n_votes, disputed=int(y.sum()),
                        **{f"found_{k}": int(hits[k - 1]) for k in REVIEWS})

        yield result(1 - probs[pool, 0].max(axis=1), "low_confidence", -1, 0, 0, 0)
        for method, score in rank(x, votes[train], candidates).items():
            yield result(score, method, -1, "full", len(train), int(votes[train].sum()))

        for draw in range(DRAWS):
            rng = np.random.default_rng([seed, draw, 0])
            for ids, sample, size in training_panels(votes[train], labels[train], rng):
                for method, score in rank(x[ids], sample, candidates).items():
                    yield result(score, method, draw, size, len(ids), int(sample.sum()))


def run(cache, out):
    probs, votes, labels = cached_data(cache)
    rows = list(experiment(probs, votes, labels))
    _, pool = split(labels)
    panels = list(panel_check(votes[pool]))
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "annotation_budget.csv", rows)
    write_csv(out / "panels.csv", panels)
    for size in (5, 10, 20):
        rows_at_size = [r for r in panels if r["votes_each"] == size]
        print(f"Panels of {size}: {np.mean([r['jaccard'] for r in rows_at_size]):.1%} overlap")
    for size in (0, *PANEL_SIZES, "full"):
        for method in ("low_confidence", "threshold", "pair"):
            group = [r for r in rows if r["panel"] == size and r["method"] == method]
            if group:
                print(f"{method:14s} {size!s:>4s}  ",
                      [round(float(np.mean([r[f'found_{k}'] for r in group])), 2) for k in REVIEWS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("report"))
    args = parser.parse_args()
    run(args.cache, args.output)
