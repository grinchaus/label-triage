"""Explore whether two complementary review lists help at a fixed human budget."""

import argparse
from pathlib import Path

import numpy as np

from ablation import BUDGETS, SEEDS, cached_data, compare, features, fit
from benchmark import write_csv
from review import disputed, order, split
from transfer import load_mobile


def fusion(left, right):
    """Combine ordinal positions without comparing probability scales."""
    if len(left) != len(right):
        raise ValueError("Both scores must describe the same pool")
    a, b = order(left), order(right)
    # Smaller position is better. A constant factor of two cannot change the order.
    consensus = -(np.argsort(a) + np.argsort(b))
    stream = np.column_stack((a, b)).ravel()
    # First occurrence gives each photo its priority and removes duplicates.
    _, first = np.unique(stream, return_index=True)
    return {"mean_rank": consensus, "alternate": -first}


def experiment(resnet, mobile, votes, labels):
    inputs = features(resnet)["Full"]
    other = features(mobile)["Full"]
    rows, audit = [], []
    for seed in SEEDS:
        train, pool = split(labels, seed)
        model = fit(inputs[train], disputed(votes[train]))
        left = model.predict_proba(inputs[pool])[:, 1]
        right = model.predict_proba(other[pool])[:, 1]
        both = fusion(left, right)
        truth = disputed(votes[pool])
        for method, score in {"resnet": left, "mobile": right, **both}.items():
            hits = truth[order(score)].cumsum()
            rows.append(dict(seed=seed, method=method, pool_predictions=len(pool) * (12 if method in both else 6),
                             **{f"found_{k}": int(hits[k - 1]) for k in BUDGETS}))
        if seed == 42:
            for name, single in (("resnet", left), ("mobile", right)):
                for method, score in both.items():
                    audit.append(dict(before=name, after=method, reviews=400,
                                      **compare(single, score, truth, 400)))
    return rows, audit


def run(cache, out):
    resnet, votes, labels = cached_data(cache)
    rows, audit = experiment(resnet, load_mobile(cache, labels), votes, labels)
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out / "fusion.csv", rows)
    write_csv(out / "fusion_pairs.csv", audit)
    for method in ("resnet", "mobile", "mean_rank", "alternate"):
        group = [r for r in rows if r["method"] == method]
        print(method, group[0], "means", [float(np.mean([r[f"found_{k}"] for r in group])) for k in BUDGETS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("report"))
    args = parser.parse_args()
    run(args.cache, args.output)
