"""Run selective ResNet inference from raw images without a prediction cache."""

import argparse
import json
from pathlib import Path

import numpy as np

from ablation import BUDGETS, cascade, features, fit
from review import disputed, order, split
from sources import COUNTS, IMAGES, WEIGHTS, fetch, test_batch


def acquire(train_images, train_target, pool_images, predict):
    """Call the predictor only for the views needed by this policy."""
    training = predict(train_images, (0, 6))
    first = fit(features(training[:, :1])["Matched"], train_target)
    second = fit(features(training)["Full"], train_target)
    originals = predict(pool_images, (0, 1))
    first_scores = first.predict_proba(features(originals)["Matched"])[:, 1]
    costs = {"training": int(np.prod(training.shape[:2])),
             "pool_original": int(np.prod(originals.shape[:2])), "pool_extra": 0}

    def rescore(indices):
        extras = predict(pool_images[indices], (1, 6))
        costs["pool_extra"] += int(np.prod(extras.shape[:2]))
        views = np.concatenate((originals[indices], extras), axis=1)
        return second.predict_proba(features(views)["Full"])[:, 1]

    queue = order(cascade(first_scores, rescore))
    return queue, costs


def run(cache, out):
    import torch

    from vision import predict

    torch.set_num_threads(3)
    images, labels = test_batch(fetch(cache, IMAGES))
    weights = fetch(cache, WEIGHTS)
    votes = np.load(fetch(cache, COUNTS), allow_pickle=False)
    train, pool = split(labels)

    def infer(batch, view_range):
        print(f"Scoring {len(batch):,} photos × {view_range[1] - view_range[0]} views", flush=True)
        return predict(batch, weights, view_range=view_range)

    queue, costs = acquire(images[train], disputed(votes[train]), images[pool], infer)
    hits = disputed(votes[pool])[queue].cumsum()
    summary = dict(seed=42, predictions=costs, pool_size=len(pool),
                   found={str(k): int(hits[k - 1]) for k in BUDGETS})
    out.mkdir(exist_ok=True, parents=True)
    (out / "cascade.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("report"))
    args = parser.parse_args()
    run(args.cache, args.output)
