"""Transfer a fitted disagreement ranker between two frozen CIFAR-10 classifiers."""

import argparse
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from ablation import BUDGETS, SEEDS, cached_data, compare, features, fit
from benchmark import write_csv
from mobile import CHECKPOINT, PREDICTIONS
from review import LEARNED, MULTIVIEW, disputed, entropy, order, rankers, split


RESNET = "ResNet-20"
MOBILE = "MobileNetV2"
LOW = "Low confidence"
TRANSFER = "Transfer"
SCALE = "New scaler"
REFIT = "Refit"


def load_mobile(cache, expected_labels):
    with np.load(cache / PREDICTIONS, allow_pickle=False) as data:
        if data["checkpoint"].item() != CHECKPOINT[1]:
            raise ValueError("Unexpected MobileNetV2 checkpoint")
        if not np.array_equal(data["labels"], expected_labels):
            raise ValueError("CIFAR-10 test order differs between classifiers")
        p = data["probs"]
    if (p.shape != (len(expected_labels), 6, 10) or not np.isfinite(p).all()
            or np.any(p < 0) or not np.allclose(p.sum(axis=2), 1)):
        raise ValueError("Invalid MobileNetV2 probabilities")
    if abs((p[:, 0].argmax(axis=1) == expected_labels).mean() - 0.9312) > 0.001:
        raise ValueError("Unexpected MobileNetV2 accuracy")
    return p


def queues(source_train, target_train, train_target, target_pool):
    """Both networks observed the same training photos. No pool labels enter here."""
    source = fit(features(source_train)["Full"], train_target)
    x_train = features(target_train)["Full"]
    x_pool = features(target_pool)["Full"]
    # Transfer uses the *entire* source pipeline, including its feature scaler.
    transferred = source.predict_proba(x_pool)[:, 1]
    standardized = StandardScaler().fit(x_train).transform(x_pool)
    adjusted = source[-1].predict_proba(standardized)[:, 1]
    refit = fit(x_train, train_target).predict_proba(x_pool)[:, 1]

    # Reproduce the original experiment with the target network, including ties.
    baseline = rankers(target_train, train_target, target_pool)
    np.testing.assert_allclose(refit, baseline[LEARNED], rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(order(refit), order(baseline[LEARNED]))
    return {
        LOW: baseline[LOW], MULTIVIEW: baseline[MULTIVIEW],
        TRANSFER: transferred, SCALE: adjusted, REFIT: refit,
    }


def results(seed, source, target, scores, truth):
    for method, score in scores.items():
        found = truth[order(score)].cumsum()
        yield dict(
            seed=seed, source=source, target=target, method=method, disputed=int(truth.sum()),
            **{f"found_{k}": int(found[k - 1]) for k in BUDGETS},
            ap=round(float(average_precision_score(truth, score)), 6),
        )


def differences(source, target, scores, source_native, truth):
    comparisons = [
        ("Source model", TRANSFER), (LOW, TRANSFER), (MULTIVIEW, TRANSFER),
        (TRANSFER, SCALE), (TRANSFER, REFIT),
    ]
    available = {**scores, "Source model": source_native}
    for left, right in comparisons:
        yield dict(
            seed=42, source=source, target=target, before=left, after=right, reviews=400,
            **compare(available[left], available[right], truth, 400),
        )


def experiment(predictions, votes, labels):
    rows, paired = [], []
    directions = ((RESNET, MOBILE), (MOBILE, RESNET))
    for seed in SEEDS:
        train, pool = split(labels, seed)
        trained_on = disputed(votes[train])
        by_target = {}
        for source, target in directions:
            by_target[target] = queues(
                predictions[source][train], predictions[target][train], trained_on,
                predictions[target][pool],
            )
        truth = disputed(votes[pool])
        for source, target in directions:
            rows.extend(results(seed, source, target, by_target[target], truth))
            if seed == 42:
                # The reverse direction's refit is this direction's source model
                # evaluated with its original classifier on exactly the same images.
                paired.extend(differences(
                    source, target, by_target[target], by_target[source][REFIT], truth,
                ))
    return rows, paired


def chart(path, rows, pairs):
    """Track both yield and the identity of disputed photos across a swap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    ink, gray = "#182841", "#516680"
    kept, lost, gained = "#4565ab", "#b65117", "#00796b"
    fig = plt.figure(figsize=(11, 5.6))
    fig.text(.045, .896, "Same ranker, different photos in the review queue",
             size=20, weight="bold", color=ink)
    fig.text(.045, .828, "400 reviews from 8,000 photos    /    483 disputed    /    "
             "Seed 42    /    Classifier swap with fixed ranker weights", size=11, color=gray)
    for x, name, color in [(.045, "Found both times", kept), (.265, "Lost after swap", lost),
                           (.475, "New after swap", gained)]:
        fig.add_artist(Rectangle((x, .737), .014, .027, fc=color))
        fig.text(x + .021, .75, name, va="center", color=ink, size=10.5)

    for offset, target in zip((.045, .535), (MOBILE, RESNET)):
        audit = next(r for r in pairs if r["target"] == target and r["before"] == "Source model")
        count = {r["method"]: r["found_400"] for r in rows if r["seed"] == 42 and r["target"] == target}
        shared = count[TRANSFER] - audit["gained"]
        fig.text(offset, .633, f"{audit['source']}  →  {target}", size=14, weight="bold", color=ink)
        fig.text(offset, .572, f"{400 - audit['replaced']} of 400 photos stayed in the shortlist",
                 color=gray, size=11)
        ax = fig.add_axes([offset, .257, .43, .28])
        ax.set(xlim=(-24, 108), ylim=(-.55, 1.55))
        ax.set_axis_off()
        for y, label, changed, color in [(1, "Before", audit["lost"], lost),
                                         (0, "After", audit["gained"], gained)]:
            ax.text(-24, y, label, color=ink, size=11, va="center")
            for start, width, shade in [(0, shared, kept), (shared, changed, color)]:
                ax.barh(y, width, height=.7, left=start, color=shade)
                ax.text(start + width / 2, y, width, color="white", ha="center",
                        va="center", size=12, weight="bold")
            ax.text(shared + changed + 2, y, shared + changed,
                    color=ink, weight="bold", size=12, va="center")
        fig.text(offset, .209, "Disputed photos found with the new classifier",
                 color=gray, size=10.5)
        fig.text(offset, .144, f"Transfer {count[TRANSFER]}    /    Refit {count[REFIT]}    /    "
                 f"Low confidence {count[LOW]}", weight="bold", color=ink, size=10.5)
    fig.text(.045, .046, "Bars count disputed photos only. Blue marks the same photo IDs "
             "in both queues within each direction.", color=gray, size=10)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(cache, output):
    os.environ.setdefault("MPLCONFIGDIR", str(cache.resolve() / "matplotlib"))
    resnet, votes, labels = cached_data(cache)
    predictions = {RESNET: resnet, MOBILE: load_mobile(cache, labels)}
    for model, p in predictions.items():
        accuracy = (p[:, 0].argmax(axis=1) == labels).mean()
        print(f"{model}: top-1 {accuracy:.2%}, mean original confidence "
              f"{p[:, 0].max(axis=1).mean():.3f}, mean original entropy "
              f"{entropy(p[:, 0]).mean():.3f} nats")
    rows, paired = experiment(predictions, votes, labels)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "transfer.csv", rows)
    write_csv(output / "transfer_pairs.csv", paired)
    chart(output / "transfer.png", rows, paired)
    for row in rows:
        if row["seed"] == 42:
            print(f"{row['source']:12s} -> {row['target']:12s} {row['method']:19s}"
                  f" {row['found_400']} found in 400 reviews")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("report"))
    args = parser.parse_args()
    try:
        run(args.cache, args.output)
    except (OSError, ValueError) as error:
        parser.error(f"{error}. Check the cache generated by benchmark.py and mobile.py.")
