"""Run the complete experiment and export a local review queue."""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from review import (
    LEARNED, MULTIVIEW, RANDOM, disputed, evaluate, order, rankers,
    recall_difference, split,
)
from sources import IMAGES, WEIGHTS, fetch, human_votes, test_batch


def chart(path, scores, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    ink, gray = "#182841", "#516680"
    n = len(target)
    count = int(target.sum())
    fig, ax = plt.subplots(figsize=(9, 5.2))
    fig.subplots_adjust(left=.095, right=.95, top=.76, bottom=.16)
    fig.text(.095, .903, "Which photos should go to a second reviewer?",
             color=ink, weight="bold", size=18)
    fig.text(.095, .83, f"CIFAR-10H    /    {n:,} held-out photos    /    "
             f"{count} with less than 80% agreement", color=gray, size=11)

    fraction = np.arange(n // 4 + 1) / n
    ax.grid(axis="y", color="#e2e8ef")
    for share in (.05, .1):
        ax.axvline(share, ls=":", lw=1.3, color="#bdcad9")
    ax.plot(fraction, fraction, ls="--", lw=1.6, color=gray, label=RANDOM)
    for name, color in [("Low confidence", "#637bb2"), (MULTIVIEW, "#da7729"), (LEARNED, "#00796b")]:
        found = np.r_[0, target[order(scores[name])].cumsum()]
        ax.plot(fraction, found[:len(fraction)] / count, color=color,
                lw=2.6 if name == LEARNED else 1.8, label=name)
        if name == LEARNED:
            for k, label in [(n // 20, (.018, .385)), (n // 10, (.13, .245))]:
                point = (k / n, found[k] / count)
                ax.scatter(*point, s=68, edgecolor="white", facecolor=color, zorder=5)
                ax.annotate(f"{found[k]} found in {k} reviews", xy=point,
                            xytext=label, fontsize=10, color=color,
                            weight="bold", arrowprops=dict(arrowstyle="-", color=color),
                            bbox=dict(facecolor="white", edgecolor="none", pad=2))

    handles, names = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], names[::-1], loc="upper left", edgecolor="white",
              fontsize=10, labelcolor=ink, framealpha=1, facecolor="white")
    ax.set(xlim=(0, .25), ylim=(0, .7))
    ax.set_xlabel("Share of the pool reviewed", color=ink, labelpad=10)
    ax.set_ylabel("Share of disputed photos found", color=ink, labelpad=10)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(colors=gray, length=0, pad=6)
    ax.spines[:].set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sensitivity(probs, votes, labels):
    rows = []
    for seed in range(42, 52):
        train, pool = split(labels, seed)
        scores = rankers(probs[train], disputed(votes[train]), probs[pool])
        target = disputed(votes[pool])
        for row in evaluate(scores, target):
            rows.append(dict(seed=seed, disputed=int(target.sum()), **row))
    return rows


def comparisons(scores, target):
    results = []
    for pct in (5, 10):
        k = len(target) * pct // 100
        for baseline in ("Low confidence", MULTIVIEW):
            low, high = recall_difference(scores[LEARNED], scores[baseline], target, k)
            results.append(dict(
                reviews=k, comparison=f"{LEARNED} minus {baseline}",
                ci95=[round(float(low), 6), round(float(high), 6)],
            ))
    return results


def thresholds(scores, pool_votes):
    """Keep rankings fixed and change only the audit definition of disagreement."""
    for pct in (70, 80, 90):
        target = disputed(pool_votes, threshold=pct)
        for row in evaluate(scores, target):
            yield dict(threshold_pct=pct, disputed=int(target.sum()), **row)


def run(cache, output):
    import torch

    from vision import predict

    os.environ.setdefault("MPLCONFIGDIR", str(cache.resolve() / "matplotlib"))
    torch.set_num_threads(3)
    images, labels = test_batch(fetch(cache, IMAGES))
    votes, raw_votes = human_votes(cache, labels)
    changed = int((disputed(votes) != disputed(raw_votes)).sum())
    if changed != 12:
        raise ValueError("Unexpected change in disputes after vote filtering")
    train, pool = split(labels)
    print("Scoring six views of each image on CPU...", flush=True)
    probs = predict(images, fetch(cache, WEIGHTS))
    accuracy = float((probs[:, 0].argmax(axis=1) == labels).mean())
    if abs(accuracy - 0.926) > 0.001:
        raise ValueError(f"Unexpected accuracy {accuracy}. Check preprocessing and weights.")
    np.save(cache / "reference_probs.npy", probs)
    np.save(cache / "reference_labels.npy", labels)

    scores = rankers(probs[train], disputed(votes[train]), probs[pool])
    queue = [
        dict(rank=i, cifar10_test_index=pool[j], score=round(scores[LEARNED][j], 8))
        for i, j in enumerate(order(scores[LEARNED]), start=1)
    ]
    Path("local").mkdir(exist_ok=True)
    write_csv(Path("local/queue.csv"), queue)

    target = disputed(votes[pool])
    rows = evaluate(scores, target)
    summary = dict(
        votes=int(votes.sum()), unfiltered_votes=int(raw_votes.sum()),
        changed_after_filtering=changed, single_view_accuracy=accuracy,
        train_size=len(train), train_disputed=int(disputed(votes[train]).sum()),
        pool_size=len(pool), pool_disputed=int(target.sum()),
        paired_bootstrap_repeats=2000, recall_differences=comparisons(scores, target),
    )
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "metrics.csv", rows)
    write_csv(output / "thresholds.csv", list(thresholds(scores, votes[pool])))
    write_csv(output / "splits.csv", sensitivity(probs, votes, labels))
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    chart(output / "recall.png", scores, target)
    print(f"{target.sum()} disputed images in a pool of {len(pool)}")
    for row in rows:
        if row["budget_pct"] == 10:
            print(f"{row['method']:22s}  {row['found']:5} found in {row['reviews']} reviews")
    print(f"Results in {output} and local/queue.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("report"))
    args = parser.parse_args()
    run(args.cache, args.output)
