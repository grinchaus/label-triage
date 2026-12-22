"""Make a local review queue from new pictures or the held-out CIFAR-10H pool."""

import argparse
import base64
import csv
import io
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from review import LEARNED, disputed, order, rankers, split
from sources import COUNTS, IMAGES, WEIGHTS, fetch, test_batch

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
# Order in vision.views. Directions describe the image content after cropping.
VIEWS = ("Original", "Flip", "Down 2 px", "Up 2 px", "Right 2 px", "Left 2 px")
SUFFIXES = {".png", ".jpeg", ".jpg", ".webp"}


def load_folder(folder):
    """Use exactly the pixels shown in the gallery, including the center crop."""
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in SUFFIXES)
    if not files:
        raise ValueError(f"No supported pictures in {folder}")
    images = []
    for path in files:
        with Image.open(path) as raw:
            rgb = ImageOps.exif_transpose(raw).convert("RGB")
            images.append(np.asarray(ImageOps.fit(rgb, (32, 32), Image.Resampling.LANCZOS)))
    # A relative path prefix also keeps spreadsheet readers from evaluating file names.
    return ["./" + p.name for p in files], np.stack(images).transpose(0, 3, 1, 2)


def shortlist(names, predictions, scores, take):
    if take < 1:
        raise ValueError("The review budget must be positive")
    # Rank the entire candidate pool before slicing the learned queue.
    confidence = predictions[:, 0].max(axis=1)
    baseline_rank = np.empty(len(scores), dtype=int)
    baseline_rank[order(1 - confidence)] = np.arange(1, len(scores) + 1)
    selected = order(scores)[:take]
    rows = []
    for rank, i in enumerate(selected, 1):
        p = predictions[i]
        first, second = np.argsort(-p.mean(axis=0), kind="stable")[:2]
        rows.append({
            "rank": rank, "image": names[i], "score": round(float(scores[i]), 8),
            "top_class": CLASSES[first], "runner_up": CLASSES[second],
            "views_for_top": int(np.count_nonzero(p.argmax(axis=1) == first)),
            "low_confidence_rank": int(baseline_rank[i]),
            "original_class": CLASSES[p[0].argmax()],
            "original_confidence": round(float(confidence[i]), 8),
        })
    return selected, rows


def thumbnail(image):
    buffer = io.BytesIO()
    Image.fromarray(image.transpose(1, 2, 0)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def prediction_table(probs):
    """Show the same winning class across all columns, even when a view flips."""
    leader = probs.mean(axis=0).argmax()
    body = []
    for name, view in zip(VIEWS, probs, strict=True):
        winner = view.argmax()
        pct = view[leader]
        changed = ' class="switch"' if winner != leader else ""
        body.append(
            f'<tr{changed}><th scope="row">{name}</th><td>{CLASSES[winner]}</td>'
            f'<td><meter value="{pct:.8f}" min="0" max="1"></meter> {pct:.1%}</td></tr>'
        )
    return (
        '<details class="inspect"><summary>Compare six predictions</summary>'
        f'<table><thead><tr><th>View</th><th>Winner</th><th>Score for {CLASSES[leader]}</th>'
        f'</tr></thead><tbody>{"".join(body)}</tbody></table></details>'
    )


def vote_panel(votes):
    # This is deliberately separate from both ranking methods.
    counts = " · ".join(f"{CLASSES[j]} {votes[j]}" for j in np.argsort(-votes) if votes[j])
    result = "Disputed" if disputed(votes[None, :])[0] else "Consensus"
    return (
        f'<details class="audit"><summary>Reveal votes</summary>'
        f'<strong>{result} · {votes.max() / votes.sum():.0%} agreement</strong>'
        f'<p>{counts}</p></details>'
    )


def render(rows, images, votes, pool_size, predictions):
    """Render only the selected inputs, already ordered by learned rank."""
    cards = []
    overlap = 0
    for i, (row, image, probs) in enumerate(zip(rows, images, predictions, strict=True)):
        baseline = row["low_confidence_rank"]
        shared = baseline <= len(rows)
        overlap += shared
        panel = vote_panel(votes[i]) if votes is not None else ""
        cards.append(f"""
        <article data-match="{'both' if shared else 'new'}">
          <header><b>#{row['rank']:02d}</b> <span>{escape(row['image'])}</span></header>
          <div class="photo">
            <img alt="Model input" src="{thumbnail(image)}" width="96" height="96">
            <div><h2>{row['top_class']} <small>then {row['runner_up']}</small></h2>
            <p>{row['views_for_top']} / 6 views agree</p>
            <p>Rank score <strong>{row['score']:.3f}</strong></p></div>
          </div>
          <div class="baseline">Low confidence <b>#{baseline:,}</b>
            <span>{'In both' if shared else 'Outside top ' + format(len(rows), ',')}</span></div>
          {prediction_table(probs)}{panel}
        </article>""")
    note = (
        "CIFAR-10H · A photo is disputed if the most popular class gets under 80% of votes."
        if votes is not None else
        "Local folder · Scores may not transfer beyond CIFAR-10H. No votes are available."
    )
    template = Path(__file__).with_name("gallery.html").read_text(encoding="utf-8")
    return (template.replace("{{size}}", f"{pool_size:,}")
            .replace("{{take}}", f"{len(rows):,}")
            .replace("{{overlap}}", f"{overlap:,}")
            .replace("{{new}}", f"{len(rows) - overlap:,}")
            .replace("{{note}}", note)
            .replace("{{cards}}", "".join(cards)))


def run(folder, take, cache, out):
    ref = cache / "reference_probs.npy"
    labels = cache / "reference_labels.npy"
    if not ref.is_file() or not labels.is_file():
        raise ValueError("Run python benchmark.py once to prepare the reference set.")
    probs = np.load(ref, allow_pickle=False)
    train, pool = split(np.load(labels, allow_pickle=False))
    votes = np.load(fetch(cache, COUNTS), allow_pickle=False)
    if folder is None:
        names = [f"CIFAR #{i}" for i in pool]
        images = test_batch(fetch(cache, IMAGES))[0][pool]
        predictions = probs[pool]
        prefix = "demo"
    else:
        import torch
        from vision import predict

        torch.set_num_threads(3)
        names, images = load_folder(folder)
        predictions = predict(images, fetch(cache, WEIGHTS))
        prefix = "inbox"

    scores = rankers(probs[train], disputed(votes[train]), predictions)[LEARNED]
    selected, rows = shortlist(names, predictions, scores, take)
    audit = votes[pool[selected]] if folder is None else None
    page = render(rows, images[selected], audit, len(names), predictions[selected])
    out.mkdir(exist_ok=True, parents=True)
    with (out / f"{prefix}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    dest = out / f"{prefix}.html"
    dest.write_text(page, encoding="utf-8")
    print(f"Selected {len(rows)} of {len(names)} images. Open {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Inspect held-out examples with vote counts")
    source.add_argument("--folder", type=Path, help="Local PNG, JPEG or WebP files (non-recursive)")
    parser.add_argument("--take", type=int, default=24, help="Maximum number of reviews")
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--out", type=Path, default=Path("local"))
    args = parser.parse_args()
    try:
        run(args.folder, args.take, args.cache, args.out)
    except (OSError, ValueError) as error:
        parser.error(str(error))
