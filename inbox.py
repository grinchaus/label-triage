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
    selected = order(scores)[:take]
    rows = []
    for rank, i in enumerate(selected, 1):
        p = predictions[i]
        first, second = np.argsort(-p.mean(axis=0), kind="stable")[:2]
        rows.append({
            "rank": rank, "image": names[i], "score": round(float(scores[i]), 8),
            "top_class": CLASSES[first], "runner_up": CLASSES[second],
            "views_for_top": int(np.count_nonzero(p.argmax(axis=1) == first)),
        })
    return selected, rows


def thumbnail(image):
    buffer = io.BytesIO()
    Image.fromarray(image.transpose(1, 2, 0)).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def render(rows, images, votes, pool_size):
    # Human votes are joined only after the ranks are fixed.
    cards = []
    for i, row in enumerate(rows):
        detail = ""
        if votes is not None:
            v = votes[i]
            result = "Disputed" if 5 * v.max() < 4 * v.sum() else "Consensus"
            counts = " · ".join(f"{CLASSES[j]} {v[j]}" for j in np.argsort(-v) if v[j])
            detail = (f"<details><summary>Reveal votes</summary><strong>{result} · "
                      f"{v.max() / v.sum():.0%} agreement</strong><p>{counts}</p></details>")
        cards.append(f"""
        <article><header>#{row['rank']:02d} <span>{escape(row['image'])}</span></header>
        <div><img alt="Model input" src="{thumbnail(images[i])}" width="96" height="96">
        <section><b>{row['top_class']}</b> then {row['runner_up']}<br>
        {row['views_for_top']} / 6 views favor {row['top_class']}<br>
        Rank score <strong>{row['score']:.3f}</strong></section></div>{detail}</article>""")
    note = ("CIFAR-10H · Open a card to check whether the leading human label got under 80% of votes."
            if votes is not None else "Local folder · Model trained on CIFAR-10H. Scores may not transfer.")
    style = """
    *{box-sizing:border-box}body{margin:0 auto;padding:32px 4vw;max-width:1280px;
    background:#f6f7f5;color:#163334;font:15px/1.55 system-ui,sans-serif}
    h1{font-size:clamp(25px,4vw,40px);margin:4px 0 8px;letter-spacing:-.04em}
    small,strong,summary{color:#006d5b;font-weight:650}small{letter-spacing:.14em}
    main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));
    gap:16px;margin-top:24px;align-items:start}
    article{border:1px solid #d5e0dc;border-radius:12px;padding:18px;background:white}
    div,header{display:flex;align-items:center;gap:16px}header{justify-content:space-between;
    font:13px monospace;color:#456464;margin-bottom:16px}span{overflow-wrap:anywhere}
    img{border-radius:8px;image-rendering:pixelated}b{font-size:18px}
    details{border-top:1px solid #e5eceb;margin-top:16px;padding-top:12px}
    summary{cursor:pointer}details[open] summary{margin-bottom:8px}p{margin:4px 0}
    """
    return (f'<!doctype html><html lang="en"><meta charset="utf-8">'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>Label Triage · Review queue</title><style>{style}</style>'
            f'<body><small>LABEL TRIAGE / REVIEW QUEUE</small>'
            f'<h1>Reviewing {len(rows):,} of {pool_size:,} images</h1>'
            f'<p>{note}</p><p>Higher scores get earlier review. Scores are not calibrated probabilities.</p>'
            f'<main>{"".join(cards)}</main></body></html>')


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
    page = render(rows, images[selected], audit, len(names))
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
