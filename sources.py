"""Fetch only the original files and check their integrity before reading them."""

import csv
import hashlib
import io
import subprocess
import tarfile
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


IMAGES = (
    "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
    "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd",
)
ANNOTATIONS = (
    "https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/data/cifar10h-raw.zip",
    "4b0283f9b2ae72a616eeb4a2a38474cc2a238eb041bfb8df5ead3a8a47f35aa3",
)
COUNTS = (
    "https://raw.githubusercontent.com/jcpeterson/cifar-10h/master/data/cifar10h-counts.npy",
    "9b36b4550349af56c79083356312eb4af856cc5fd3caf1f669d40b9d0bbb69ff",
)
WEIGHTS = (
    "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/"
    "cifar10_resnet20-4118986f.pt",
    "4118986f0df73003d572b0e397f0ac7b3f60af1f31aff3d2da164536e36f6ec8",
)


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"{path} failed SHA-256 verification. Check the source file.")


def fetch(cache: Path, source: tuple[str, str]) -> Path:
    url, digest = source
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / url.rsplit("/", 1)[-1]
    if path.exists():
        verify(path, digest)
        return path
    print(f"Downloading {url}", flush=True)
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        target = Path(tmp) / path.name
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "600", "-o", str(target), url],
            check=True,
        )
        verify(target, digest)
        target.replace(path)
    return path


def test_batch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with tarfile.open(path, "r:gz") as archive:
        data = archive.extractfile("cifar-10-batches-bin/test_batch.bin").read()
    rows = np.frombuffer(data, dtype=np.uint8).reshape(10_000, 3073)
    images = rows[:, 1:].reshape(-1, 3, 32, 32).copy()
    if len({hashlib.sha256(image).digest() for image in images}) != len(images):
        raise ValueError("Duplicate images in the test batch. Split by group before proceeding.")
    return images, rows[:, 0]


def count_votes(rows, labels: np.ndarray):
    seen, passed = Counter(), Counter()
    trials = defaultdict(list)
    votes = np.zeros((len(labels), 10), dtype=np.int32)
    for row in rows:
        user = row["annotator_id"]
        if row["is_attn_check"] == "1":
            seen[user] += 1
            passed[user] += int(row["true_label"] == row["chosen_label"])
            continue
        # The repeated "test" is the actual column name in the raw archive.
        i = int(row["cifar10_test_test_idx"])
        choice = int(row["chosen_label"])
        if not 0 <= i < len(labels) or not 0 <= choice < 10:
            raise ValueError(f"Unknown image {i} or class {choice}")
        if int(row["true_label"]) != labels[i]:
            raise ValueError(f"Image and annotation labels disagree at index {i}")
        votes[i, choice] += 1
        trials[user].append((i, choice))
    if any(seen[user] != 10 for user in trials):
        raise ValueError("Expected 10 attention checks per participant")
    excluded = [user for user in trials if passed[user] < 8]
    filtered = votes.copy()
    for user in excluded:
        for i, choice in trials[user]:
            filtered[i, choice] -= 1
    return votes, filtered, len(excluded)


def human_votes(cache: Path, labels: np.ndarray):
    counts = np.load(fetch(cache, COUNTS), allow_pickle=False)
    path = fetch(cache, ANNOTATIONS)
    with zipfile.ZipFile(path) as archive, archive.open("cifar10h-raw.csv") as raw:
        rows = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8"))
        raw_votes, filtered, excluded = count_votes(rows, labels)
    if excluded != 16 or raw_votes.sum() != 514_200 or counts.sum() != 511_000:
        raise ValueError("Unexpected filter totals")
    if not np.array_equal(filtered, counts):
        raise ValueError("Filtered votes do not match the official CIFAR-10H counts")
    return counts, raw_votes
