"""Generate six CPU predictions per photo with a frozen CIFAR-10 MobileNetV2 x0.5."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sources import IMAGES, fetch, test_batch


CHECKPOINT = (
    "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/mobilenetv2/"
    "cifar10_mobilenetv2_x0_5-ca14ced9.pt",
    "ca14ced9679a365262eb6ec98fd347deafcc06af2d0457d8b80424cfe8caaac8",
)
PREDICTIONS = "mobilenetv2_x05_six_views.npz"


def logits(x, weights):
    """Inference directly from the checkpoint tensors. Never execute upstream code."""
    from torch.nn import functional as F

    def layer(x, conv, bn, stride=1, groups=1):
        kernel = weights[conv + ".weight"]
        x = F.conv2d(x, kernel, stride=stride, padding=kernel.shape[-1] // 2, groups=groups)
        return F.batch_norm(
            x, weights[bn + ".running_mean"], weights[bn + ".running_var"],
            weights[bn + ".weight"], weights[bn + ".bias"], training=False,
        )

    def activated(x, prefix, **kwargs):
        return F.relu6(layer(x, prefix + ".0", prefix + ".1", **kwargs))

    x = activated(x, "features.0")
    for block in range(1, 18):
        shortcut = x
        prefix = f"features.{block}.conv."
        # The first block omits expansion. Only three spatial reductions on CIFAR.
        depthwise = 0 if block == 1 else 1
        if depthwise:
            x = activated(x, prefix + "0")
        stride = 2 if block in (4, 7, 14) else 1
        x = activated(x, prefix + str(depthwise), groups=x.shape[1], stride=stride)
        x = layer(x, prefix + str(depthwise + 1), prefix + str(depthwise + 2))
        if x.shape == shortcut.shape:
            x = x + shortcut
    x = activated(x, "features.18").mean(dim=(-2, -1))
    return F.linear(x, weights["classifier.1.weight"], weights["classifier.1.bias"])


def predict(images, path):
    import torch

    from vision import views

    weights = torch.load(path, map_location="cpu", weights_only=True)
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)
    result = []
    with torch.inference_mode():
        for i, batch in enumerate(torch.from_numpy(images).split(64)):
            if i % 16 == 0:
                print(f"MobileNetV2: {i * 64:,} / {len(images):,} photos", flush=True)
            x = (batch.float() / 255.0 - mean) / std
            x = x.contiguous(memory_format=torch.channels_last)
            scores = torch.stack([logits(view, weights) for view in views(x)], dim=1)
            result.append(scores.double().softmax(dim=-1).numpy())
    return np.concatenate(result)


def run(cache):
    import torch

    torch.set_num_threads(3)
    images, labels = test_batch(fetch(cache, IMAGES))
    probs = predict(images, fetch(cache, CHECKPOINT))
    accuracy = (probs[:, 0].argmax(axis=1) == labels).mean()
    print(f"MobileNetV2 original-view accuracy: {accuracy:.2%}")
    # This checkpoint scores 9,312/10,000 locally. See docs/transfer.md for
    # the 24-image difference from the upstream training run.
    if abs(accuracy - 0.9312) > 0.001:
        raise ValueError("Unexpected change from the local checkpoint regression test")
    with TemporaryDirectory(dir=cache) as tmp:
        path = Path(tmp) / PREDICTIONS
        np.savez(path, probs=probs, labels=labels, checkpoint=CHECKPOINT[1])
        path.replace(cache / PREDICTIONS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    run(parser.parse_args().cache)
