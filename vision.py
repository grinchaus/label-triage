"""CPU inference for the CIFAR-10 ResNet-20 checkpoint from Yaofo Chen."""

from itertools import islice
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def logits(images, weights):
    """Three stages of three residual blocks. The checkpoint uses projection shortcuts."""
    def conv_bn(x, conv, bn, stride=1):
        kernel = weights[conv + ".weight"]
        x = F.conv2d(x, kernel, stride=stride, padding=kernel.shape[-1] // 2)
        return F.batch_norm(
            x, weights[bn + ".running_mean"], weights[bn + ".running_var"],
            weights[bn + ".weight"], weights[bn + ".bias"], training=False,
        )

    x = F.relu(conv_bn(images, "conv1", "bn1"))
    for stage in range(1, 4):
        for block in range(3):
            prefix = f"layer{stage}.{block}."
            shortcut = x
            stride = 2 if stage > 1 and block == 0 else 1
            if stride == 2:
                shortcut = conv_bn(x, prefix + "downsample.0", prefix + "downsample.1", stride)
            x = F.relu(conv_bn(x, prefix + "conv1", prefix + "bn1", stride))
            x = conv_bn(x, prefix + "conv2", prefix + "bn2")
            x = F.relu(x + shortcut)
    return F.linear(x.mean(dim=(-2, -1)), weights["fc.weight"], weights["fc.bias"])


def views(x):
    yield x
    yield x.flip(-1)
    padded = F.pad(x, (2, 2, 2, 2), mode="reflect")
    for top, left in ((0, 2), (4, 2), (2, 0), (2, 4)):
        yield padded[:, :, top:top + 32, left:left + 32]


@torch.inference_mode()
def predict(images: np.ndarray, path: Path, batch_size: int = 128,
            *, view_range: tuple[int, int] = (0, 6)) -> np.ndarray:
    """Return class probabilities in image, view, class order."""
    start, stop = view_range
    if not 0 <= start < stop <= 6:
        raise ValueError("Expected a non-empty view range within [0, 6)")
    weights = torch.load(path, map_location="cpu", weights_only=True)
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    # Match the checkpoint's training transform, including the per-image stds.
    std = torch.tensor([0.2023, 0.1994, 0.2010]).view(1, 3, 1, 1)
    batches = []
    for batch in torch.from_numpy(images).split(batch_size):
        x = (batch.float() / 255.0 - mean) / std
        scores = torch.stack([logits(view, weights) for view in islice(views(x), start, stop)], dim=1)
        batches.append(scores.double().softmax(dim=-1).numpy())
    return np.concatenate(batches)
