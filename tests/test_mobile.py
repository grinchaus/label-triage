"""Optional independent check of the checkpoint layout and original-view logits."""

import os
import unittest
from pathlib import Path

import numpy as np

from mobile import CHECKPOINT
from sources import IMAGES, fetch, test_batch as load_images
from transfer import load_mobile


@unittest.skipUnless(os.environ.get("CHECK_MOBILE") == "1", "Set CHECK_MOBILE=1 after mobile.py")
class MobileCheck(unittest.TestCase):
    def test_original_views_against_explicit_module_graph(self):
        import torch
        from torch import nn

        def unit(inputs, outputs, kernel, stride=1, groups=1):
            conv = nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, groups=groups, bias=False)
            return nn.Sequential(conv, nn.BatchNorm2d(outputs), nn.ReLU6())

        class Block(nn.Module):
            def __init__(self, width, output, expansion, stride):
                super().__init__()
                self.skip = width == output and stride == 1
                h = width * expansion
                layers = [] if expansion == 1 else [unit(width, h, 1)]
                layers.extend([
                    unit(h, h, 3, stride, h),
                    nn.Conv2d(h, output, 1, bias=False),
                    nn.BatchNorm2d(output),
                ])
                self.conv = nn.Sequential(*layers)

            def forward(self, x):
                return self.conv(x) + x if self.skip else self.conv(x)

        # Explicit half-width channels and repeat counts, independent of the
        # tensor-shape inference and block indices used by mobile.logits.
        layers = [unit(3, 16, 3)]
        width = 16
        for output, repeat, stride in [(8, 1, 1), (16, 2, 1), (16, 3, 2), (32, 4, 2),
                                       (48, 3, 1), (80, 3, 2), (160, 1, 1)]:
            for i in range(repeat):
                layers.append(Block(width, output, 1 if output == 8 else 6, stride if i == 0 else 1))
                width = output
        layers.append(unit(160, 1280, 1))
        model = nn.Module()
        model.features = nn.Sequential(*layers)
        model.classifier = nn.Sequential(nn.Dropout(.2), nn.Linear(1280, 10))
        cache = Path(".cache")
        params = torch.load(fetch(cache, CHECKPOINT), map_location="cpu", weights_only=True)
        model.load_state_dict(params, strict=True)
        model.eval()
        torch.set_num_threads(2)
        images, labels = load_images(fetch(cache, IMAGES))
        expected = load_mobile(cache, labels)[:, 0]
        mean = torch.tensor([.4914, .4822, .4465])[None, :, None, None]
        std = torch.tensor([.2023, .1994, .2010])[None, :, None, None]
        batches = []
        with torch.inference_mode():
            for batch in torch.from_numpy(images).split(128):
                x = (batch.float() / 255.0 - mean) / std
                pooled = nn.functional.adaptive_avg_pool2d(model.features(x), 1)
                batches.append(model.classifier(pooled.flatten(1)).double().softmax(-1).numpy())
        actual = np.concatenate(batches)
        np.testing.assert_array_equal(actual.argmax(axis=1), expected.argmax(axis=1))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-5)
