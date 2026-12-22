# Can a review queue survive a classifier swap?

Suppose a team replaces the image classifier that feeds a review queue. Can it keep the logistic regression that prioritizes likely human disagreements?

**The number of disputes found held up better than the identity of the photos.** After switching from ResNet-20 to MobileNetV2 with the same fitted ranker, both queues found 87 disputes in 400 reviews. Only 34 disputed photos appeared in both lists. A reviewer following the new queue would see 53 different disputes.

![A fixed ranker finds 87 disputes before and after the ResNet to MobileNet switch, but only 34 overlap. In reverse it finds 88 and 87 with 38 in common.](../report/transfer.png)

## Reproduce

Use the [project environment](../README.md#run-it-locally). Run from the repository root.

```bash
python benchmark.py
python mobile.py
python transfer.py
python -m unittest discover -s tests
CHECK_MOBILE=1 python -m unittest discover -s tests -p test_mobile.py
```

The first two commands build the prediction caches. Skip either one if its cache is already present. The last command independently checks the MobileNetV2 checkpoint on the original 10,000 images. It requires the default `.cache/` directory and runs on CPU. The ordinary test suite skips this more expensive check.

The offline analysis in [transfer.py](../transfer.py) writes [results for each split and budget](../report/transfer.csv), [paired comparisons](../report/transfer_pairs.csv) and [the figure](../report/transfer.png). Each CSV uses the **target** column for the classifier in service after the switch. The **source** column identifies the classifier used to train the original ranker. Both files report counts. The first file also reports average precision over all 8,000 candidates.

## What stays fixed

The two classifiers see the same CIFAR-10 test photos, in the same order, under the same transformations. Each set of six predictions consists of the original, a horizontal flip and four two-pixel shifts. Both classifiers use frozen weights. The only model fitted here is the small logistic regression from [Label Triage](../review.py).

For each seed from 42 to 51, the same 2,000 photos train the ranking models in both directions. The remaining 8,000 form the review pool. Splits are stratified by original CIFAR class. The main split uses seed 42. A photo is disputed when the largest class share of [CIFAR-10H votes](https://github.com/jcpeterson/cifar-10h) is strictly below 80%. That gives 120 training disputes and 483 pool disputes on the main split.

The 16 inputs are original entropy, entropy of the mean class probabilities, Jensen–Shannon divergence across views, mean and standard deviation of confidence, the top-two margin of the mean prediction and ten predicted-class indicators. Scalers and regressions use training photos only. All queues break ties by lower image ID. Human votes from the pool are used only for scoring.

| Rule | What changes when the target classifier arrives? |
|---|---|
| Source model | Reference before the swap. Both features and ranker still use the original classifier. |
| Transfer | Compute features with the target classifier. Reuse the entire fitted source pipeline, including its feature scaler. |
| New scaler | Estimate means and standard deviations from the target predictions on the same 2,000 training photos. Keep the original regression coefficients. This step requires no votes. |
| Refit | Estimate the scaler and regression again from target predictions and the same 2,000 existing dispute labels. No new annotation is needed. |
| Low confidence | Sort by one minus the largest class probability on the target's original view. |
| Six-view entropy | Sort by entropy of the target's mean class probabilities across its six views. |

The low-confidence rule requires one prediction per candidate. The other target rules use six. Transfer can operate without rescoring the training set. New scaler and Refit each require 12,000 additional image-view predictions if target training features are unavailable. These counts describe the policies. The offline analysis reads cached predictions.

## How many disputes did each rule find?

On the main split the review budget matters. On MobileNetV2, low confidence found two more disputes than Transfer at 400 reviews. At 1,600 reviews Transfer found four more. A random queue would average 24.15 disputes at 400 reviews.

| Target | Rule | 80 | 400 | 800 | 1,600 | Mean at 400 across ten splits |
|---|---|---:|---:|---:|---:|---:|
| MobileNetV2 | Low confidence | 19 | 89 | 155 | 253 | 85.4 |
| | Six-view entropy | 13 | 79 | 160 | 260 | 77.9 |
| | Transfer from ResNet-20 | 17 | 87 | 153 | 257 | 94.0 |
| | New scaler | 18 | 87 | 151 | 257 | 93.7 |
| | Refit | 18 | 88 | 150 | 250 | 94.4 |
| ResNet-20 | Low confidence | 14 | 76 | 140 | 257 | 76.7 |
| | Six-view entropy | 15 | 66 | 153 | 268 | 69.4 |
| | Transfer from MobileNetV2 | 21 | 87 | 158 | 268 | 90.2 |
| | New scaler | 20 | 87 | 157 | 259 | 90.7 |
| | Refit | 21 | 87 | 151 | 266 | 86.6 |

At 400 reviews, refitting improved the count on five of ten splits for MobileNetV2 and two of ten for ResNet-20. The splits share many images and measure sensitivity to the training set. They do not provide ten independent replications.

## Can the two queues help each other?

The swap experiment motivated a follow-up on the same images. Keep a single ranking model fitted on ResNet-20 features. Score every candidate twice, once from each classifier. **Mean rank** favors photos high on both lists. **Alternating** reads the first entry on each list, then the second on each, always starting with ResNet-20 and skipping duplicates. Both rules use only the order of predictions. Neither uses votes from the review pool.

| Ranking inputs | Predictions on pool | Found at 400, seed 42 | Mean at 400 | Mean at 800 | Mean at 1,600 |
|---|---:|---:|---:|---:|---:|
| ResNet-20 | 48,000 | 87 | 86.6 | 159.6 | 271.7 |
| MobileNetV2 | 48,000 | 87 | 94.0 | 161.1 | 265.2 |
| Mean rank | 96,000 | 86 | 92.0 | 169.5 | 274.0 |
| Alternating | 96,000 | 90 | 95.5 | 168.7 | 288.3 |

Means span the same ten overlapping splits. At 400 reviews, doubling the number of predictions bought just 1.5 more hits on average for alternating versus MobileNetV2 alone. The paired 95% recall interval on seed 42 spans −2.43 to +3.25 percentage points, conditional on the fitted queues. The gain looks larger at 1,600 reviews. The analysis is exploratory and needs confirmation with fresh images.

Run `python fusion.py` after both prediction caches are ready. See the [implementation](../fusion.py), [per-split results](../report/fusion.csv) and [paired comparisons](../report/fusion_pairs.csv).

## What does refitting change?

On MobileNetV2, refitting exchanged 115 of the 400 photos chosen by Transfer. The new list gained 21 disputes and lost 20. On ResNet-20 it exchanged 126 photos, gaining and losing 27 disputes. Updating only the scaler exchanged six and eight photos respectively, with zero net gain on either target.

For **Refit minus Transfer**, the paired 95% bootstrap interval for recall at 400 reviews was −2.95 to +2.58 percentage points on MobileNetV2 and −2.67 to +2.57 points on ResNet-20. The analysis resamples the same pool indices for both queues 2,000 times and recomputes the top 400 with multiplicity. These exploratory intervals hold the models fixed and make no adjustment for multiple comparisons. They include zero and leave meaningful differences plausible.

If the aim is to find any disputed photos, keeping the old ranker is a reasonable starting point on this pair of classifiers. If the team needs continuity for individual cases, it should audit which photos leave the queue. An unchanged count can conceal substantial turnover.

## Checkpoint verification and limits

[mobile.py](../mobile.py) implements the [CIFAR MobileNetV2 architecture](https://github.com/chenyaofo/pytorch-cifar-models/blob/master/pytorch_cifar_models/mobilenetv2.py) using PyTorch operations. It loads only [Yaofo Chen's width-0.5 weights](https://github.com/chenyaofo/pytorch-cifar-models/releases/download/mobilenetv2/cifar10_mobilenetv2_x0_5-ca14ced9.pt), verifies SHA-256 `ca14ced9679a365262eb6ec98fd347deafcc06af2d0457d8b80424cfe8caaac8` and uses `torch.load(..., weights_only=True)`. The normalization constants match the [published training configuration](https://cdn.jsdelivr.net/gh/chenyaofo/pytorch-cifar-models@logs/logs/cifar10/mobilenetv2_x0_5/default.log).

Original-view top-1 accuracy was **92.60% for ResNet-20 and 93.12% for MobileNetV2**. The latter is 0.24 percentage points above the [upstream table](https://github.com/chenyaofo/pytorch-cifar-models) value of 92.88%, a difference of 24 correct predictions. A separate [explicit PyTorch module graph](../tests/test_mobile.py) loaded every checkpoint key strictly and agreed with the functional implementation on all 10,000 winning classes. The maximum absolute probability difference was under 0.000006 locally. This checks internal consistency. The reason for the discrepancy with the published run remains unresolved.

The classifiers predicted different original-view classes on 804 photos. Their similar classification accuracy does not ensure the same uncertainty scores. Only two checkpoints, one image collection and one review definition were tested. The human-label holdout is separate from ranker training, but the upstream models were selected using CIFAR classification accuracy and this project has analyzed the same pool before. This experiment cannot establish transfer across new datasets, label taxonomies or reviewer populations.

CIFAR-10H credit goes to Peterson, Battleday, Griffiths and Russakovsky, [*Human uncertainty makes classification more robust*](https://arxiv.org/abs/1908.07086), ICCV 2019. The reports aggregate annotation counts and follow [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See [project sources](../README.md#sources-and-terms) for the original images and weights.
