# Label Triage

[Кратко на русском · PDF, 1 страница](docs/overview-ru.pdf)   ·   [Study design](docs/transfer.md)   ·   [Annotation budget](docs/annotation-budget.md)

A reviewer can inspect 400 of 8,000 photos. Can a model identify the ones that people will label differently? **Label Triage** learns from human votes on CIFAR-10H. The image classifier stays frozen. A separate logistic regression ranks the photos for review.

**Changing the classifier left the total unchanged and replaced most of the disputed photos.** On the main split, ResNet-20 and MobileNetV2 each surfaced 87 disputes in 400 reviews with the same ranking model. Only 34 disputes appeared on both lists. On this split, low confidence alone found 76 using ResNet-20 and 89 using MobileNetV2. A random queue would average 24.15.

![Overlap of disputed photos when switching between two frozen classifiers](report/transfer.png)

## Experiments

| Question | Finding | Reproduce |
| --- | --- | --- |
| [How should we spend 10,000 human votes?](docs/annotation-budget.md) | Five votes on each of 2,000 photos averaged 85.15 hits. Forty on each of 250 averaged 78.57 using the same threshold target. | `python annotation_budget.py` |
| [Does the ranking survive a new classifier?](docs/transfer.md) | On MobileNetV2, keeping the ResNet ranker found 94.0 disputes on average. Refitting it found 94.4. | `python mobile.py` then `python transfer.py` |
| [What if we combine the lists?](docs/transfer.md#can-the-two-queues-help-each-other) | Alternating between queues raised the mean to 95.5, at twice the prediction cost. | `python fusion.py` |
| [Can we skip most of the extra views?](#spend-the-extra-predictions-selectively) | A two-stage queue found 87 disputes on the main split with 16,000 predictions versus 48,000. | `python run_cascade.py` |

All counts above use 400 reviews. Averages cover ten overlapping image splits. The vote allocation study also repeats the training vote draw ten times per split. This is a retrospective simulation. Disagreement can reflect genuine ambiguity, a label issue or a mix of both.

## Run it locally

Tested with Python 3.14 on Apple Silicon, using three CPU threads for PyTorch. The first run uses `curl` to download about 184 MB of data and weights, in addition to Python packages. No GPU or API key is required.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python benchmark.py
python ablation.py
python inbox.py --demo --take 80
```

Open `local/demo.html` to inspect the first 80 photos. Only **16** appear in both the learned and low-confidence top 80 on the main split. Try cards #1 (CIFAR #4750) and #5 (CIFAR #9522). Open **Compare six predictions** on each, guess which photo split the human reviewers, then choose **Reveal votes**. The baseline ranked those same photos 44th and 927th.

The full queue is in `local/queue.csv`. The benchmark regenerates [metrics](report/metrics.csv), [split sensitivity](report/splits.csv), [bootstrap intervals](report/summary.json) and the figure. Downloads and predictions stay in `.cache/`.

To rank a folder of unlabeled JPEG, PNG or WebP images, run the following after the benchmark.

```bash
python inbox.py --folder ./photos --take 20
```

Inspect `local/inbox.html` or `local/inbox.csv`. The model sees a 32 × 32 crop and recognizes the ten CIFAR classes. The score determines order. Its calibration and transfer to other domains have not been evaluated.

The experiment commands above use the local benchmark cache, except the standalone cascade. Fusion additionally needs the MobileNetV2 cache. The [checkpoint audit](docs/transfer.md) documents a 0.24 percentage point difference from the published MobileNetV2 accuracy.

## Results

![Recall as the review budget grows on the ResNet-20 baseline](report/recall.png)

A photo is **disputed** if the most popular class gets **strictly less than 80%** of valid votes. This is a working definition for prioritizing review. People can disagree even when the original label is perfectly reasonable.

The main split contains 483 disputed photos among 8,000 candidates. Each cell below counts disputed photos in the first *k* reviews. The random row gives the exact expectation, *k* × 483 / 8,000.

| Queue | 80 reviews | 400 | 800 | 1,600 |
|---|---:|---:|---:|---:|
| Random | 4.83 | 24.15 | 48.30 | 96.60 |
| Low confidence | 14 | 76 | 140 | 257 |
| Single-view entropy | 13 | 68 | 138 | 255 |
| View disagreement | 11 | 73 | 146 | 263 |
| Six-view entropy | 15 | 66 | **153** | **268** |
| Logistic ranker | **21** | **87** | 151 | 266 |

At 400 reviews the ranker reaches 21.75% precision (87 / 400) and 18.01% recall (87 / 483). That yields 3.60 times the expected random count. The other 396 disputed photos remain outside the shortlist.

**Does the advantage hold up?** Across ten overlapping splits (seeds 42–51), the ranker found a mean of 86.6 disputed photos at 400 reviews, ahead of low confidence (76.7) and six-view entropy (69.4) on all ten. These splits measure sensitivity to the training set and share many images.

On the main split, the paired 95% bootstrap interval for the recall difference against low confidence at 400 reviews spans −0.84 to +6.30 percentage points. At 800 reviews the difference against six-view entropy spans −4.23 to +3.62 points. Both include zero. The bootstrap resamples the same pool indices for both queues 2,000 times, recomputes the top *k* and holds the fitted model fixed.

## Are extra predictions worth the cost?

At 400 reviews, scoring the original and its mirror found **84** disputed photos. Scoring six views found **87**. A two-stage queue also found **87** with the same pool prediction budget as the original plus mirror. Across the ten overlapping splits the three averages were **85.7**, **86.6** and **85.8**. Those small differences leave room to choose based on compute and simplicity.

![Disputed photos found at 400 reviews for different prediction budgets. Dots show individual splits and the table gives seed 42 and the mean.](report/ablation.png)

Run `python ablation.py` after the benchmark. This offline experiment reuses the saved predictions, with 1 view (original), 2 (add a horizontal flip) or 6 (add the four shifts). Every model uses the same split within each seed. The scaler and logistic regression are refitted on the same 2,000 training images for each feature set and view count. The script checks the original low-confidence and six-view model scores and queue orders against [review.py](review.py) on all ten splits.

### Separate the number of views from the ranking rule

Each cell counts disputed photos in the first 400 reviews on seed 42. Read across a row to compare views. Read down a column to compare features at the same prediction cost on the pool.

| Ranking rule | 1 view | 2 views | 6 views |
|---|---:|---:|---:|
| Confidence · 1 minus the average of the per-view maximum probabilities | 76 | 75 | 74 |
| Scalar · logistic regression on that single score | 76 | 75 | 74 |
| Shape · add entropy and the top-two probability gap of the mean prediction | 75 | 75 | 68 |
| Matched · add the predicted class of the mean prediction as ten indicators | 76 | 82 | 77 |
| Full · add original entropy, divergence across views and variation in confidence | 76 | 84 | 87 |

Fitting a single positive logistic slope preserves the score order. In this experiment the first 1,600 ranks match the simple rule on every split and view count. The **Matched** row keeps exactly 13 inputs at all three costs. Moving from one to six views here adds just one hit on seed 42. Adding three more features at six views adds ten hits on this split, but only 1.2 on average. With a single view, divergence and variation vanish and original entropy is already present, so Full reuses Matched.

### Spend the extra predictions selectively

The **cascade** ranks all 8,000 photos using Matched with one view. It takes the first 1,600 and uses Full with six views to reorder just that group. The first prediction is reused. The gate size follows directly from the two-view budget, since 8,000 + 5 × 1,600 = 16,000. A disputed photo outside this group cannot move up.

| Queue | Pool predictions | Training predictions | Found at 400 | At 800 | At 1,600 |
|---|---:|---:|---:|---:|---:|
| Matched · 1 view | 8,000 | 2,000 | 76 | 151 | 250 |
| Full · 2 views | 16,000 | 4,000 | 84 | 164 | 268 |
| Full · 6 views | 48,000 | 12,000 | 87 | 151 | 266 |
| Cascade | 16,000 | 12,000 | 87 | 155 | 250 |

The table counts image-view pairs for each policy in isolation. The ablation replays saved scores for all six views. Both cascade stages reuse the original prediction for training and selection. The savings apply to the review pool. Scoring the separate training set costs another 12,000 predictions for either the cascade or the full six-view queue. We did not measure latency or energy consumption.

**Run the cascade directly.** After installing the dependencies, run `python run_cascade.py`. This [standalone path](run_cascade.py) reads the images and weights, skips the prediction cache and calls ResNet for the five extra views only on shortlisted photos. Its [recorded run](report/cascade.json) matches the simulation at all four review budgets. The tests also check the requests and queue order on synthetic inputs.

**What changed inside the shortlist?** The cascade and Full with six views shared 364 of 400 photos. Each found 11 disputed photos that the other missed. The paired 95% bootstrap interval for the recall difference (cascade minus Full) spans −2.09 to +1.20 percentage points. Equal counts on one split cannot establish equivalence. At 1,600 reviews the cascade must return exactly the original gate, so its advantage from reranking disappears.

The [per-split results](report/ablation.csv) cover 80, 400, 800 and 1,600 reviews. The [queue comparison](report/turnover.csv) records replacements, disputed photos gained and lost, and paired bootstrap intervals at 400 reviews. All intervals are exploratory, conditional on the fitted models and unadjusted for multiple comparisons. The bootstrap keeps membership in the original cascade shortlist fixed when resampling the final ranking. This follow-up reuses the benchmark pool. A fresh pool would be needed to confirm a policy chosen from these comparisons.

## If agreement means something different

The reviewer might prefer to flag only severe disagreement, or to check borderline cases too. The [threshold audit](report/thresholds.csv) changes the evaluation rule while keeping the fitted model and every queue fixed. Training still uses the 80% threshold. All counts below use the same 400 review slots on the same split.

| Leading vote share | Disputed in pool | Random expectation | Low confidence | Logistic ranker |
| --- | ---: | ---: | ---: | ---: |
| Below 70% | 264 | 13.20 | 52 | 56 |
| Below 80% | 483 | 24.15 | 76 | 87 |
| Below 90% | 983 | 49.15 | 132 | 154 |

The ranker stays ahead of low confidence at these three cutoffs. The gap narrows to four photos for severe disagreement, and the ranker misses 208 of those 264 cases. A review queue this short cannot catch most disputed labels.

## Method

1. **Check the data.** [sources.py](sources.py) verifies SHA-256 digests, rejects duplicate pixel arrays and checks the original class on every ordinary trial against the CIFAR-10 test index. The raw CSV has 514,200 votes after dropping attention checks. Excluding the 16 participants who answered fewer than eight of ten checks correctly reproduces all 511,000 votes in the official count matrix, element by element. Filtering changes the disputed status of 12 photos. The experiment uses the official counts.
2. **Freeze the image classifier.** [vision.py](vision.py) runs a pretrained CIFAR-10 ResNet-20 with the [checkpoint's normalization](https://github.com/chenyaofo/image-classification-codebase/issues/5). Single-view accuracy matches the published 92.60%. Each photo also gets a horizontal flip and four two-pixel shifts with reflected edges.
3. **Fit a ranking model.** [review.py](review.py) splits the 10,000 images by original CIFAR class with seed 42. A standardized logistic regression learns from 2,000 photos, including 120 disputed ones. Inputs are single-view entropy, entropy of the mean prediction, Jensen–Shannon divergence between views, mean and standard deviation of confidence, the top-two probability gap of the mean prediction, and a one-hot predicted class. The classifier weights stay fixed.
4. **Evaluate the queue.** The remaining 8,000 photos supply no human votes to the ranker. Baselines sort by 1 − maximum probability, entropy of one view, disagreement between views, or entropy of the mean prediction. Ties favor lower image indices. The reported budget counts one review per shortlisted photo and excludes the initial 2,000 labeled examples.

This is an offline prioritization experiment. It does not measure the effect of correcting labels, retraining a classifier or changing the annotation process. A different consensus threshold or reviewer population could change the ordering of methods.

## Sources and terms

- [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), Alex Krizhevsky, Vinod Nair and Geoffrey Hinton. Only the binary test batch is read.
- [CIFAR-10H](https://github.com/jcpeterson/cifar-10h), Joshua C. Peterson, Ruairidh M. Battleday, Thomas L. Griffiths and Olga Russakovsky. [*Human uncertainty makes classification more robust*](https://arxiv.org/abs/1908.07086), ICCV 2019. Votes were aggregated into consensus indicators and review metrics. The annotation data and derived reports are available for noncommercial use under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
- [Yaofo Chen's pretrained models](https://github.com/chenyaofo/pytorch-cifar-models), checkpoint `cifar10_resnet20-4118986f.pt`. The checkpoint, photos and individual votes are downloaded locally and excluded from this repository.
