# Should reviewers label more photos or vote more often?

Suppose a team can collect 10,000 class choices before it has to prioritize 400 new photos for review. Each extra vote on one photo leaves fewer votes for other photos. Two outcomes matter here. A larger panel can make individual dispute flags more repeatable, while a wider sample can help a ranking model generalize.

## 1. How repeatable is the flag?

Take the 8,000 held-out images of split 42. For each photo, shuffle its individual class choices without replacement. Give one group the first *m* votes and the other *m* votes from positions 21 onward. A photo is flagged when its leading class receives **strictly under 80%** of a group's votes. Repeat the draw 30 times, using 5, 10 and 20 votes per group.

| Votes per group | Flagged by either group | Flagged by both | Different decisions | Jaccard overlap |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 582.9 | 143.7 | 439.2 | 24.7% |
| 10 | 600.8 | 235.5 | 365.3 | 39.2% |
| 20 | 588.2 | 306.4 | 281.8 | 52.1% |

Jaccard overlap is the size of the intersection divided by the size of the union. All columns average the per-draw quantities. For groups of five, agreement on the much more common unflagged images would make raw agreement look high. Only about a quarter of images flagged by **either** group were flagged by **both**.

These are disjoint samples of votes within each photo. A voter can appear on other images. Repeated draws reuse a finite set of votes and cannot substitute for recruiting two new panels. [Results for each draw](../report/panels.csv).

## 2. Where should the training votes go?

Use the original stratified training set of 2,000 photos. Shuffle within the original CIFAR classes, interleave the classes and use nested prefixes. Randomly subsample the recorded votes on those photos. Compare two training targets, keeping the 16 features from the frozen six-view ResNet-20 and the logistic model family fixed.

- **Threshold** learns whether the leading class received under 80% of the sampled votes. At five votes this means a maximum of three votes for any class.
- **Pair** learns the fraction of pairs of votes on that photo that name different classes. With counts *nᵢ* and total *m*, the target is `1 − Σ nᵢ(nᵢ − 1) / (m(m − 1))`. The fit uses a positive and negative copy of each example with weights *q* and *1 − q*. Each image contributes one unit of weight.

The pair fraction estimates a different quantity from the probability of falling below the threshold. For example, two groups voting 4–1 and 5–0 both clear the threshold, but their pair targets are 0.4 and 0. The sample pair fraction is unbiased for the pair fraction of the finite vote pool because each pair has the same chance of being included.

**Evaluation stays fixed.** Rank the other 8,000 photos using only predictions. Count how many of the first 400 have under 80% agreement using *all* available evaluation votes. The table shows mean counts over ten overlapping image splits (seeds 42–51) and ten matched training draws per split. Controls without subsampling run once per split.

| Training photos | Votes per photo | Training votes | Threshold | Pair |
| ---: | ---: | ---: | ---: | ---: |
| 2,000 | 5 | 10,000 | **85.15** | **85.35** |
| 1,000 | 10 | 10,000 | 83.03 | 84.30 |
| 500 | 20 | 10,000 | 81.44 | 82.95 |
| 250 | 40 | 10,000 | 78.57 | 81.00 |
| 2,000 | All available | 102,208 on average | 86.60 | 85.50 |

Ranking by low confidence alone averaged 76.70. For the threshold method, the broadest allocation beat the narrowest in 79 of 100 paired draws, tied in five and lost in 16. The gain averaged 6.58 photos, from −15 to +33 across draws. It was positive on every split after averaging the ten draws within that split. The two targets were close at the broadest allocation. This study does not establish a meaningful advantage of one over the other.

The budget counts class choices used to fit the ranker. The original CIFAR class for stratification, the pretrained classifier, the 400 downstream reviews and the historical votes used for evaluation are outside that budget. Class-balanced sampling and equal cost per vote are simplifying assumptions. Repeated splits share images. This is a retrospective simulation on one benchmark.

## Reproduce

Run from the repository root with the dependencies installed. The first command prepares the verified predictions and votes. Subsequent runs need only the second command.

```sh
python benchmark.py
python annotation_budget.py
python -m unittest discover -s tests -p test_annotation_budget.py
```

[Implementation](../annotation_budget.py) · [Per-draw scores at 80, 400 and 800 reviews](../report/annotation_budget.csv) · [Tests](../tests/test_annotation_budget.py) · [Data and terms](../README.md#sources-and-terms)
