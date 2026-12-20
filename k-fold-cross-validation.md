# K-fold cross-validation (with an example, and why it is used)

> **Answer first:** K-fold cross-validation splits your data into `k` equal parts (**folds**). It trains `k` times, each time holding out a different fold for validation and training on the rest, then **averages the `k` scores**. Every sample gets used for both training and validation, which gives a **more reliable performance estimate than a single split**, especially on small datasets.

---

## 1. Procedure

1. Shuffle (unless time-ordered) and split the data into `k` folds.
2. For each fold `i = 1 … k`:
   - Validate on fold `i`.
   - Train a fresh model on the other `k − 1` folds.
   - Record the score.
3. Report the **mean ± standard deviation** of the `k` scores.
4. After choosing settings, **retrain once on all the data** for the final model.

## 2. Example: 10 samples, k = 5

Samples are numbered 0-9. Each fold has 2 samples:

| Round | Validation samples | Training samples |
|---|---|---|
| 1 | 0, 1 | 2, 3, 4, 5, 6, 7, 8, 9 |
| 2 | 2, 3 | 0, 1, 4, 5, 6, 7, 8, 9 |
| 3 | 4, 5 | 0, 1, 2, 3, 6, 7, 8, 9 |
| 4 | 6, 7 | 0, 1, 2, 3, 4, 5, 8, 9 |
| 5 | 8, 9 | 0, 1, 2, 3, 4, 5, 6, 7 |

Every sample is validated exactly once and used for training four times.

Suppose the five validation accuracies are (illustrative numbers) `0.82, 0.78, 0.85, 0.80, 0.75`:

```
mean = 0.80        standard deviation (sample) = 0.038
report: accuracy = 0.80 ± 0.04
```

A single split might have given 0.75 or 0.85 by luck. The average and spread show how stable the model is.

## 3. Why use it

| Benefit | Explanation |
|---|---|
| **Uses all the data** | Important when data is scarce, since nothing is permanently wasted on validation |
| **More reliable estimate** | Averages out the luck of any one split |
| **Shows variability** | The standard deviation tells you how sensitive the model is to the data |
| **Better model and hyperparameter choice** | Compare settings on the same `k` folds |
| **Reduces overfitting to one validation set** | No single lucky or unlucky split decides |

## 4. Choosing k

| k | Trade-off |
|---|---|
| **5 or 10** | Standard defaults, a good balance of bias, variance and cost |
| Small (2-3) | Cheap, but each model trains on less data (pessimistic estimate) |
| Large (e.g. 20) | Less biased, more expensive, higher variance between folds |
| **k = n** (leave-one-out) | Almost all data per model, but very costly |

## 5. Variants

| Variant | Use when |
|---|---|
| **Stratified k-fold** | Classification with imbalanced classes: keeps class proportions in every fold |
| **Repeated k-fold** | You want a steadier estimate: repeat with different shuffles |
| **Group k-fold** | Samples come in groups (patients, users): keep each group in one fold |
| **Time-series split** | Ordered data: train on the past, validate on the future, no shuffling |
| **Leave-one-out** | Very small datasets |

## 6. Code

```python
import numpy as np
from sklearn.model_selection import KFold

kf = KFold(n_splits=5, shuffle=True, random_state=0)
scores = []
for train_idx, val_idx in kf.split(X):
    model = make_model()                      # a fresh, untrained model each time
    model.fit(X[train_idx], y[train_idx])
    scores.append(model.score(X[val_idx], y[val_idx]))

print(np.mean(scores), np.std(scores))
```

## 7. Limitations and pitfalls

- **Cost:** `k` training runs. For large deep-learning models and big datasets, a single validation split is usually used instead.
- **Leakage:** do scaling, feature selection and augmentation **inside each fold** (fit on the training part only).
- **Don't shuffle time series.**
- **A fresh model per fold:** never carry weights from one fold into the next.
- **Keep a test set aside** if you will tune a lot. CV scores used for tuning become optimistic.

**Related:** [validation data](validation-and-validation-data.md) · [test data](testing-and-test-data.md) · [generalisation](generalisation.md)
