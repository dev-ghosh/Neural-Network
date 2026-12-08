# Testing and test data in neural networks

> **Answer first:** **Test data** is a slice of labelled data that the model **never sees during training or tuning**. You use it **once, at the very end**, to get an honest estimate of how the model will perform on new data. If you tune against it, it stops being a test and your estimate becomes optimistic.

---

## 1. Where test data fits

| Split | Used for | Seen by the model when learning weights? | How often evaluated |
|---|---|---|---|
| **Training** | Learning weights and biases | Yes | Constantly |
| **Validation** | Tuning hyperparameters, early stopping | No | Often |
| **Test** | Final, unbiased performance report | **No, never** | **Once** |

## 2. Typical split

| Dataset size | Common split (train / val / test) |
|---|---|
| Small (thousands) | 70 / 15 / 15, or use [k-fold CV](k-fold-cross-validation.md) for the model and keep a test set aside |
| Medium | 80 / 10 / 10 |
| Very large (millions) | 98 / 1 / 1 is enough, since 1% is still a big sample |

Example: 10,000 labelled samples → 8,000 train, 1,000 validation, 1,000 test.

## 3. How to read the result

| Train score | Test score | Meaning |
|---|---|---|
| 99% | 70% | [Overfitting](overfitting.md): memorized training data |
| 65% | 64% | [Underfitting](underfitting-and-overfitting-difference.md): both low |
| 92% | 90% | Healthy: small gap, good performance |

## 4. Rules for a trustworthy test set

1. **Split first.** Split before any preprocessing, scaling or feature selection.
2. **Never tune on it.** If you change the model after seeing test results, move that data to validation and get a fresh test set.
3. **Use it once.** Each extra peek leaks information.
4. **Keep it representative.** It should look like the data the model will meet in the real world (same distribution, classes and conditions).
5. **Stratify when classes are imbalanced**, so each split keeps the same class proportions.
6. **For time-ordered data, split chronologically** (train on the past, test on the future), never randomly.

## 5. Data leakage: the silent killer

| Leak | Example | Fix |
|---|---|---|
| **Preprocessing leakage** | Computing normalization mean/std on the full dataset before splitting | Fit the scaler on the training set only, then apply it to the others |
| **Duplicate leakage** | Same record (or near-duplicate image) in train and test | Deduplicate before splitting |
| **Group leakage** | Same patient or user in both train and test | Split by group |
| **Time leakage** | Using future information to predict the past | Chronological split |

## 6. How reliable is the number?

A small test set gives a noisy score. With 100 test samples and 90% accuracy, the standard error is about `√(0.9 × 0.1 / 100) = 3%`, so the true accuracy could plausibly be 84-96%. Larger test sets give tighter estimates.

## 7. Metrics to report

Accuracy alone can mislead on imbalanced data. Also consider precision, recall, F1, AUC (classification) or MAE/RMSE (regression), chosen to match the real cost of mistakes.

**Related:** [validation data](validation-and-validation-data.md) · [generalisation](generalisation.md) · [overfitting](overfitting.md)
