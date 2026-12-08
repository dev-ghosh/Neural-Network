# Generalisation (with an example)

> **Answer first:** Generalisation is a model's ability to perform well on **new, unseen data**, not just on the examples it trained on. It is the real goal of machine learning. You measure it with the **generalisation gap**: how much worse the model does on unseen data than on its training data.

---

## 1. Plain-language example

Two students prepare for an exam:

- **Student A memorizes last year's exact questions and answers.** Perfect on old papers, lost when the questions change. *Poor generalisation.*
- **Student B understands the underlying concepts.** Slightly less perfect on old papers, but does well on any new paper. *Good generalisation.*

A good model behaves like student B.

## 2. Measuring it

```
generalisation gap = error on unseen data − error on training data
```

| Training error | Unseen-data error | Gap | Interpretation |
|---|---|---|---|
| Low | Low | Small | **Good generalisation** |
| Very low | High | Large | Overfitting: memorized |
| High | High | Small | Underfitting: didn't learn enough |

## 3. A numerical example

Setup: 10 noisy training points from `y = sin(2πx)` (noise standard deviation 0.2, so the best possible error is about 0.04). Polynomials of different degrees were fit, and error was measured on 200 fresh points. Values are medians over 500 random draws:

| Polynomial degree | Training error (MSE) | Unseen error (MSE) | Gap | Verdict |
|---|---|---|---|---|
| 1 | 0.2968 | 0.2652 | −0.03 | Too simple |
| **3** | **0.0272** | **0.0572** | **0.030** | **Generalises well** |
| 9 | **0.0000** | 0.1798 | **0.180** | Memorized the noise |

The degree-9 polynomial passes through every training point (error 0.0000) but is about three times worse on new data than the degree-3 model. **Lower training error does not mean better generalisation.**

## 4. What drives generalisation

| Factor | Effect |
|---|---|
| **Amount of data** | More data makes memorization harder and patterns clearer |
| **Data quality and coverage** | Representative, clean, diverse data helps |
| **Model capacity** | Too small underfits, too large can overfit |
| **Regularisation** | Penalties and dropout limit overfitting |
| **Training duration** | Too long can overfit (use early stopping) |
| **Same distribution** | Generalisation assumes new data resembles training data |

## 5. How to improve it

1. Get **more (and more varied) data**, or use **data augmentation**.
2. Add **regularisation** (L2, dropout).
3. Use **early stopping** based on validation loss.
4. **Simplify the model**, or match its size to the data.
5. **Ensemble** several models.
6. **Measure honestly** with held-out validation and test sets, or [k-fold cross-validation](k-fold-cross-validation.md).

## 6. Important caveat: distribution shift

A model that generalises on its test set can still fail when real-world data changes (new users, new camera, new season). Test data only certifies performance on data *like itself*. Monitor models after deployment.

**Related:** [overfitting](overfitting.md) · [underfitting vs overfitting](underfitting-and-overfitting-difference.md) · [test data](testing-and-test-data.md) · [regularisation](regularisation.md)
