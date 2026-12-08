# Validation and validation data in neural networks

> **Answer first:** **Validation data** is held-out data you evaluate on **during development** to tune hyperparameters, compare models and decide **when to stop training**. The model never trains on it. It is your stand-in for "unseen data" while you work, so the final **test set** can stay untouched.

---

## 1. What it is used for

| Use | Example |
|---|---|
| **Hyperparameter tuning** | Learning rate, layer sizes, regularization strength, batch size |
| **Model selection** | Compare architecture A against architecture B |
| **Early stopping** | Stop when validation loss stops improving |
| **Spotting overfitting** | Training loss keeps falling while validation loss rises |

## 2. Training vs validation vs test

| | Training | Validation | Test |
|---|---|---|---|
| Updates weights? | Yes | No | No |
| Guides your decisions? | n/a | Yes | No |
| Used how often? | Every step | Every epoch or so | Once, at the end |
| Question it answers | "Is it learning?" | "Which settings generalize best?" | "How good is the final model?" |

## 3. A real example: early stopping

A small network (1 input, 40 tanh hidden neurons, 1 output) was trained for these notes on 15 noisy points of a sine curve, with 100 separate validation points (Adam, learning rate 0.01, full batch; one run):

| Epoch | Training loss | Validation loss |
|---|---|---|
| 100 | 0.0788 | 0.2071 |
| 500 | 0.0523 | 0.1767 |
| 1,000 | 0.0523 | 0.1387 |
| 2,000 | 0.0458 | 0.0990 |
| 5,000 | 0.0426 | 0.0999 |
| 10,000 | 0.0410 | 0.1092 |
| 20,000 | 0.0350 | **0.2547** |

**Training loss keeps falling, while validation loss bottoms out (best value 0.0925 around epoch 2,700) and then climbs.** The training loss alone would have told you "keep going". Validation data shows you when to stop and keep the weights from the best epoch.

## 4. Early stopping recipe

```
best_val = infinity; patience = 20; wait = 0
for each epoch:
    train one epoch
    val_loss = evaluate(validation data)
    if val_loss < best_val: best_val = val_loss; save weights; wait = 0
    else: wait += 1
    if wait >= patience: stop; restore the saved weights
```

`patience` stops you from quitting on a single noisy epoch.

## 5. Getting a validation set

- **Hold-out split:** carve out 10-20% of the training data. Simple, standard for large datasets.
- **Cross-validation:** rotate the validation role across folds ([k-fold](k-fold-cross-validation.md)). Better for small datasets.
- **Keep the same distribution** as the test data. For time series, validate on the period after training.
- **Scale using training statistics only** to avoid leakage.

## 6. Risks

- **Overfitting to the validation set:** run hundreds of experiments and pick the best, and you start fitting its quirks. Its score becomes optimistic, which is why the test set exists.
- **Too small:** a tiny validation set gives noisy comparisons.
- **Mismatched distribution:** tuning on validation that doesn't resemble real data misleads you.

## 7. Takeaway

> Train on training data, **decide** with validation data, **report** with test data.

**Related:** [test data](testing-and-test-data.md) · [k-fold cross-validation](k-fold-cross-validation.md) · [overfitting](overfitting.md) · [generalisation](generalisation.md)
