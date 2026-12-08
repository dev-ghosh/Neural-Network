# Overfitting (with examples in neural networks)

> **Answer first:** Overfitting happens when a model **learns the noise and quirks of the training data instead of the real pattern**. It scores very well on training data but poorly on new data. The tell-tale sign: **training error keeps falling while validation error stalls or rises**.

---

## 1. Example 1: a network trained too long

A small network (1 input, 40 tanh neurons, 1 output) was trained for these notes on 15 noisy points from a sine curve, with 100 held-out validation points (one run):

| Epoch | Training loss | Validation loss |
|---|---|---|
| 100 | 0.0788 | 0.2071 |
| 2,000 | 0.0458 | 0.0990 |
| 5,000 | 0.0426 | 0.0999 |
| 10,000 | 0.0410 | 0.1092 |
| 20,000 | 0.0350 | **0.2547** |

Training loss improves all the way, while validation loss reaches its best (0.0925 near epoch 2,700) and then **more than doubles**. After that point the network is memorizing the 15 training points, including their noise.

## 2. Example 2: a model that is too flexible

Fit 10 noisy points from `y = sin(2πx)` (noise 0.2, so the best achievable error is about 0.04). Medians over 500 random draws:

| Polynomial degree | Training error | Error on new data |
|---|---|---|
| 3 | 0.0272 | **0.0572** |
| 9 | **0.0000** | 0.1798 |

Degree 9 has enough freedom to pass through all 10 points exactly, wiggling between them. It looks perfect on training data and is about 3× worse on new data than the simpler model.

## 3. How to recognise it

| Signal | Meaning |
|---|---|
| Large gap between training and validation accuracy/loss | Classic overfitting |
| Validation loss rising while training loss falls | Training too long |
| Excellent training score, mediocre test score | Memorization |
| Very large model, small dataset | High risk |
| Predictions change wildly with small input changes | Model is too sensitive |

## 4. Why it happens

- **Too much capacity** for the amount of data (too many layers or neurons).
- **Too little data**, or data that is not diverse.
- **Training for too long.**
- **Noisy labels** that the model dutifully memorizes.
- **No regularisation.**

Large networks can even memorize completely random labels, which shows they have the capacity to memorize rather than learn.

## 5. How to fix or prevent it

| Remedy | How it helps |
|---|---|
| **More data / augmentation** | Harder to memorize, clearer pattern |
| **Early stopping** | Stop at the validation-loss minimum |
| **L1 / L2 regularisation** | Keeps weights small |
| **Dropout** | Prevents reliance on specific neurons |
| **Smaller model** | Less capacity to memorize |
| **Cross-validation** | Detects overfitting reliably, especially on small data |
| **Ensembling** | Averages out individual models' quirks |
| **Better, cleaner labels** | Less noise to memorize |

## 6. Debug flow

1. Plot training and validation loss per epoch.
2. If they diverge, apply the fixes above, **one at a time**, re-checking validation loss.
3. If more regularisation drives both curves up, you've gone too far toward [underfitting](underfitting-and-overfitting-difference.md).

**Related:** [underfitting and the difference](underfitting-and-overfitting-difference.md) · [generalisation](generalisation.md) · [regularisation](regularisation.md) · [validation data](validation-and-validation-data.md)
