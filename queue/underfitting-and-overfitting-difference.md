# Underfitting, and how it differs from overfitting

> **Answer first:** **Underfitting** means the model is **too simple or too little trained** to capture the pattern, so it performs poorly on **both training and new data**. **Overfitting** is the opposite: great on training data, poor on new data. The goal is the sweet spot in between ("just right"), where both errors are low and close together.

---

## 1. Definitions

- **Underfitting (high bias):** the model can't represent the real relationship. It is wrong everywhere, systematically.
- **Overfitting (high variance):** the model fits training noise. It is right on training data and unreliable elsewhere.
- **Good fit:** captures the pattern, ignores the noise.

## 2. One experiment, three outcomes

Fit polynomials of different degrees to 10 noisy points from `y = sin(2πx)` (noise standard deviation 0.2, so the best possible error is about 0.04). Medians over 500 random draws, error measured on 200 fresh points:

| Degree | Training error | Error on new data | Diagnosis |
|---|---|---|---|
| 0 (flat line) | 0.4876 | 0.5404 | **Underfit**: both high |
| 1 (straight line) | 0.2968 | 0.2652 | **Underfit**: both high |
| **3** | **0.0272** | **0.0572** | **Good fit**: both low, small gap |
| 5 | 0.0133 | 0.0573 | Good fit (starting to reach for noise) |
| 9 | **0.0000** | 0.1798 | **Overfit**: perfect on train, bad on new |

A straight line can't bend like a sine wave, so it fails even on its own training points. The degree-9 curve bends too much and chases noise.

## 3. Side-by-side comparison

| | **Underfitting** | **Good fit** | **Overfitting** |
|---|---|---|---|
| Training error | **High** | Low | **Very low** |
| Validation/test error | **High** | Low | **High** |
| Gap between them | Small | Small | **Large** |
| Model complexity | Too low | Appropriate | Too high |
| Bias / variance | High bias, low variance | Balanced | Low bias, high variance |
| Typical cause | Tiny model, too few epochs, over-regularised | Right-sized model and data | Big model, little data, long training |
| Learning curves | Both curves high and flat | Both low, close | Training low, validation high or rising |
| Main fix direction | **More capacity / training** | Keep it | **More constraint / data** |

## 4. Diagnosing from two numbers

| Training | Validation | Verdict |
|---|---|---|
| Bad | Bad | Underfitting |
| Great | Bad | Overfitting |
| Good | Good | Healthy |
| Bad | Better than training | Check for a bug, leakage, or dropout active only during training |

## 5. Fixing underfitting

| Remedy | Why it helps |
|---|---|
| **Bigger model** (more layers or neurons) | More capacity |
| **Train longer** | Gives the optimiser time to converge |
| **Reduce regularisation** | Weaker penalties or dropout |
| **Better features** | Give the model the information it needs |
| **Fix the learning rate** | Too low crawls, too high never settles |
| **Scale/normalize inputs** | Makes optimisation easier |
| **Switch architecture** | Linear models can't fit non-linear data |

## 6. Bias-variance trade-off in one picture

```
error
  │\                         /   ← validation error
  │ \_                     _/
  │   \___           ____/
  │       \_________/   ← sweet spot
  │ training error keeps falling →
  └──────────────────────────────▶ model complexity
   underfit       good        overfit
```

As complexity grows, training error keeps dropping, but validation error falls and then rises. You want the bottom of the validation curve.

## 7. Practical workflow

1. Start with a model slightly **bigger** than you think you need (so it can fit).
2. If training error is high: fix underfitting first.
3. Once training error is low, if validation error is high: fix overfitting (data, regularisation, early stopping).
4. Iterate, judging each change on **validation** data.

**Related:** [overfitting](overfitting.md) · [generalisation](generalisation.md) · [regularisation](regularisation.md) · [validation data](validation-and-validation-data.md)
