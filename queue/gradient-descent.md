# Gradient descent optimiser

> **Answer first:** Gradient descent repeatedly moves each parameter a small step **against its gradient**: `w ← w − lr × gradient`. Since the gradient points uphill, stepping the opposite way lowers the loss. It is the foundation that every other optimiser builds on.

---

## 1. The update rule

```
w  ← w − lr × (∂L/∂w)
b  ← b − lr × (∂L/∂b)
```

`lr` (learning rate) controls the step size.

## 2. Three variants

| Variant | Gradient computed on | Pros | Cons |
|---|---|---|---|
| **Batch GD** | The entire dataset | Smooth, exact gradient | Slow per step, high memory |
| **Stochastic GD (SGD)** | One sample | Fast updates, can escape poor spots | Very noisy |
| **Mini-batch GD** | A small batch (32-512) | Balanced, GPU-friendly | Some noise |

In deep learning, "SGD" almost always means **mini-batch** gradient descent.

## 3. Worked example: fit `y = w·x + b`

Data: `(x=1, y=2)` and `(x=2, y=4)`. Start `w = 0`, `b = 0`. Loss = mean of `(ŷ − y)²`. Learning rate `0.1`.

```
Predictions: 0, 0            errors (ŷ − y): −2, −4
Loss = (4 + 16) / 2 = 10

dL/dw = mean(2·error·x) = (2·(−2)·1 + 2·(−4)·2) / 2 = −10
dL/db = mean(2·error)   = (2·(−2) + 2·(−4)) / 2     = −6

w = 0 − 0.1×(−10) = 1.0
b = 0 − 0.1×(−6)  = 0.6
```

After one step the predictions are 1.6 and 2.6 (targets 2 and 4), and the loss drops from **10 to 1.06**. Repeating moves `w → 2`, `b → 0`, the exact solution.

## 4. Minimal code

```python
def sgd(w, grad, lr=0.1, steps=100):
    for _ in range(steps):
        w -= lr * grad(w)
    return w

sgd(0.0, lambda w: 2 * (w - 3))   # → 3.0, the minimum of (w − 3)²
```

## 5. Strengths and weaknesses

| Strengths | Weaknesses |
|---|---|
| Simple, cheap, memory-light | Very sensitive to the learning rate |
| Well understood | Same step size for every parameter |
| Often generalizes well when tuned | Slow in narrow ravines (zig-zags) |
| | Can stall on plateaus and saddle points |

## 6. Typical problems and fixes

| Problem | Fix |
|---|---|
| Loss diverges or oscillates | Lower the learning rate |
| Training is painfully slow | Raise the learning rate, or add [momentum](momentum.md) |
| Different parameters need different step sizes | Use an adaptive optimiser ([RMSprop](rmsprop-optimiser.md), [Adam](adam-optimiser.md)) |
| Steps stay too big near the end | Add [learning-rate decay](learning-rate-decay.md) |

**Related:** [optimisers overview](optimisers-overview.md) · [learning rate](learning-rate.md) · [optimization in neural networks](optimization-in-neural-networks.md)
