# AdaGrad optimiser

> **Answer first:** AdaGrad (**Ada**ptive **Grad**ient) gives each parameter its own learning rate by dividing the gradient by the **root of the sum of all its past squared gradients**. Frequently updated parameters get smaller steps, and rarely updated ones keep larger steps. The catch: that sum only grows, so the effective learning rate **shrinks toward zero** over time.

---

## 1. The algorithm

```
cache = cache + g²
w     = w − lr · g / (√cache + ε)
```

| Hyperparameter | Typical default | Role |
|---|---|---|
| `lr` | about 0.01 | Base step size |
| `ε` | 1e-7 to 1e-8 | Avoids division by zero |

## 2. Worked example: minimize `(w − 3)²` from `w = 0`

`lr = 0.5`:

| t | g | cache | effective lr (`lr/√cache`) | step | w |
|---|---|---|---|---|---|
| 1 | −6.0000 | 36.00 | 0.0833 | 0.5000 | 0.5000 |
| 2 | −5.0000 | 61.00 | 0.0640 | 0.3201 | 0.8201 |
| 3 | −4.3598 | 80.01 | 0.0559 | 0.2437 | 1.0638 |
| 4 | −3.8724 | 95.00 | 0.0513 | 0.1986 | 1.2624 |
| 5 | −3.4751 | 107.08 | 0.0483 | 0.1679 | 1.4304 |
| 6 | −3.1393 | 116.93 | 0.0462 | 0.1452 | 1.5755 |

- The first step is always `lr` in size, since `g / √(g²) = ±1`.
- The effective learning rate falls every step (0.083 → 0.046), because `cache` only grows.
- After six steps `w` is only 1.58, with the target at 3. Steps keep shrinking even though we are still far away.

## 3. Why it was invented

Some features appear rarely (e.g. rare words in text). Their parameters get few updates, so a single global learning rate treats them too cautiously. AdaGrad's per-parameter scaling gives rarely updated parameters bigger steps.

## 4. Minimal code

```python
def adagrad(w, grad, lr=0.5, eps=1e-8, steps=100):
    cache = 0.0
    for _ in range(steps):
        g = grad(w)
        cache += g * g
        w -= lr * g / (np.sqrt(cache) + eps)
    return w
```

## 5. Pros and cons

| Pros | Cons |
|---|---|
| No manual per-parameter tuning | Learning rate decays monotonically and can stall before reaching a good solution |
| Great for sparse data | Usually too aggressive for deep networks |
| Little tuning needed for `lr` | Largely superseded by RMSprop and Adam |
| Built-in decay behaviour | |

## 6. How it led to RMSprop and Adam

AdaGrad's flaw is the ever-growing sum. **RMSprop** replaces the sum with a moving average so old gradients fade, and **Adam** adds momentum and bias correction on top.

## 7. When to still use it

- Sparse problems (NLP with rare tokens, recommender-style features).
- Convex problems and short training runs.
- As a learning exercise: it is the simplest adaptive optimiser.

**Related:** [RMSprop](rmsprop-optimiser.md) · [Adam](adam-optimiser.md) · [optimisers overview](optimisers-overview.md)
