# RMSprop optimiser

> **Answer first:** RMSprop gives every parameter its own step size by dividing the gradient by the **root of a moving average of recent squared gradients**. Parameters with consistently large gradients take smaller steps and those with small gradients take larger ones. Because it uses a *moving* average (not a running sum), the learning rate doesn't shrink to zero the way AdaGrad's does.

---

## 1. The algorithm

```
cache = ρ·cache + (1 − ρ)·g²
w     = w − lr · g / (√cache + ε)
```

| Hyperparameter | Typical default | Role |
|---|---|---|
| `lr` | 0.001 | Overall step size |
| `ρ` (rho / decay rate) | 0.9 | How quickly old squared gradients are forgotten |
| `ε` | 1e-7 to 1e-8 | Avoids division by zero |

RMSprop was proposed by Geoffrey Hinton in a lecture and was never formally published as a paper. It is nevertheless widely implemented.

## 2. Worked example: minimize `(w − 3)²` from `w = 0`

`lr = 0.1`, `ρ = 0.9`:

| t | g | cache | step | w |
|---|---|---|---|---|
| 1 | −6.0000 | 3.6000 | 0.3162 | 0.3162 |
| 2 | −5.3675 | 6.1211 | 0.2170 | 0.5332 |
| 3 | −4.9336 | 7.9430 | 0.1751 | 0.7082 |
| 4 | −4.5835 | 9.2496 | 0.1507 | 0.8589 |
| 5 | −4.2821 | 10.1583 | 0.1344 | 0.9933 |

Notes:

- The first step is `lr / √(1 − ρ)` = 3.16 × `lr`, because `cache` starts at 0 and only gets 10% of `g²`. Adam's bias correction removes this early overshoot.
- Step size is roughly `lr × g / (typical |g|)`, so it stays near `lr` regardless of the gradient's scale. This is normalization.

## 3. Why it helps

- **Different scales:** a parameter with gradients around 100 and another around 0.01 end up taking similar-sized steps.
- **Oscillation damping:** in a steep direction, large gradients inflate the cache and shrink the steps there.
- **No vanishing learning rate:** old gradients decay out of the average, so learning can continue.

## 4. Minimal code

```python
def rmsprop(w, grad, lr=0.1, rho=0.9, eps=1e-8, steps=100):
    cache = 0.0
    for _ in range(steps):
        g = grad(w)
        cache = rho * cache + (1 - rho) * g * g
        w -= lr * g / (np.sqrt(cache) + eps)
    return w
```

## 5. RMSprop vs neighbours

| | AdaGrad | **RMSprop** | Adam |
|---|---|---|---|
| Squared-gradient memory | Sum of all (never forgets) | Moving average | Moving average |
| Momentum | No | No (optional in some libraries) | Yes |
| Bias correction | No | No | Yes |
| Learning rate over time | Shrinks monotonically | Stays steady | Stays steady |

## 6. Pros and cons

| Pros | Cons |
|---|---|
| Fixes AdaGrad's vanishing learning rate | Needs `lr` tuning |
| Good for non-stationary problems and RNNs | No built-in momentum or bias correction |
| Simple, cheap | With constant `lr` it hovers near the minimum rather than landing exactly |

**Related:** [AdaGrad](adagrad-optimiser.md) · [Adam](adam-optimiser.md) · [optimisers overview](optimisers-overview.md)
