# Adam optimiser

> **Answer first:** Adam (**Ada**ptive **M**oment estimation) combines **momentum** (a running average of gradients) with **RMSprop-style scaling** (a running average of squared gradients), plus **bias correction** for the early steps. Each parameter gets its own adaptive step size, so it trains quickly with little tuning. It is the usual default optimiser.

---

## 1. The algorithm

At step `t`, with gradient `g`:

```
m = β1·m + (1 − β1)·g            # 1st moment: average gradient (momentum)
v = β2·v + (1 − β2)·g²           # 2nd moment: average squared gradient (scale)

m̂ = m / (1 − β1ᵗ)                # bias correction
v̂ = v / (1 − β2ᵗ)

w = w − lr · m̂ / (√v̂ + ε)
```

| Hyperparameter | Default | Role |
|---|---|---|
| `lr` | 0.001 | Overall step size |
| `β1` | 0.9 | Momentum decay |
| `β2` | 0.999 | Squared-gradient decay |
| `ε` | 1e-8 | Avoids division by zero |

`m` and `v` start at 0, which biases them toward 0 early on. Dividing by `(1 − βᵗ)` fixes that.

## 2. Worked example: minimize `(w − 3)²` from `w = 0`

(Using `lr = 0.1` so the movement is visible. The usual default is 0.001.)

| t | g | m | v | m̂ | v̂ | step | w |
|---|---|---|---|---|---|---|---|
| 1 | −6.0000 | −0.6000 | 0.0360 | −6.0000 | 36.000 | 0.1000 | 0.1000 |
| 2 | −5.8000 | −1.1200 | 0.0696 | −5.8947 | 34.819 | 0.0999 | 0.1999 |
| 3 | −5.6002 | −1.5680 | 0.1009 | −5.7861 | 33.666 | 0.0997 | 0.2996 |

Two things to notice:

1. **Bias correction at work:** at `t = 1`, raw `m = −0.6` is much smaller than the true gradient `−6`. Dividing by `1 − 0.9 = 0.1` restores `m̂ = −6`.
2. **The step is about `lr` each time** (about 0.1) however large the gradient. `m̂ / √v̂ ≈ ±1`, so Adam's step size is nearly independent of gradient scale, a major reason it is easy to use.

## 3. Minimal code

```python
def adam(w, grad, lr=0.1, b1=0.9, b2=0.999, eps=1e-8, steps=100):
    m = v = 0.0
    for t in range(1, steps + 1):
        g = grad(w)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        m_hat = m / (1 - b1 ** t)
        v_hat = v / (1 - b2 ** t)
        w -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return w
```

## 4. Pros and cons

| Pros | Cons |
|---|---|
| Works well with default settings | Can generalize slightly worse than tuned SGD in some tasks |
| Per-parameter adaptive steps | Keeps two extra values per parameter (more memory) |
| Handles noisy and sparse gradients | With a constant `lr`, it can hover around the minimum instead of settling |
| Fast early progress | Weight decay inside the gradient behaves differently (use **AdamW**) |

## 5. AdamW in one line

AdamW applies weight decay **directly to the weights** instead of mixing it into the gradient. It is the standard for training transformers.

## 6. Practical tips

- Start with `lr = 0.001` and the default betas.
- Pair with a learning-rate schedule (warmup then decay) for large models.
- If loss is unstable, lower `lr` before touching anything else.

**Related:** [momentum](momentum.md) · [RMSprop](rmsprop-optimiser.md) · [AdaGrad](adagrad-optimiser.md) · [optimisers overview](optimisers-overview.md)
