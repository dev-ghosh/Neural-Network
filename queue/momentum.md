# Momentum: what it is and why it is used

> **Answer first:** Momentum makes the update depend on a **running average of past gradients** instead of only the current one. Like a ball rolling downhill, it builds speed in directions that keep pointing the same way and damps back-and-forth wobble. The result is faster, smoother training than plain gradient descent.

---

## 1. The update rule

```
v = μ·v − lr·g        # velocity: a decaying memory of past steps
w = w + v
```

| Symbol | Meaning | Typical value |
|---|---|---|
| `g` | Current gradient | |
| `v` | Velocity (starts at 0) | |
| `μ` (momentum) | How much of the previous velocity to keep | **0.9** (range 0.5 to 0.99) |
| `lr` | Learning rate | |

With `μ = 0`, this is plain gradient descent.

## 2. Worked example: minimize `(w − 3)²` from `w = 0`

`lr = 0.02`. Goal: first get within 0.01 of `w = 3`.

| Method | Steps needed |
|---|---|
| Plain gradient descent (`μ = 0`) | **140** |
| Momentum (`μ = 0.9`) | **56** |

First eight positions with momentum: `0.12 → 0.34 → 0.65 → 1.02 → 1.43 → 1.87 → 2.30 → 2.72`.
The steps grow at first (0.12, 0.22, 0.31, 0.37 …) because consistent gradients keep adding to the velocity. The cost: momentum **overshoots**. Here `w` swings past the target to about 4.31 (around step 15) and then oscillates back, first landing within 0.01 of 3 at step 56 (`w ≈ 3.0035`). Plain gradient descent never overshoots on this curve, it is just slower.

## 3. Why it is used

| Benefit | Explanation |
|---|---|
| **Faster along consistent directions** | Repeated pushes the same way accumulate. With `μ = 0.9`, the effective step can reach up to `lr / (1 − μ)`, about 10× `lr` |
| **Less zig-zag across narrow valleys** | Gradients pointing in opposite directions across the valley partially cancel in the running average |
| **Helps cross plateaus and shallow bumps** | Built-up velocity carries the parameters through flat or noisy regions |
| **Smooths noisy mini-batch gradients** | Averages over several recent batches |

## 4. Intuition

- **Plain GD:** a hiker who stops and re-checks the slope every step.
- **Momentum:** a heavy ball that keeps rolling in the direction it was going, nudged by the current slope.

## 5. Trade-offs

- **Overshoot:** too high `μ` can swing past the minimum and oscillate.
- **Interacts with `lr`:** with momentum, the effective step is larger, so you may need a smaller `lr`.
- **One extra value per parameter** (the velocity), so a little more memory.

## 6. Nesterov momentum (one-liner)

Nesterov momentum computes the gradient at the "look-ahead" position (where momentum is about to take you), which often corrects overshoot a bit sooner.

## 7. Minimal code

```python
def momentum(w, grad, lr=0.02, mu=0.9, steps=100):
    v = 0.0
    for _ in range(steps):
        v = mu * v - lr * grad(w)
        w += v
    return w
```

## 8. Where it appears

SGD with momentum is a staple on its own. Adam's first moment (`m`) **is** a momentum term.

**Related:** [gradient descent](gradient-descent.md) · [Adam](adam-optimiser.md) · [optimisers overview](optimisers-overview.md)
