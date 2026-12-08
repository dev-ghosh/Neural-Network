# Learning rate: what it is and what it does (with an example)

> **Answer first:** The learning rate (`lr`) is the **step size** of each weight update: `w ← w − lr × gradient`. Too small and training crawls. Too large and it overshoots, oscillates or blows up. It is usually the **single most important hyperparameter**.

---

## 1. What it does

The gradient tells you the *direction* to move. The learning rate decides *how far*:

```
w_new = w_old − lr × gradient
```

## 2. Worked example: minimize `f(w) = w²`

Gradient is `2w`, so each step gives `w ← w − lr·2w = w·(1 − 2·lr)`. Start at `w = 5`, run 10 steps:

| lr | First few values of w | w after 10 steps | Verdict |
|---|---|---|---|
| 0.01 | 5, 4.90, 4.80, 4.71 … | 4.0854 | **Too small**: barely moved |
| 0.1 | 5, 4.0, 3.2, 2.56 … | 0.5369 | **Good**: steady, smooth progress |
| 0.5 | 5, **0**, 0, 0 … | 0.0000 | Perfect here (lucky), but it only works for this curvature |
| 0.9 | 5, −4.0, 3.2, −2.56 … | 0.5369 | **Oscillates** across the minimum, still shrinking |
| 1.0 | 5, −5, 5, −5 … | 5.0000 | **Stuck**: bounces forever |
| 1.1 | 5, −6, 7.2, −8.64 … | 30.96 | **Diverges**: gets worse each step |

For this function the rule is simple: each step multiplies `w` by `(1 − 2·lr)`. If that factor's magnitude is below 1 (lr < 1), `w` shrinks toward 0. At 1 it bounces. Above 1 it explodes. Real networks have the same behaviour, with the safe limit depending on the loss surface's steepest curvature.

## 3. Signs your learning rate is wrong

| Symptom | Likely cause |
|---|---|
| Loss becomes `NaN` or `inf` | `lr` far too high |
| Loss jumps up and down wildly | `lr` too high |
| Loss decreases extremely slowly | `lr` too low |
| Loss falls, then stalls early above a good value | `lr` too low, or decay too aggressive |
| Training loss improves but fluctuates late | Add decay or lower `lr` |

## 4. How to choose it

1. **Start from common defaults:** Adam about `1e-3`, SGD about `0.01` to `0.1` (with momentum 0.9).
2. **Try powers of ten** (`1e-1, 1e-2, 1e-3, 1e-4`) for a few epochs each.
3. **Learning-rate range test:** raise `lr` exponentially during a short run and pick a value just before the loss starts to rise.
4. **Add a schedule** (warmup, decay) once the base value works.
5. **Re-tune** if you change batch size or optimiser (larger batches often tolerate a larger `lr`).

## 5. Learning rate vs related ideas

| Concept | Relationship |
|---|---|
| **Optimiser** | Adaptive optimisers (Adam, RMSprop) rescale steps, but `lr` still sets the overall size |
| **Momentum** | Effectively amplifies the step, so you may need a lower `lr` |
| **Decay / schedule** | Changes `lr` over time |
| **Batch size** | Interacts with how noisy and how large a step you can take |

## 6. One-line takeaway

> Tune the learning rate first. If training is unstable or slow, it is the first suspect.

**Related:** [gradient descent](gradient-descent.md) · [learning-rate decay](learning-rate-decay.md) · [types of decay](types-of-learning-rate-decay.md) · [optimisers overview](optimisers-overview.md)
