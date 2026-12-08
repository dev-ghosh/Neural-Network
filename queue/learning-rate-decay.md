# Learning-rate decay in neural networks

> **Answer first:** Learning-rate decay **lowers the learning rate as training progresses**. Early on, big steps make fast progress. Later, small steps let the weights settle into a good minimum instead of bouncing around it. It is a cheap, widely used way to improve final accuracy and stability.

---

## 1. Why a constant learning rate isn't ideal

- **Early training:** you are far from a good solution, so large steps are efficient.
- **Late training:** you are near a minimum. Large steps overshoot, and the loss jitters around it (made worse by noisy mini-batch gradients).
- **Fix:** start big, then shrink the step. It is like walking fast toward a destination and slowing down as you reach the door.

## 2. The simplest form: time-based (inverse) decay

```
lr_t = lr₀ / (1 + decay × t)
```

With `lr₀ = 0.1` and `decay = 0.1`:

| Step / epoch `t` | 0 | 1 | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|---|---|
| `lr_t` | 0.1000 | 0.0909 | 0.0833 | 0.0667 | 0.0500 | 0.0333 | 0.0167 | 0.0091 |

The rate halves by `t = 10` and falls by roughly 10× by `t = 100`.

```python
def decayed_lr(lr0, decay, t):
    return lr0 / (1 + decay * t)
```

## 3. What you choose

| Setting | Meaning |
|---|---|
| **Initial rate `lr₀`** | Where training starts. Often the highest stable value |
| **Decay speed** | How fast the rate falls. Too fast: training stalls early. Too slow: little benefit |
| **Update unit** | Per **step** (iteration) or per **epoch** |
| **Floor** | Optional minimum learning rate |

## 4. When it helps most

- **SGD (with or without momentum):** it is very common here.
- **Adam and friends:** still help, especially for long runs and large models, usually with warmup plus decay.
- When the loss **plateaus or oscillates** late in training.

## 5. Common pitfalls

- **Decaying too aggressively:** the rate becomes so small that the model effectively stops learning before it converges.
- **Forgetting that adaptive optimisers already scale steps:** decay is still useful, but the effect differs.
- **Changing `lr₀` without revisiting the schedule:** the two work together.
- **Counting epochs vs steps inconsistently** between runs, which breaks comparisons.

## 6. Mental model

Decay is the learning-rate analogue of **annealing** in metallurgy. Start hot (large, exploratory steps), then cool gradually so the system settles into a stable state.

**Related:** [types of learning-rate decay](types-of-learning-rate-decay.md) · [learning rate](learning-rate.md) · [optimisers overview](optimisers-overview.md)
