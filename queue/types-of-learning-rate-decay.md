# Types of learning-rate decay (schedules)

> **Answer first:** The common schedules are **time-based**, **step**, **exponential**, **polynomial/linear** and **cosine** decay. Others add **warmup**, **reduce-on-plateau** or **cyclical/one-cycle** behaviour. If you need one default: **warmup followed by cosine decay** for modern large models, **step or cosine decay** for SGD on vision models.

---

## 1. The main schedules

| Schedule | Formula (`lr₀` = initial rate, `t` = epoch) | Shape | Typical use |
|---|---|---|---|
| **Time-based (inverse)** | `lr₀ / (1 + k·t)` | Fast drop, long tail | Simple baseline |
| **Step decay** | `lr₀ · γ^floor(t / s)` | Staircase | Classic SGD training |
| **Exponential** | `lr₀ · γ^t` | Smooth geometric decline | General purpose |
| **Linear** | `lr₀ · (1 − t/T)` | Straight line to 0 | Fine-tuning, transformers |
| **Polynomial** | `lr₀ · (1 − t/T)^p` | Curved to 0 | Segmentation, BERT-style |
| **Cosine annealing** | `0.5 · lr₀ · (1 + cos(π·t/T))` | Slow start, fast middle, slow end | Modern default |

`T` = total epochs, `γ` = decay factor, `s` = step size in epochs, `k` = decay constant.

## 2. Values side by side

`lr₀ = 0.1`. Settings: time-based `k = 0.1`; step halves every 20 epochs; exponential `γ = 0.95`; cosine, linear and polynomial (power 2) over `T = 100`.

| Epoch | Time-based | Step | Exponential | Cosine | Linear | Poly (p=2) |
|---|---|---|---|---|---|---|
| 0 | 0.1000 | 0.1000 | 0.1000 | 0.1000 | 0.1000 | 0.1000 |
| 10 | 0.0500 | 0.1000 | 0.0599 | 0.0976 | 0.0900 | 0.0810 |
| 20 | 0.0333 | 0.0500 | 0.0358 | 0.0905 | 0.0800 | 0.0640 |
| 50 | 0.0167 | 0.0250 | 0.0077 | 0.0500 | 0.0500 | 0.0250 |
| 100 | 0.0091 | 0.0031 | 0.0006 | 0.0000 | 0.0000 | 0.0000 |

Reading the table: exponential falls fastest early, cosine stays high for longer and then drops, and step stays flat and then halves in jumps.

## 3. Add-ons and adaptive schedules

| Technique | What it does | Why |
|---|---|---|
| **Warmup** | Ramp the rate up from near 0 over the first few hundred or thousand steps | Avoids unstable early updates, common with Adam and transformers |
| **Reduce on plateau** | Cut the rate (e.g. ×0.1) when validation loss stops improving for N epochs | Reacts to the actual training, no fixed schedule |
| **Cosine with restarts** | Cosine decay, then jump back up and repeat | Escapes sharp minima, gives snapshot ensembles |
| **Cyclical / one-cycle** | Rise then fall in a single cycle (or repeat cycles) | Fast convergence ("super-convergence") |
| **Inverse square root** | `lr ∝ 1/√step` after warmup | Used in the original Transformer |

## 4. Minimal code

```python
import numpy as np

def step_decay(lr0, t, gamma=0.5, every=20): return lr0 * gamma ** (t // every)
def exp_decay(lr0, t, gamma=0.95):           return lr0 * gamma ** t
def linear_decay(lr0, t, T):                 return lr0 * (1 - t / T)
def cosine_decay(lr0, t, T):                 return 0.5 * lr0 * (1 + np.cos(np.pi * t / T))
```

## 5. How to choose

| Situation | Reasonable pick |
|---|---|
| Quick baseline | Time-based or exponential |
| Training an image model with SGD | Step or cosine |
| Transformers / LLMs | **Warmup + cosine** (or linear) |
| Unsure how long to train | **Reduce on plateau** |
| Short fine-tuning run | Linear decay to 0 |
| Want fast convergence with a fixed budget | One-cycle |

## 6. Practical tips

- Decide the schedule **after** picking a sensible starting `lr₀` (see the learning-rate note).
- Make the schedule length match your actual training length (`T`).
- Plot the learning rate versus steps once, to confirm it does what you intended.

**Related:** [learning-rate decay](learning-rate-decay.md) · [learning rate](learning-rate.md) · [validation data](validation-and-validation-data.md)
