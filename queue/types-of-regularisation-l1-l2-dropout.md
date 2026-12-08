# Types of regularisation: L1, L2 and dropout

> **Answer first:** **L2** shrinks all weights smoothly toward zero. **L1** pushes many weights to exactly zero (sparsity). **Dropout** randomly switches off neurons during training so the network can't rely on any single one. L2 and dropout are the everyday choices in deep learning. L1 is used when you want sparse or selected features.

---

## 1. Comparison

| | **L1 (lasso)** | **L2 (ridge / weight decay)** | **Dropout** |
|---|---|---|---|
| **What it does** | Penalizes the sum of absolute weights | Penalizes the sum of squared weights | Randomly zeroes neuron outputs during training |
| **Added to the loss** | `λ · Σ\|w\|` | `λ · Σ w²` | Nothing (it changes the forward pass) |
| **Gradient on `w`** | `λ · sign(w)` | `2λ · w` | Passes only through active neurons |
| **Effect on weights** | Many become **exactly 0** | All shrink, rarely exactly 0 | Spreads reliance across neurons |
| **Result** | Sparse model, feature selection | Small, smooth weights | Ensemble-like robustness |
| **Hyperparameter** | `λ` | `λ` | drop rate `p` (e.g. 0.2 to 0.5) |
| **Active at test time?** | Same weights used | Same weights used | **Off** |

## 2. L1 vs L2: how the gradients behave

Take `w = [0.8, −0.5, 0.0, 2.0]` with `λ = 0.01`. The penalty gradient added each step:

| Weight | L2 gradient `2λw` | L1 gradient `λ·sign(w)` |
|---|---|---|
| 0.8 | 0.016 | 0.010 |
| −0.5 | −0.010 | −0.010 |
| 0.0 | 0.000 | 0.000 |
| 2.0 | 0.040 | 0.010 |

- **L2's pull is proportional to the weight**: it shrinks big weights hard and small weights gently, so they approach 0 but rarely reach it.
- **L1's pull is constant** in size. Small weights get pushed all the way to 0 and stay there, giving **sparse** solutions.

## 3. Dropout in detail

During training, each neuron's output is zeroed with probability `p`. The survivors are scaled by `1/(1 − p)` so the expected value is unchanged (**inverted dropout**).

Example: activations `[1, 2, 3, 4]`, `p = 0.5`, mask `[1, 0, 1, 0]`:

```
[1, 2, 3, 4] × [1, 0, 1, 0] / (1 − 0.5) = [2, 0, 6, 0]
```

Averaged over many random masks, the result returns to about `[1.0, 2.0, 3.0, 4.0]`, so the layer's output is correct **on average**.

```python
def dropout(a, rate, training=True, rng=np.random.default_rng(0)):
    if not training:
        return a                                   # no dropout at test time
    mask = (rng.random(a.shape) >= rate) / (1 - rate)
    return a * mask
```

**Why it works:** each step trains a different random "thinned" sub-network, so neurons can't co-adapt and depend on specific partners. It acts like averaging many networks.

**At test time:** dropout is turned **off**, and all neurons are used. Because of the `1/(1 − p)` scaling during training, no extra rescaling is needed.

## 4. Other useful regularisers

| Method | Idea |
|---|---|
| **Elastic net** | L1 + L2 together |
| **Early stopping** | Stop when validation loss starts rising |
| **Data augmentation** | Create varied training examples (flips, crops, noise) |
| **Weight decay (AdamW)** | L2-style shrinkage applied directly to the weights, decoupled from the gradient |
| **Label smoothing** | Soften hard 0/1 targets |
| **Batch normalization** | Can have a mild regularising side effect |

## 5. Choosing

| Goal | Pick |
|---|---|
| Default for general networks | **L2 / weight decay**, plus **dropout** if overfitting persists |
| Want a sparse model or feature selection | **L1** (or elastic net) |
| Large fully connected layers | **Dropout** (0.2 to 0.5) |
| Small dataset | Combine augmentation, L2 and early stopping |

## 6. Common mistakes

- Leaving dropout **on** during evaluation.
- Setting `λ` or the drop rate so high that the model underfits.
- Applying dropout to the output layer.
- Penalizing biases (usually only weights are penalized).

**Related:** [regularisation](regularisation.md) · [overfitting](overfitting.md) · [validation data](validation-and-validation-data.md)
