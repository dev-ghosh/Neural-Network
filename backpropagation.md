# Backpropagation (with a worked example)

> **Answer first:** Backpropagation computes the gradient of the loss with respect to **every weight and bias** in one backward sweep. It runs the forward pass, stores the intermediate values, then walks backward from the loss, applying the chain rule at each layer. The optimizer then uses those gradients to update the parameters.

---

## 1. The algorithm 

1. **Forward pass:** compute each layer's output and the loss. **Cache** the intermediate values.
2. **Start at the loss:** compute `dL/dŷ`.
3. **Go backward layer by layer:** at each layer, use the incoming gradient and the cached values to get
   - the gradient for that layer's weights and biases,
   - the gradient to pass to the previous layer.
4. **Update** the parameters with an optimizer. Repeat.

## 2. Worked example

**Network:** input `x = [1, 2]` → one hidden neuron (ReLU) → one linear output. Loss = `(ŷ − y)²`, target `y = 1.0`.

Parameters: `w1 = [0.5, 0.4]`, `b1 = 0.1`, `w2 = 0.6`, `b2 = −0.2`.

### Forward pass

```
z1 = 1×0.5 + 2×0.4 + 0.1 = 1.4
h  = ReLU(1.4)           = 1.4
ŷ  = 0.6×1.4 − 0.2       = 0.64
L  = (0.64 − 1)²         = 0.1296
```

### Backward pass (right to left)

| Step | Computation | Value |
|---|---|---|
| Loss → output | `dL/dŷ = 2(ŷ − y)` | −0.72 |
| Output weight | `dL/dw2 = dL/dŷ · h` | −1.008 |
| Output bias | `dL/db2 = dL/dŷ · 1` | −0.72 |
| Into hidden output | `dL/dh = dL/dŷ · w2` | −0.432 |
| Through ReLU | `dL/dz1 = dL/dh · 1` (z1 > 0, so ReLU' = 1) | −0.432 |
| Hidden weights | `dL/dw1 = dL/dz1 · x` | [−0.432, −0.864] |
| Hidden bias | `dL/db1 = dL/dz1 · 1` | −0.432 |

A numerical check (nudging each parameter) gives the same five numbers: −0.432, −0.864, −0.432, −1.008, −0.72 ✓.

### Update (learning rate 0.1)

```
w1: [0.5, 0.4] − 0.1×[−0.432, −0.864] = [0.5432, 0.4864]
b1: 0.1 − 0.1×(−0.432)               = 0.1432
w2: 0.6 − 0.1×(−1.008)               = 0.7008
b2: −0.2 − 0.1×(−0.72)               = −0.128
```

New forward pass: `ŷ = 1.0348`, `L = 0.0012`, down from `0.1296`. One step moved the prediction from 0.64 to about 1.03 (it slightly overshoots the target of 1.0, which is why learning rates matter).

## 3. Local gradient cheat sheet

| Operation | Backward rule |
|---|---|
| `z = w·x + b` | `dw = dz · x`, `db = dz`, `dx = dz · w` |
| ReLU | pass `dout` where input > 0, else 0 |
| Sigmoid | `dz = dout · a(1 − a)` |
| Sum / add | copy the gradient to each input |
| Multiply `a·b` | `da = dout · b`, `db = dout · a` |
| Softmax + cross-entropy | `dz = ŷ − y` |

## 4. Why cache the forward values?

The backward formulas use forward quantities (`x`, `h`, `z1`). Storing them avoids recomputation, and it is why training needs far more memory than inference.

## 5. Common mistakes

- **Wrong order:** gradients must flow in the reverse order of the forward pass.
- **Not caching** the values the backward pass needs.
- **Forgetting the activation's derivative** (e.g. skipping the ReLU gate).
- **Accumulating gradients across steps** by accident. Reset them each iteration.
- **Never checking:** compare with a numerical gradient on a tiny example.

**Related:** [chain rule](chain-rule.md) · [why matrices in backprop](why-matrices-in-backpropagation.md) · [gradient descent](gradient-descent.md)
