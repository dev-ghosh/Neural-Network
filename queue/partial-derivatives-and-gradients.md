# Partial derivatives and gradients

> **Answer first:** A **derivative** tells you how fast a function changes when you nudge its input. A **partial derivative** does the same for **one input of many**, holding the others fixed. The **gradient** is the vector of all partial derivatives. It points in the direction the function rises fastest, so we step in the **opposite** direction to reduce the loss.

---

## 1. The three ideas

| Concept | Meaning | Example |
|---|---|---|
| **Derivative** | Rate of change of `f(x)` with respect to `x` | `d(x²)/dx = 2x`, so at x = 3 the slope is 6 |
| **Partial derivative** | Rate of change of `f(x, y, …)` with respect to one variable, others held constant | `∂f/∂x` |
| **Gradient** | Vector of all partials: `∇f = [∂f/∂x, ∂f/∂y, …]` | Points toward steepest increase |

## 2. Worked example: `f(x, y) = x²y + y` at (2, 3)

```
f(2, 3) = 4·3 + 3 = 15

∂f/∂x = 2xy   = 2·2·3 = 12     (treat y as a constant)
∂f/∂y = x² + 1 = 4 + 1 = 5     (treat x as a constant)

gradient = [12, 5]
```

Interpretation: raising x slightly raises f at a rate of 12 per unit. Raising y raises f at a rate of 5 per unit.

**Step downhill** (learning rate 0.01): `(x, y) → (2 − 0.01·12, 3 − 0.01·5) = (1.88, 2.95)`. Then `f(1.88, 2.95) = 13.376`, which is down from 15.

## 3. Partial derivatives of a neuron

For `z = w₁x₁ + w₂x₂ + … + b`:

| Derivative | Value | Meaning |
|---|---|---|
| `∂z/∂wᵢ` | `xᵢ` | A weight's effect is scaled by its input |
| `∂z/∂b` | `1` | The bias adds directly |
| `∂z/∂xᵢ` | `wᵢ` | An input's effect is scaled by its weight (used to pass gradients backward) |

## 4. Why gradients matter in a neural network

- The loss depends on **every** weight and bias. The gradient says how much each one contributes to the error.
- Update rule: `parameter ← parameter − learning_rate × (∂loss/∂parameter)`.
- With millions of parameters you need millions of partials. **Backpropagation** computes them all in one backward pass using the chain rule.

## 5. Reading gradient values

| Gradient | Interpretation |
|---|---|
| Large positive | Increasing this parameter raises the loss a lot, so decrease it a lot |
| Large negative | Increasing this parameter lowers the loss a lot, so increase it |
| Near 0 | Flat spot: minimum, plateau or saddle point |

## 6. Checking your gradients numerically

A finite-difference estimate is a great debugging tool for backprop code:

```python
def numeric_grad(f, x, h=1e-6):
    return (f(x + h) - f(x - h)) / (2 * h)
```

For the example above it returns about 12.0000 for `∂f/∂x` and 5.0000 for `∂f/∂y`, matching the analytic values. Use it to test your backward pass, then switch it off because it is far too slow for training.

## 7. Common mistakes

- Moving **with** the gradient instead of against it (that increases the loss).
- Forgetting that a partial derivative holds the other variables fixed.
- Confusing the gradient (a vector) with a single derivative (a number).

**Related:** [chain rule](chain-rule.md) · [backpropagation](backpropagation.md) · [optimization in neural networks](optimization-in-neural-networks.md)
