# The chain rule (with examples)

> **Answer first:** The chain rule gives the derivative of a **composition** of functions: multiply the derivatives of each link. If `y` depends on `u` and `u` depends on `x`, then `dy/dx = (dy/du) × (du/dx)`. A neural network is a long chain of functions, so **backpropagation is the chain rule applied layer by layer**.

---

## 1. The rule

```
y = f(u),  u = g(x)   →   dy/dx = (dy/du) · (du/dx)
```

Intuition: if `u` changes 3× as fast as `x`, and `y` changes 10× as fast as `u`, then `y` changes 30× as fast as `x`.

## 2. Example 1: a plain function

`y = (3x + 2)²` at `x = 1`.

```
u = 3x + 2 = 5          y = u² = 25
dy/du = 2u = 10         du/dx = 3
dy/dx = 10 × 3 = 30
```

Check by expanding: `y = 9x² + 12x + 4`, so `dy/dx = 18x + 12 = 30` ✓.

## 3. Example 2: one neuron with a loss

Setup: input `x = 2`, weight `w = 0.5`, bias `b = 0.1`, target `t = 1`.

```
z = w·x + b          = 1.1
a = sigmoid(z)       = 0.7503
L = (a − t)²         = 0.0624
```

We want `dL/dw`. The chain is `w → z → a → L`, so:

| Link | Derivative | Value |
|---|---|---|
| `dL/da` | `2(a − t)` | −0.4995 |
| `da/dz` | `a(1 − a)` | 0.1874 |
| `dz/dw` | `x` | 2 |

```
dL/dw = (−0.4995) × 0.1874 × 2 = −0.1872
dL/db = (−0.4995) × 0.1874 × 1 = −0.0936      (dz/db = 1)
```

A numerical check (nudging `w` by ±0.000001) gives −0.18717, so the chain-rule result is right. The negative sign says increasing `w` lowers the loss, so gradient descent will raise `w`.

## 4. Computational graph view

```
w ─┐
   ├─▶ z = w·x + b ─▶ a = sigmoid(z) ─▶ L = (a − t)²
x ─┤
b ─┘
```

- **Forward pass:** compute values left to right.
- **Backward pass:** start with `dL/dL = 1`, move right to left, multiplying each node's local derivative by the gradient arriving from the right.

## 5. Two key rules

1. **Multiply along a path.** Each step back multiplies by that node's local derivative.
2. **Add across paths.** If a value influences the loss through two routes, add the two contributions.

## 6. Why deep networks can struggle

The chain rule multiplies many local derivatives. If each is small, the product vanishes. Sigmoid's derivative is at most 0.25, so ten sigmoid layers can shrink a gradient by up to 0.25¹⁰ ≈ 0.000001. If each is large, the product explodes. This is the **vanishing and exploding gradient** problem, and part of why ReLU and careful initialization became standard.

## 7. Recipe

1. Write the computation as small steps.
2. Differentiate each step on its own (local derivative).
3. Multiply along the path from the output back to the parameter.
4. Sum over any multiple paths.

**Related:** [partial derivatives and gradients](partial-derivatives-and-gradients.md) · [backpropagation](backpropagation.md)
