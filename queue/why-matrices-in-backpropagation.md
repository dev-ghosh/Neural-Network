# Why matrices are used in backpropagation

> **Answer first:** Matrices let you process **a whole batch and a whole layer in one operation** instead of looping over samples and neurons. The forward pass becomes `Z = XW + b`, and the backward pass becomes just two more matrix products: `dW = Xᵀ·dZ` and `dX = dZ·Wᵀ`. This is faster, shorter, and maps directly onto GPU hardware.

---

## 1. The key formulas

For a dense layer with batch `X` of shape `(batch, n_in)`, weights `W` of shape `(n_in, n_out)`:

| Pass | Formula | Output shape |
|---|---|---|
| Forward | `Z = X·W + b` | (batch, n_out) |
| Backward, weights | `dW = Xᵀ · dZ` | (n_in, n_out) |
| Backward, bias | `db = sum(dZ, axis=0)` | (n_out,) |
| Backward, inputs | `dX = dZ · Wᵀ` | (batch, n_in) |

**Shape rule that catches bugs:** a gradient always has the **same shape as the thing it is the gradient of**.

## 2. Worked example

```
X  = [[1, 2], [3, 4], [5, 6]]        (3 samples, 2 features)
W  = [[0.1, 0.2], [0.3, 0.4]]        (2 inputs, 2 neurons)
dZ = [[1, 0], [0, 1], [1, 1]]        (gradient arriving from the next layer)
```

```
dW = Xᵀ·dZ = [[6,  8],
              [8, 10]]

db = column sums of dZ = [2, 2]

dX = dZ·Wᵀ = [[0.1, 0.3],
              [0.2, 0.4],
              [0.3, 0.7]]
```

**Why `dW = Xᵀ·dZ` is right:** the weight gradient is the sum over samples of the outer product of that sample's input and its `dz`. Looping gives the same answer as the single matrix product (verified: identical `[[6, 8], [8, 10]]`).

For sample 3 in `dX`: `dZ` row `[1, 1]` times `Wᵀ` gives `[0.1+0.2, 0.3+0.4] = [0.3, 0.7]`, i.e. each input's gradient is the sum of the neuron gradients weighted by the connecting weights.

## 3. Why matrices instead of loops

| Reason | Detail |
|---|---|
| **Speed** | Optimized BLAS libraries and GPUs are built for matrix multiplication and run thousands of multiply-adds in parallel |
| **Same code for any batch size** | Batch of 1 or 1,000 uses identical formulas |
| **Compact notation** | One line replaces nested loops over samples, inputs and neurons |
| **Automatic summing** | The matrix product over the batch dimension adds up per-sample gradients for you |
| **Easy shape checking** | Mismatched shapes fail loudly, exposing mistakes early |

## 4. Mental model

- The **forward** pass sends data through `W`.
- The **backward** pass sends gradients through `Wᵀ` (the same connections, traversed in reverse).
- The gradient for the weights is "what came in" (`Xᵀ`) times "what blame came back" (`dZ`).

## 5. Practical notes

- **Memory:** `X` must be kept from the forward pass to compute `dW`.
- **Batch averaging:** if the loss is a mean over the batch, the `1/batch` factor is already inside `dZ`. Don't divide again.
- Frameworks (PyTorch, TensorFlow, JAX) do all of this automatically (autograd), but the matrices underneath are exactly these.

**Related:** [dense layer class](dense-layer-class.md) · [backpropagation](backpropagation.md) · [array summation and broadcasting](array-summation-and-broadcasting.md)
