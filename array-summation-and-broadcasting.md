# Array summation and broadcasting in neural networks

> **Answer first:** **Summation along an axis** collapses an array, e.g. adding up each row or column. **Broadcasting** lets NumPy combine arrays of different shapes by stretching the smaller one without copying data. Together they power bias addition, softmax normalization, loss averaging and the bias gradient.

---

## 1. Summation with `axis`

```python
M = np.array([[1, 2, 3],
              [4, 5, 6]])

M.sum()                    # 21               → everything
M.sum(axis=0)              # [5, 7, 9]        → down the rows (one value per column)
M.sum(axis=1)              # [6, 15]          → across the columns (one value per row)
M.sum(axis=1, keepdims=True)   # [[6], [15]]  → shape (2, 1), not (2,)
```

Memory trick: `axis=n` is the axis that **disappears**.

| Call | Result shape | Meaning |
|---|---|---|
| `sum()` | scalar | Total |
| `sum(axis=0)` | (3,) | Per-column totals |
| `sum(axis=1)` | (2,) | Per-row totals |
| `sum(axis=1, keepdims=True)` | (2, 1) | Per-row totals, still 2-D |

## 2. Broadcasting rules

Compare shapes from the **last dimension backwards**. Two dimensions are compatible if they are **equal** or one of them is **1**. A missing leading dimension counts as 1.

```
(2, 3) + (3,)    → OK    [[11, 22, 33], [14, 25, 36]]   (add [10, 20, 30] to each row)
(2, 3) / (2, 1)  → OK    each row divided by its own total
(2, 3) / (2,)    → ERROR 3 vs 2 do not match
```

## 3. Where these show up in a neural network

| Task | Code | Why it works |
|---|---|---|
| **Add biases to a batch** | `X @ W + b` with `b` shape `(1, n)` | Bias row is stretched over every sample |
| **Softmax normalization** | `e / e.sum(axis=1, keepdims=True)` | Each row divided by its own sum |
| **Subtract row max (stability)** | `z - z.max(axis=1, keepdims=True)` | Same stretch trick |
| **Bias gradient** | `dout.sum(axis=0, keepdims=True)` | Add up each neuron's gradient over the batch |
| **Mean loss** | `losses.mean()` | Sum over samples, divide by batch size |

## 4. Worked example: normalizing rows

```python
M = np.array([[1., 2., 3.], [4., 5., 6.]])
M / M.sum(axis=1, keepdims=True)
# [[0.1667, 0.3333, 0.5   ],
#  [0.2667, 0.3333, 0.4   ]]      each row now sums to 1
```

Without `keepdims=True`, `M.sum(axis=1)` has shape `(2,)` and `M / ...` fails (3 vs 2). This is the most common broadcasting bug in neural-network code.

## 5. Why it matters

- **Speed:** loops over samples are replaced by single vectorized operations that run in optimized C or on a GPU.
- **Memory:** broadcasting doesn't copy the smaller array.
- **Correctness:** the same shape logic appears in the backward pass, so getting `axis` right is essential.

## 6. Debugging checklist

1. Print `.shape` of every array involved.
2. Ask "which axis should disappear?" and set `axis` accordingly.
3. Use `keepdims=True` when you plan to broadcast the result back.

**Related:** [dense layer class](dense-layer-class.md) · [ReLU vs softmax](relu-vs-softmax.md) · [why matrices in backprop](why-matrices-in-backpropagation.md)
