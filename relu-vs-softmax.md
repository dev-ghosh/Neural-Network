# ReLU vs softmax: what's the difference?

> **Answer first:** **ReLU** works on each number independently (`max(0, z)`) and is used in **hidden layers** to add non-linearity. **Softmax** works on a whole vector, turning scores into **probabilities that sum to 1**, and is used in the **output layer** for multi-class classification. They do different jobs and are not interchangeable.

---

## 1. Side-by-side

| | **ReLU** | **Softmax** |
|---|---|---|
| **Formula** | `max(0, z)` | `eᶻⁱ / Σⱼ eᶻʲ` |
| **Acts on** | Each element on its own | The whole vector at once |
| **Output range** | [0, ∞) | (0, 1) |
| **Outputs sum to 1?** | No | **Yes** |
| **Meaning of output** | Feature strength | Probability of each class |
| **Typical layer** | Hidden | Output (multi-class) |
| **Negative inputs** | Become exactly 0 | Become small positive probabilities |
| **Derivative** | 1 (z > 0) or 0 | Jacobian `sᵢ(δᵢⱼ − sⱼ)`; with cross-entropy loss it simplifies to `ŷ − y` |
| **Main risk** | Dying neurons | Numerical overflow (fixed by subtracting the max) |
| **Cost** | Very cheap | Needs exponentials and a sum |

## 2. Same input, two outputs

Input `z = [2.0, 1.0, −1.0, 0.5]`:

| | Output | Sum |
|---|---|---|
| ReLU | `[2.0, 1.0, 0.0, 0.5]` | 3.5 |
| Softmax | `[0.6095, 0.2242, 0.0303, 0.1360]` | 1.0 |

ReLU zeroed the negative and kept the scale of the rest. Softmax kept every class, made the biggest score dominate, and normalized everything into probabilities.

## 3. Why they can't swap places

- **Softmax in a hidden layer:** values are forced to compete and sum to 1, which discards magnitude information the next layer needs.
- **ReLU as a multi-class output:** you get unbounded, non-normalized numbers, so you can't read them as probabilities, and negatives are clipped to 0.

## 4. Numerical stability for softmax

Large inputs overflow `exp`. Subtracting the maximum doesn't change the result:

```python
def softmax(v):
    e = np.exp(v - v.max())
    return e / e.sum()

softmax(np.array([1000., 1001.]))   # [0.2689, 0.7311], no overflow
```

## 5. How they work together

```
Dense → ReLU → Dense → ReLU → Dense → Softmax → cross-entropy loss
```

ReLU builds features in the hidden layers, and softmax converts the final scores into class probabilities for the loss.

## 6. Quick decision rule

- Need **non-linearity inside** the network? **ReLU**.
- Need **one-of-N probabilities at the end**? **Softmax**.
- Need **independent yes/no probabilities** (multi-label)? Neither: use **sigmoid** per output.

**Related:** [types of activation functions](types-of-activation-functions.md) · [activation function basics](activation-function.md) · [array summation and broadcasting](array-summation-and-broadcasting.md)
