# Types of activation functions: step, sigmoid, tanh, ReLU, softmax and more

> **Answer first:** Use **ReLU** (or GELU/SiLU in modern models) in hidden layers. For the output layer use **sigmoid** for binary classification, **softmax** for multi-class, and **no activation (linear)** for regression. The rest are mostly variants that fix ReLU's or sigmoid's weak spots.

---

## 1. Overview table

| Function | Formula | Output range | Main use | Weak spot |
|---|---|---|---|---|
| **Step** | 1 if z ≥ 0 else 0 | {0, 1} | Historical (perceptron) | No useful gradient, can't be trained by backprop |
| **Linear (identity)** | z | (−∞, ∞) | Regression output | No non-linearity |
| **Sigmoid** | 1 / (1 + e⁻ᶻ) | (0, 1) | Binary output, gates | Vanishing gradients, not zero-centered |
| **Tanh** | (eᶻ − e⁻ᶻ) / (eᶻ + e⁻ᶻ) | (−1, 1) | Older hidden layers, RNNs | Still saturates |
| **ReLU** | max(0, z) | [0, ∞) | Default hidden layer | "Dying ReLU" (stuck at 0) |
| **Leaky ReLU** | z if z > 0 else 0.01·z | (−∞, ∞) | Avoids dying ReLU | Slope is a tunable choice |
| **ELU** | z if z > 0 else eᶻ − 1 | (−1, ∞) | Smooth, negative values allowed | Costs an exponential |
| **GELU** | z · Φ(z) (Φ = normal CDF) | ≈ (−0.17, ∞) | Transformers | Slightly more compute |
| **SiLU / Swish** | z · sigmoid(z) | ≈ (−0.28, ∞) | Modern CNNs and LLMs | Slightly more compute |
| **Softmax** | eᶻⁱ / Σⱼ eᶻʲ | (0, 1), sums to 1 | Multi-class output | Only for output layers, needs stability trick |

## 2. Values at a glance

Computed values for z = −2, −1, 0, 1, 2:

| z | −2 | −1 | 0 | 1 | 2 |
|---|---|---|---|---|---|
| Sigmoid | 0.1192 | 0.2689 | 0.5000 | 0.7311 | 0.8808 |
| Tanh | −0.9640 | −0.7616 | 0 | 0.7616 | 0.9640 |
| ReLU | 0 | 0 | 0 | 1 | 2 |
| Leaky ReLU (0.01) | −0.02 | −0.01 | 0 | 1 | 2 |
| ELU | −0.8647 | −0.6321 | 0 | 1 | 2 |
| SiLU | −0.2384 | −0.2689 | 0 | 0.7311 | 1.7616 |
| GELU | −0.0455 | −0.1587 | 0 | 0.8413 | 1.9545 |

Softmax of `[2, 1, 0.1]` → `[0.659, 0.242, 0.099]` (sums to 1).

## 3. Derivatives (needed for backprop)

| Function | Derivative |
|---|---|
| Sigmoid | σ(z)·(1 − σ(z)), at most 0.25 |
| Tanh | 1 − tanh²(z), at most 1 |
| ReLU | 1 if z > 0, else 0 |
| Leaky ReLU | 1 if z > 0, else 0.01 |
| Softmax | sᵢ(δᵢⱼ − sⱼ), usually combined with cross-entropy to give `ŷ − y` |

## 4. Two problems these designs address

1. **Vanishing gradients.** Sigmoid and tanh flatten out for large |z|, so gradients shrink layer by layer and early layers barely learn. ReLU's gradient is exactly 1 for positive inputs.
2. **Dying ReLU.** A neuron whose input is always negative outputs 0 with gradient 0, so it never recovers. Leaky ReLU, ELU, GELU and SiLU keep a small signal for negatives.

## 5. How to choose

| Situation | Pick |
|---|---|
| Hidden layers, no special reason | **ReLU** |
| Many "dead" neurons | Leaky ReLU or ELU |
| Transformer or LLM | **GELU** or **SiLU** |
| Output: yes/no probability | **Sigmoid** |
| Output: one of N classes | **Softmax** |
| Output: a real number | **Linear** |
| Multi-label (several can be true) | **Sigmoid per output** (not softmax) |

## 6. Common mistakes

- Using softmax in hidden layers.
- Using ReLU on a regression output (it can never go negative).
- Using sigmoid in deep hidden stacks (vanishing gradients).

**Related:** [activation function basics](activation-function.md) · [ReLU vs softmax](relu-vs-softmax.md)
