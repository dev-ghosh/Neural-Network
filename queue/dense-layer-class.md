# The Dense layer class and why we use it

> **Answer first:** A **Dense (fully connected) layer** connects every input to every neuron. Wrapping it in a **class** gives one reusable building block that owns its weights and biases, computes the forward pass, remembers its inputs, and computes gradients in the backward pass. A network is then just a list of these blocks.

---

## 1. What "dense" means

Each of `n_inputs` values feeds **every one** of `n_neurons` neurons. Parameters: `n_inputs × n_neurons` weights + `n_neurons` biases. Output: `X @ W + b`.

## 2. A minimal Dense class (NumPy)

Tested code: the weight gradient matches a numerical gradient check.

```python
import numpy as np

class Dense:
    def __init__(self, n_inputs, n_neurons):
        self.W = 0.01 * np.random.randn(n_inputs, n_neurons)   # small random weights
        self.b = np.zeros((1, n_neurons))                      # biases start at 0

    def forward(self, X):
        self.X = X                          # cache inputs for the backward pass
        self.out = X @ self.W + self.b
        return self.out

    def backward(self, dout):               # dout: (batch, n_neurons)
        self.dW = self.X.T @ dout           # (n_inputs, n_neurons)
        self.db = dout.sum(axis=0, keepdims=True)
        return dout @ self.W.T              # (batch, n_inputs) → previous layer
```

Usage:

```python
layer = Dense(3, 2)               # 3 inputs → 2 neurons
X = np.random.randn(4, 3)         # batch of 4 samples
out = layer.forward(X)            # shape (4, 2)
```

## 3. Why use a class (the benefits)

| Benefit | Detail |
|---|---|
| **Encapsulation** | Weights, biases, cached inputs and gradients live in one object |
| **Reuse** | `Dense(784, 128)`, `Dense(128, 10)` use the same code |
| **Composability** | Stack layers; call `forward` in order, `backward` in reverse |
| **Backprop-ready** | It caches `X` so the backward pass can compute `dW = Xᵀ · dout` |
| **Easy to swap parts** | Insert an activation or dropout layer between dense layers |

## 4. Typical stack

```
Dense(2, 64) → ReLU → Dense(64, 64) → ReLU → Dense(64, 3) → Softmax
```

Each arrow is a `forward` call. Gradients flow back through the same chain in reverse order.

## 5. Design details worth remembering

- **Weight shape is `(n_inputs, n_neurons)`.** With this shape you compute `X @ W` directly, with no transpose.
- **Initialization scale matters.** Too large saturates activations; too small makes signals vanish. Common practice uses scaled schemes (He init for ReLU, Xavier/Glorot for tanh/sigmoid) instead of a fixed 0.01.
- **Bias shape `(1, n_neurons)`** broadcasts across the batch.
- **The gradient shapes match the parameters:** `dW` is `(n_inputs, n_neurons)`, `db` is `(1, n_neurons)`.
- In frameworks, this is `torch.nn.Linear` or `keras.layers.Dense`.

## 6. Common mistakes

- Forgetting to cache `X` in `forward`, so `backward` can't compute `dW`.
- Mismatched shapes: a layer's `n_inputs` must equal the previous layer's `n_neurons`.
- Summing `db` over the wrong axis (it should be the batch axis, `axis=0`).

**Related:** [weights, bias and inputs](weights-bias-and-inputs.md) · [array summation and broadcasting](array-summation-and-broadcasting.md) · [why matrices in backprop](why-matrices-in-backpropagation.md)
