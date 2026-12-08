# Activation and activation functions in neural networks

> **Answer first:** An **activation function** is a non-linear function applied to a neuron's weighted sum. The value it produces is called the neuron's **activation**. Without it, any stack of layers collapses into a single linear function, so the network could only draw straight lines. Activation functions are what let networks learn curves and complex patterns.

---

## 1. Terminology

- `z = w·x + b` is the **pre-activation** (the weighted sum).
- `a = g(z)` is the **activation**, where `g` is the **activation function**.
- `a` is what the neuron sends to the next layer.

## 2. Why it is needed (proof by example)

Two layers with **no** activation: first layer `A` (3×2), second layer `B` (2×3).

```
A = [[1, 2], [0, 1], [1, -1]]      B = [[1, 0, 1], [2, 1, 0]]
x = [1, 2]

Layer by layer:  B(Ax) = [4, 12]
Collapsed:       (BA)x = [4, 12]   ← identical
```

Two linear layers equal **one** linear layer `(BA)`. Ten layers would still equal one. Adding a non-linear `g` between layers breaks this, so depth starts to add real power.

Classic illustration: the XOR problem cannot be solved by any single straight line, but a small network with a non-linear hidden layer solves it.

## 3. What a good activation function looks like

| Property | Why it matters |
|---|---|
| **Non-linear** | Lets the network model curves |
| **Differentiable (almost everywhere)** | Backpropagation needs its derivative |
| **Cheap to compute** | Runs billions of times |
| **Healthy gradients** | Gradients shouldn't shrink to 0 or explode (see vanishing gradients) |

## 4. Where activations are placed

| Layer | Typical choice | Reason |
|---|---|---|
| **Hidden layers** | ReLU (or GELU / SiLU in modern models) | Fast, good gradients |
| **Output, binary classification** | Sigmoid | Probability between 0 and 1 |
| **Output, multi-class** | Softmax | Probabilities that sum to 1 |
| **Output, regression** | None (linear) | Any real number |

## 5. Mental picture

The weighted sum draws a **flat** boundary. The activation **bends** it. Many neurons, each with a different bend, combine into an arbitrary shape.

**Related:** [types of activation functions](types-of-activation-functions.md) · [ReLU vs softmax](relu-vs-softmax.md) · [what is a neural network](what-is-a-neural-network.md)
