# Neuron, layer of neurons, batch, epoch and related terms

> **Answer first:** A **neuron** is one weighted-sum-plus-activation unit. A **layer** is a group of neurons that all see the same inputs. A **network** is layers stacked in order. During training you feed data in **batches** (small groups of samples). One pass over the whole dataset is an **epoch**.

---

## 1. Structure terms

| Term | Meaning | Example |
|---|---|---|
| **Neuron** | Computes `activation(w·x + b)` | 1 output number |
| **Layer** | A set of neurons that process the same inputs in parallel | 128 neurons |
| **Input layer** | Holds the features (no computation) | 784 pixel values |
| **Hidden layer** | Any layer between input and output | 2 layers of 64 |
| **Output layer** | Final predictions | 10 class scores |
| **Width** | Neurons in a layer | 128 |
| **Depth** | Number of layers | 3 |
| **Dense (fully connected) layer** | Every neuron connects to every input | the common default |

## 2. Data and training-loop terms

| Term | Meaning |
|---|---|
| **Sample** | One example (one row of data) |
| **Batch (mini-batch)** | A group of samples processed together for one update |
| **Batch size** | Samples per batch, e.g. 32, 64, 128 |
| **Iteration (step)** | One batch processed: forward pass, backward pass, one weight update |
| **Epoch** | One full pass through the training set |

**Arithmetic:** iterations per epoch = ceil(samples ÷ batch size).

- 1,000 samples, batch size 100 → **10 iterations** per epoch.
- 1,050 samples, batch size 100 → **11 iterations** (the last batch has 50 samples).

## 3. Shapes: how a batch flows through a layer

A batch is a matrix: **rows = samples, columns = features**.

```
batch X:         (4 samples, 3 features)
weights W:       (3 features, 2 neurons)
bias b:          (2,)  broadcast across rows
output X @ W + b: (4 samples, 2 neurons)
```

Each **row** of the output is one sample's result, and each **column** is one neuron's output across the batch. Processing the whole batch with one matrix multiply is why GPUs make training fast.

## 4. Three ways to batch

| Method | Batch size | Gradient quality | Speed/memory | Typical use |
|---|---|---|---|---|
| **Batch gradient descent** | All samples | Exact, smooth | Slow, memory-heavy | Small datasets |
| **Stochastic (SGD)** | 1 | Very noisy | Many tiny updates | Rare in practice |
| **Mini-batch** | 32-512 | Good estimate, some noise | Fast, fits GPU memory | **The default** |

Smaller batches add noise that can help escape poor spots and sometimes generalize better. Larger batches give steadier gradients and use hardware efficiently, often with a higher learning rate.

## 5. Don't confuse

- **Batch** (a group of samples) is not **batch normalization** (a layer technique that happens to use batches).
- **Epoch** is not an iteration. An epoch contains many iterations.

**Related:** [weights, bias and inputs](weights-bias-and-inputs.md) · [dense layer class](dense-layer-class.md) · [array summation and broadcasting](array-summation-and-broadcasting.md)
