# Weights, bias and inputs in a neural network

> **Answer first:** **Inputs** are the data you feed in. **Weights** say how much each input matters. The **bias** shifts the result up or down regardless of the inputs. A neuron computes `output = (w₁x₁ + w₂x₂ + … + b)`, then applies an activation function. Weights and biases are the network's **learned parameters**. Inputs are not learned.

---

## 1. The three ingredients

| Term | What it is | Learned? | Shape (one neuron, n inputs) |
|---|---|---|---|
| **Input (x)** | A feature of the current sample, e.g. pixel value or hours studied | No | n numbers |
| **Weight (w)** | Multiplier on one input; sign and size = direction and strength of influence | Yes | n numbers |
| **Bias (b)** | A constant added after the weighted sum | Yes | 1 number |

## 2. Worked example (one neuron)

Inputs `x = [2.0, 3.0, 0.5]`, weights `w = [0.4, -0.6, 1.0]`.

```
weighted sum = 2.0×0.4 + 3.0×(-0.6) + 0.5×1.0
             = 0.8 − 1.8 + 0.5 = −0.5

with bias b = 1.0  →  −0.5 + 1.0 = 0.5
```

The bias lifted the result from −0.5 to +0.5 without touching the inputs.

## 3. What weights do

- **Large positive weight:** that input strongly pushes the output up.
- **Large negative weight:** that input pushes the output down.
- **Weight near 0:** that input is effectively ignored.
- **Initialization:** weights start as small random numbers. If all weights started equal, every neuron in a layer would learn the same thing (the symmetry problem).

## 4. What the bias does

- **Shifts the decision point.** With one input, `y = w·x + b` is a line: **w is the slope** and **b is the intercept**. Without b, the line must pass through the origin.
- **Lets a neuron fire (or stay quiet) when all inputs are 0.** At `x = 0`, the output is just `b`.
- **Threshold view:** a neuron "turns on" roughly when `w·x > −b`. Changing b changes how easily it turns on.
- **Starts at 0** in most setups.

## 5. How many parameters?

A layer with `n` inputs and `m` neurons has `n × m` weights plus `m` biases.

Example: 784 inputs → 128 neurons = 784×128 + 128 = **100,480 parameters** in that one layer.

## 6. Mini-summary

| Change | Effect |
|---|---|
| Increase `w₁` | Input 1 matters more |
| Flip sign of `w₁` | Input 1 now pushes the opposite way |
| Increase `b` | Output rises for every input |
| Scale an input by 10 | Its effective influence grows 10× (so inputs are usually normalized) |

## 7. Common mistakes

- Treating bias as optional. Dropping it limits what a neuron can represent.
- Feeding unscaled inputs (e.g. salary in lakhs next to a 0-1 feature). Large inputs dominate and slow training.
- Initializing all weights to zero.

**Related:** [what is a neural network](what-is-a-neural-network.md) · [neurons, layers and batches](neuron-layer-batch.md) · [dense layer class](dense-layer-class.md)
