# Optimization in neural networks

> **Answer first:** Optimization is the process of **finding the weights and biases that make the loss as small as possible**. Each step, you measure the loss, compute the gradient (the direction in which the loss rises fastest), and move the parameters a small step the opposite way. Repeat until the loss stops improving.

---

## 1. The problem

- **Parameters:** all weights and biases (thousands to billions of numbers).
- **Objective:** a **loss function** `L(parameters)` that scores how wrong the predictions are on training data.
- **Goal:** find parameters with low loss.
- **Picture:** the loss is a hilly landscape. Optimization is walking downhill in the dark, feeling the slope under your feet.

## 2. The optimization loop

1. **Forward pass:** compute predictions and loss on a batch.
2. **Backward pass:** compute the gradient of the loss with respect to every parameter.
3. **Update:** `parameter ← parameter − learning_rate × gradient` (or a smarter rule).
4. Repeat for every batch, for many epochs.

## 3. Worked example: minimize `L(w) = (w − 3)²`

The minimum is at `w = 3`. Gradient: `2(w − 3)`. Start at `w = 0`, learning rate `0.1`:

| Step | w | Gradient | Loss |
|---|---|---|---|
| 0 | 0.0000 | −6.00 | 9.00 |
| 1 | 0.6000 | −4.80 | 5.76 |
| 2 | 1.0800 | −3.84 | 3.69 |
| 3 | 1.4640 | −3.07 | 2.36 |
| 4 | 1.7712 | −2.46 | 1.51 |
| 5 | 2.0170 | −1.97 | 0.97 |

Each step shrinks the error by 20%. It takes **26 steps** to get within 0.01 of the minimum. Larger gradients mean bigger steps, and the steps shrink as it nears the bottom.

## 4. Why neural-network optimization is hard

| Challenge | What it means |
|---|---|
| **Non-convex landscape** | Many valleys, plateaus and ridges, with no guarantee of one global bottom |
| **Local minima and saddle points** | Places where the gradient is ~0 but it's not the best spot (in practice, saddle points and flat regions cause more trouble than true local minima) |
| **Scale** | Millions of parameters, so you need cheap gradients (backpropagation) |
| **Noise** | Mini-batches give noisy gradient estimates |
| **Sensitivity** | Learning rate and initialization strongly affect the outcome |

## 5. Toolbox (each covered in its own note)

| Lever | Purpose |
|---|---|
| **Optimizer** (SGD, momentum, AdaGrad, RMSprop, Adam) | Decides how to turn gradients into updates |
| **Learning rate** | Step size |
| **Learning-rate decay / schedule** | Shrink steps over time |
| **Batch size** | Gradient noise and speed |
| **Regularization** | Keeps optimization from fitting noise |

## 6. Optimization is not the whole story

Minimizing **training** loss is the means. The real goal is good performance on **new** data. A model can optimize training loss perfectly and still fail on unseen data (overfitting), which is why validation and test data exist.

**Related:** [partial derivatives and gradients](partial-derivatives-and-gradients.md) · [what are optimisers](optimisers-overview.md) · [gradient descent](gradient-descent.md) · [learning rate](learning-rate.md)
