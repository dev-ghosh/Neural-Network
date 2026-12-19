# Neural network study notes: index

> **Answer first:** 30 short, answer-first notes that take you from "what is a neuron" to "why a model overfits and how to catch it". Read them in order once, then use them as a lookup. Every worked number was checked by running code, and the code snippets were tested.

---

## How the topics fit together

```
Build the network ──▶ Measure its error ──▶ Compute gradients ──▶ Update weights ──▶ Check it generalises
   (01–08)              (09)                  (10–13)               (14–22)             (23–30)
```

## 1. Foundations: what the network is (01–08)

| # | Note | One-line takeaway |
|---|---|---|
| 01 | [What is a neural network](what-is-a-neural-network.md) | Stacked layers of simple units that learn a function from examples |
| 02 | [Weights, bias and inputs](weights-bias-and-inputs.md) | Weights scale inputs, bias shifts the result |
| 03 | [Neuron, layer, batch](neuron-layer-batch.md) | A neuron computes one weighted sum, a layer holds many, a batch is many samples at once |
| 04 | [Activation function](activation-function.md) | The non-linearity that lets networks learn curves |
| 05 | [Dense layer class](dense-layer-class.md) | `X @ W + b` forward, three matrix products backward |
| 06 | [Array summation and broadcasting](array-summation-and-broadcasting.md) | NumPy shape rules that make batched maths work |
| 07 | [Types of activation functions](types-of-activation-functions.md) | ReLU, sigmoid, tanh, softmax, GELU and friends |
| 08 | [ReLU vs softmax](relu-vs-softmax.md) | ReLU for hidden layers, softmax for multi-class outputs |

## 2. Learning: gradients and backpropagation (09–13)

| # | Note | One-line takeaway |
|---|---|---|
| 09 | [Optimization in neural networks](optimization-in-neural-networks.md) | Training is minimising a loss by adjusting parameters |
| 10 | [Partial derivatives and gradients](partial-derivatives-and-gradients.md) | The gradient points uphill, so step the other way |
| 11 | [Chain rule](chain-rule.md) | Multiply local derivatives along the path |
| 12 | [Backpropagation](backpropagation.md) | The chain rule applied backwards through the layers |
| 13 | [Why matrices in backpropagation](why-matrices-in-backpropagation.md) | Whole batch and layer in one product, and GPU-friendly |

## 3. Optimisers and learning rate (14–22)

| # | Note | One-line takeaway |
|---|---|---|
| 14 | [Optimisers overview](optimisers-overview.md) | Rules that turn gradients into updates |
| 15 | [Gradient descent](gradient-descent.md) | `w ← w − lr × gradient` |
| 16 | [Adam](adam-optimiser.md) | Momentum plus adaptive scaling plus bias correction |
| 17 | [RMSprop](rmsprop-optimiser.md) | Divide by a moving average of squared gradients |
| 18 | [AdaGrad](adagrad-optimiser.md) | Divide by the running sum, so the rate keeps shrinking |
| 19 | [Momentum](momentum.md) | A running velocity: faster and smoother |
| 20 | [Learning-rate decay](learning-rate-decay.md) | Big steps early, small steps late |
| 21 | [Types of learning-rate decay](types-of-learning-rate-decay.md) | Time-based, step, exponential, cosine, linear, warmup |
| 22 | [Learning rate](learning-rate.md) | The step size, and usually the first thing to tune |

## 4. Evaluation and generalisation (23–30)

| # | Note | One-line takeaway |
|---|---|---|
| 23 | [Testing and test data](testing-and-test-data.md) | Touch it once, at the very end |
| 24 | [Validation and validation data](validation-and-validation-data.md) | Used to tune and to decide when to stop |
| 25 | [Regularisation](regularisation.md) | Penalise complexity so the model fits the pattern, not the noise |
| 26 | [Types of regularisation: L1, L2, dropout](types-of-regularisation-l1-l2-dropout.md) | L1 gives sparsity, L2 shrinks, dropout randomises |
| 27 | [Generalisation](generalisation.md) | Performing well on unseen data is the real goal |
| 28 | [K-fold cross-validation](k-fold-cross-validation.md) | Rotate the validation fold, average the scores |
| 29 | [Overfitting](overfitting.md) | Training error falls while validation error rises |
| 30 | [Underfitting, and the difference from overfitting](underfitting-and-overfitting-difference.md) | Both errors high versus a large gap between them |

## 5. Suggested reading order

1. **Mechanics first:** 01 → 08.
2. **How it learns:** 09 → 13 (do 11 and 12 with pen and paper).
3. **Making learning work:** 22 → 15 → 19 → 16 (learning rate, then plain GD, momentum, Adam), then 17, 18, 20, 21.
4. **Trusting the result:** 23 → 24 → 29 → 30 → 25 → 26 → 27 → 28.

## 6. Notes on the examples

- The worked numbers (chain rule, backpropagation, optimiser steps, decay tables, learning-rate trials) were computed in Python.
- The early-stopping table and the polynomial-fit table come from experiments run while writing these notes: a 1-40-1 tanh network trained on 15 noisy points (one run), and degree 0 to 9 polynomials on 10 noisy points (medians over 500 random draws). They show the shape of each effect, not universal constants.
- The k-fold fold scores in note 28 are illustrative.
