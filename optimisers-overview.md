# Optimisers: what they are and the main types

> **Answer first:** An **optimiser** is the rule that turns gradients into weight updates. Plain **gradient descent** moves each weight a fixed fraction of its gradient. Later optimisers add **memory of past gradients** (momentum) and/or **per-parameter step sizes** (AdaGrad, RMSprop, Adam) to train faster and more reliably. **Adam** is the common default; **SGD with momentum** is still widely used.

---

## 1. What an optimiser does

Backpropagation produces the gradients. The optimiser decides **how far and in what direction** to move each parameter:

```
new_parameter = old_parameter − (step computed by the optimiser)
```

## 2. The family at a glance

| Optimiser | Core idea | Fixes what | Typical defaults |
|---|---|---|---|
| **SGD / gradient descent** | Step = lr × gradient | Baseline | lr 0.01 to 0.1 |
| **SGD + momentum** | Keep a running "velocity" of past gradients | Slow progress and zig-zagging | momentum 0.9 |
| **AdaGrad** | Divide by the root of the **sum** of all past squared gradients | One lr for all parameters; sparse features | lr ~0.01 |
| **RMSprop** | Divide by the root of a **moving average** of squared gradients | AdaGrad's ever-shrinking lr | lr 0.001, rho 0.9 |
| **Adam** | Momentum + RMSprop + bias correction | Combines both benefits | lr 0.001, β1 0.9, β2 0.999 |
| **AdamW** | Adam with weight decay applied separately from the gradient | Better regularization with Adam | Same as Adam plus decay |

Newer ones exist (e.g. Adafactor, Lion), but the five above are the core ideas.

## 3. How they relate

```
SGD ──▶ + Momentum ─────────────┐
 │                              ├──▶ Adam ──▶ AdamW
 └──▶ AdaGrad ──▶ RMSprop ──────┘
```

## 4. Two building blocks

1. **Momentum (direction memory):** smooths the path, builds speed along consistent directions.
2. **Adaptive scaling (step-size memory):** divides each parameter's step by the typical size of its gradients. Parameters with big gradients take smaller steps, and rarely updated ones take larger steps.

## 5. Choosing

| Situation | Reasonable pick |
|---|---|
| Don't know where to start | **Adam** (lr 0.001) |
| Transformers / LLMs | **AdamW** |
| Image models where you want the best final accuracy and can tune | **SGD + momentum** with a learning-rate schedule |
| Sparse features (e.g. text with rare words) | AdaGrad or Adam |
| Recurrent networks | RMSprop or Adam |

These are rules of thumb, not guarantees. Results depend on the problem, so the learning rate is the first thing to tune.

## 6. Practical tips

- Tune the **learning rate first**, since it matters more than the optimiser choice.
- Combine any optimiser with a **learning-rate schedule** (decay or warmup).
- Adam often converges fast, while well-tuned SGD+momentum can generalize slightly better in some vision tasks.
- Don't switch optimisers to fix an unstable run before checking the learning rate and data scaling.

**Detailed notes:** [gradient descent](gradient-descent.md) · [momentum](momentum.md) · [AdaGrad](adagrad-optimiser.md) · [RMSprop](rmsprop-optimiser.md) · [Adam](adam-optimiser.md) · [learning-rate decay](learning-rate-decay.md)
