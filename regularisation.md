# Regularisation (explained with an example)

> **Answer first:** Regularisation is any technique that **discourages a model from becoming too complex** so it fits the real pattern instead of the noise in the training data. Most commonly you add a **penalty on large weights** to the loss: `total loss = data loss + λ × penalty`. This trades a little training accuracy for better performance on new data.

---

## 1. The problem it solves

A flexible network can fit the training data perfectly by using extreme weights and wiggly functions, memorizing noise ([overfitting](overfitting.md)). Regularisation pushes the model toward **simpler, smoother** solutions.

## 2. The basic form

```
total_loss = data_loss + λ × penalty(weights)
```

| Part | Meaning |
|---|---|
| `data_loss` | How wrong the predictions are |
| `penalty` | A measure of weight size/complexity (L1 or L2) |
| `λ` (lambda) | Strength. 0 = no regularisation, large = strongly simple (risking underfitting) |

## 3. Worked example: two models, same predictions

Input `x = [1, 1, 1, 1]`. Two weight vectors that both produce the output 1.0:

- **Model A:** `w = [1, 0, 0, 0]` (one big weight)
- **Model B:** `w = [0.25, 0.25, 0.25, 0.25]` (spread out)

| | Prediction | Sum of absolute weights (L1) | Sum of squared weights (L2) | L2 penalty with λ = 0.1 |
|---|---|---|---|---|
| A | 1.0 | 1.0 | **1.0** | 0.100 |
| B | 1.0 | 1.0 | **0.25** | 0.025 |

The data loss is identical, but with an L2 penalty, **B has the lower total loss**, so training prefers it. B relies on all inputs a little, so one noisy input can't swing the output as much, which means it is more robust on new data. (L1 scores them equally here, which is the behaviour that makes L1 produce sparse weights. See the next note.)

## 4. Why small weights mean smoother models

Large weights let the output change sharply for tiny input changes, producing the wiggly curves characteristic of overfitting. Constraining weights limits how sharp the function can be.

## 5. Ways to regularise (overview)

| Family | Techniques |
|---|---|
| **Penalty on weights** | L1, L2 (weight decay), elastic net |
| **Noise / randomness** | Dropout, data augmentation, input noise |
| **Training control** | Early stopping |
| **Model size** | Fewer layers or neurons |
| **Target smoothing** | Label smoothing |

## 6. Choosing the strength

- Treat `λ` as a hyperparameter and tune it on **validation data**.
- Too small: little effect, overfitting remains. Too large: underfitting, because the model is too constrained.
- Typical L2 values are around `1e-5` to `1e-2`, depending on the setup.

## 7. Signs you need more (or less)

| Symptom | Action |
|---|---|
| Train accuracy ≫ validation accuracy | Increase regularisation (or add data) |
| Both low | Reduce regularisation, or use a bigger model |

**Related:** [types of regularisation: L1, L2, dropout](types-of-regularisation-l1-l2-dropout.md) · [overfitting](overfitting.md) · [generalisation](generalisation.md)
