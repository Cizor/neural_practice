# Experiment 02 — A self-learning artificial neuron

Train a single sigmoid neuron to classify three binary inputs by majority vote. All eight labeled tuples are explicit in the source. No majority rule is hardcoded into prediction.

## Run

```bash
python3 experiments/02_learning_neuron/neuron.py --learning-rate 1.0 --epochs 1000 --seed 42
```

Only Python's standard library is required. The program prints initial predictions, a detailed first-epoch trace, periodic progress, final predictions and an interactive inference prompt. Enter q to exit.

## Forward propagation and loss

z = sum(x_i * w_i) + b

p = sigmoid(z)

Binary cross-entropy: L = -y*log(p) - (1-y)*log(1-p).

For numerical stability, compute t = z for label 0, otherwise -z; L = max(0,t) + log1p(exp(-abs(t))).

## Derivatives and training

By the chain rule:

- dL/dp = (p-y)/(p*(1-p))
- dp/dz = p*(1-p)
- dL/dz = p-y
- dL/dw_i = (p-y)*x_i
- dL/db = p-y

Average each parameter gradient across all eight examples, then update once per epoch:

parameter = parameter - learning_rate * mean_gradient

For a sufficiently small positive learning rate, the first-order change in mean loss is approximately -learning_rate * sum(mean_gradient_i squared). A large step need not decrease loss.

## Reference run

Seed 42, learning rate 1, 1000 epochs:

| Epoch | Mean loss | Accuracy |
|---|---:|---:|
| Initial | 1.008373 | 50% |
| 1 | 0.785034 | 50% |
| 100 | 0.165391 | 100% |
| 1000 | 0.021483 | 100% |

Final weights approximately (7.098717, 7.098717, 7.098717), bias -10.499875.

The final probabilities for zero, one, two and three active inputs are approximately 0.000028, 0.032259, 0.975815 and 0.999980.

## Inference and limitations

Inference uses the trained weights and bias without updating them. Parameters live only in memory; saving and loading is a future experiment. Nonbinary inputs are accepted to explore extrapolation and sigmoid saturation, but training only establishes behavior on the eight binary tuples. Reported accuracy is training accuracy, not independent test accuracy. A single sigmoid neuron cannot solve XOR exactly.

This is a functional reconstruction of the original experiment.
