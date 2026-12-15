# Experiment 03 — The XOR problem

Can the same learning algorithm solve every problem if given enough epochs? Try XOR using a single sigmoid neuron, two inputs, two weights and one bias.

## Run

```bash
python3 experiments/03_xor_limitation/neuron.py --learning-rate 1.0 --epochs 1000 --seed 42
python3 experiments/03_xor_limitation/neuron.py --learning-rate 1.0 --epochs 10000 --seed 42
```

Enter q to exit inference. Try all four binary pairs. The script is independent of Experiment 02 and uses only the Python standard library.

## Training data

| x1 | x2 | Label |
|---:|---:|---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

## Same mathematics as Experiment 02

z = w1*x1 + w2*x2 + b; p = sigmoid(z).

Binary cross-entropy and its derivatives are unchanged: dL/dz = p-y, dL/dw_i = (p-y)*x_i, dL/db = p-y. Average over four examples and update once per epoch. The program prints initial predictions, every calculation in epoch 1, periodic progress and final predictions.

## Observe before explaining

Compare loss, accuracy, weights and probabilities with Experiment 02. Try more epochs and different seeds. Does loss approach zero? Do all four classes become correct? Is the model still learning even when it cannot solve the task?

## Why it cannot succeed

The class threshold p >= 0.5 corresponds to z >= 0. Correct XOR classification requires all four inequalities:

- b < 0
- w2 + b >= 0
- w1 + b >= 0
- w1 + w2 + b < 0

The middle two imply w1+w2+b >= -b > 0, contradicting the last. No choice of these three parameters can satisfy all four. XOR is not linearly separable.

The mean BCE is convex in these parameters. At w1=w2=b=0, all probabilities equal 0.5 and all mean gradients vanish; this is a global minimum with loss ln(2), about 0.693147. With ordinary gradient descent and a suitable learning rate, the model approaches this solution. Exact class accuracy near this point depends on tiny numerical differences and the threshold convention; it need not be exactly 50% during convergence. No linear threshold can exceed 75% accuracy on these four examples.

More epochs cannot repair an architectural limitation. The next experiment will investigate connected neurons, but no multilayer model is implemented here.
