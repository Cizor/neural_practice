# Experiment 01 — Anatomy of a single neuron

Run `python3 experiments/01_single_neuron/neuron.py` from the root.

Enter three inputs, three weights and one bias. The program prints every multiplication, running subtotal, weighted sum, logit and sigmoid calculation.

## Mathematics

- Weighted sum: s = x1*w1 + x2*w2 + x3*w3
- Logit: z = s + b
- Sigmoid: p = 1 / (1 + exp(-z))

For numerical stability, negative logits use exp(z)/(1+exp(z)); both expressions are mathematically equivalent.

## Original example

Inputs (3, 6, 12), weights (1, 2, 3), bias 234.
Products are 3, 12, 36; sum 51; logit 285. The sigmoid rounds to 1 in floating-point arithmetic.

Try biases -53, -51, -49 and -41 with the same inputs and weights to explore saturation.

There are four manually chosen parameters. No learning takes place; this is forward propagation only.
