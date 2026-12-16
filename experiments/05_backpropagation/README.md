# Experiment 05 — Backpropagation

Reuse the 2-2-1 sigmoid XOR network from Experiment 04, independently implemented using only Python's standard library. Instead of training for thousands of epochs, inspect one example, verify every gradient, and perform one batch update.

## Run

```bash
python3 experiments/05_backpropagation/neuron.py
python3 experiments/05_backpropagation/neuron.py --example 3 --epsilon 0.00001
python3 experiments/05_backpropagation/neuron.py --learning-rate 0.01
```

Example indices 0, 1, 2, 3 correspond to (0,0), (0,1), (1,0), (1,1). Default seed 42 matches Experiment 04's initial parameters. Default example is (0,1).

## Forward and backward

Forward: x -> hidden logits z1,z2 -> hidden activations h1,h2 -> output logit z3 -> probability p -> BCE loss L.

Write the output weights as v1,v2. Then z3 = v1*h1 + v2*h2 + b3.

The sigmoid derivative is sigmoid(z)*(1-sigmoid(z)). For sigmoid with binary cross-entropy, dL/dz3 = p-y. Call this delta3.

For hidden neuron 1 the chain rule gives:

dL/dz1 = (dL/dz3)*(dz3/dh1)*(dh1/dz1)
       = delta3*v1*h1*(1-h1).

Hidden neuron 2 uses v2 and h2 instead. These are delta1 and delta2. They are loss derivatives, not differences from hidden labels. Hidden neurons have no target labels.

For each receiving neuron, the weight gradient is its delta multiplied by the incoming activation; its bias gradient is its delta. Thus dL/dh1.w1 = delta1*x1, dL/dout.w1 = delta3*h1, and similarly for all nine parameters. A zero input gives zero gradient for its corresponding incoming weight on that example.

## Independent verification

Freeze eight parameters and perturb the ninth by +epsilon and -epsilon. Run forward propagation twice and estimate its derivative:

numerical gradient = (L(parameter+epsilon)-L(parameter-epsilon))/(2*epsilon).

Repeat for all nine parameters, both for one example and for mean loss over all four examples. Compare with analytical backpropagation. Default epsilon is 1e-5; absolute error below 1e-6 passes. Very small epsilon can cause cancellation; large epsilon introduces approximation error. Numerical checks validate the derivatives at the tested point, not every possible input or the whole training algorithm.

## Update

Average each gradient over four examples. Update all parameters simultaneously using parameter -= learning_rate * gradient. Compare actual loss change with the first-order estimate -learning_rate * sum(gradient squared). A sufficiently small positive step along a nonzero negative gradient decreases loss locally, but a large step need not.

Backpropagation computes gradients; gradient descent uses them. They are separate operations. Numerical checking is a debugging technique, not the normal training algorithm: it requires two extra forward evaluations per parameter.

## Observe

Why does a hidden weight receive a gradient despite having no label? Why do some gradients vanish for zero inputs? Do analytical and numerical gradients agree? Does the first-order estimate improve when the learning rate is reduced?

No new architecture, model persistence or extended training loop is introduced here.
