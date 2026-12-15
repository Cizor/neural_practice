# Experiment 04 — Connecting neurons

Experiment 03 proved that one sigmoid neuron cannot classify XOR perfectly. Keep the same four labeled examples and change only the model architecture: two inputs, two hidden sigmoid neurons and one sigmoid output neuron (six weights, three biases).

## Run

```bash
python3 experiments/04_connected_neurons/neuron.py --demo-only
python3 experiments/04_connected_neurons/neuron.py --learning-rate 1.0 --epochs 10000 --seed 42
```

Use --no-inference for a noninteractive run. Enter q to exit inference. No external dependencies.

## Stage 1: forward propagation with manually chosen parameters

h1 = sigmoid(10*x1 + 10*x2 - 5) approximates OR.
h2 = sigmoid(-10*x1 - 10*x2 + 15) approximates NAND.
p = sigmoid(10*h1 + 10*h2 - 15) approximates AND.

The combination AND(OR(x1,x2), NAND(x1,x2)) represents XOR. Hidden activations are continuous probabilities-like values, not thresholded binary classes. Only the final prediction is thresholded. The manual parameters demonstrate representational capacity, not learning.

## Stage 2: learning all nine parameters

Discard the manual parameters and initialize nine fresh random numbers. For each example:

1. Compute h1 and h2 from the original inputs.
2. Feed h1 and h2 into the output neuron to compute p.
3. Compute binary cross-entropy using the output logit.
4. Compute output delta = p-y, just as in Experiment 02.
5. Propagate that error backward: hidden delta_i = output delta * output weight_i * h_i * (1-h_i).
6. Each weight gradient equals its receiving neuron's delta times its incoming activation. Each bias gradient equals its neuron's delta.
7. Average all four examples' gradients, then update all nine parameters simultaneously.

Hidden neurons have no supplied labels. The chain rule tells us how changing their parameters affects the final loss. This is backpropagation, introduced here operationally; a dedicated derivation follows in Experiment 05.

## Observe

Compare the manual and trained predictions, the hidden activations and the loss trajectory with Experiment 03. The default seed and learning rate are chosen to demonstrate successful XOR learning. Other seeds or learning rates may converge slowly or fail; multilayer optimization is nonconvex. Hidden units need not learn OR and NAND specifically, and multiple solutions exist.

The four XOR examples are the entire binary input domain; accuracy is training accuracy. Parameters remain in memory. No model persistence or additional layers are implemented.

## Key insight

A composition of nonlinear neurons can express relationships that a single linear decision boundary cannot. Without nonlinear hidden activations, stacking affine layers would still be equivalent to one affine transformation.
