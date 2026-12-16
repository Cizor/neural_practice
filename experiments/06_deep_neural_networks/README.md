# Experiment 06 — Deep neural networks

Keep XOR and binary cross-entropy fixed. Compare 2-2-1 (9 parameters), 2-4-4-1 (37), and 2-4-4-4-4-1 (77). Width also changes between shallow and medium, so only medium versus deep isolates added layers at fixed hidden width. All layers are fully connected; output always uses sigmoid.

## Run

```bash
python3 experiments/06_deep_neural_networks/neuron.py
python3 experiments/06_deep_neural_networks/neuron.py --architecture deep --activation sigmoid
python3 experiments/06_deep_neural_networks/neuron.py --architecture deep --activation relu
```

Defaults: 10000 epochs, learning rate 0.1, seed 42, six runs. Change --seed or --learning-rate to explore sensitivity. No dependencies.

## Forward pass

Each layer consumes the previous layer's activations. Each neuron calculates a weighted sum plus bias, then applies its activation. Sigmoid is familiar; ReLU is max(0,z). ReLU passes positive values unchanged and maps negative values to zero.

## Backward pass

Output delta = p-y. For each earlier neuron, sum the products of outgoing weights and downstream deltas. Multiply by its own activation derivative. Sigmoid derivative is h*(1-h); ReLU derivative is 1 for positive z and 0 for negative z (we choose 0 at zero). Weight gradient = receiving delta * incoming activation. Bias gradient = receiving delta. Average across all examples, then update simultaneously.

## Observe gradient flow

Every report prints loss, accuracy and RMS of the mean parameter gradients per layer, from first layer to output. RMS = sqrt(mean(gradient squared)); it allows comparison across layers of different sizes. Small gradients can arise from saturation, cancellation, convergence or inactive ReLUs, not just depth. Compare early epochs, not only final values.

Sigmoid derivatives never exceed 0.25, so repeated multiplication can attenuate gradients, although weights and summed paths also matter. ReLU avoids this particular attenuation on positive inputs, but inactive units can receive zero gradients. Neither activation guarantees successful learning. Same initialization distribution and learning rate are used for comparison, not optimized separately. One seed is a demonstration, not a general benchmark.

Initial analytical gradients are checked with central finite differences. ReLU at zero is nondifferentiable, so checks near a kink can fail even for correct backpropagation. The run stops on a failed check.

## Questions

Does increasing depth improve XOR accuracy? Are early-layer gradients smaller than later-layer gradients? Does changing activation alter this pattern? Does a different seed change the outcome?

No model persistence, external frameworks or new dataset. XOR accuracy measures the four training examples, not generalization.
