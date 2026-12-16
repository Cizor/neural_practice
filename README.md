# Neural Practice

Learn artificial neural networks from first principles, one independent experiment at a time. Python 3 standard library only for the first six experiments.

## Experiments

| Experiment | Concept | Status |
|---|---|---|
| [01](experiments/01_single_neuron/) | Anatomy of a single neuron and forward propagation | Complete |
| [02](experiments/02_learning_neuron/) | Supervised learning, binary cross-entropy and batch gradient descent | Complete |
| [03](experiments/03_xor_limitation/) | XOR and the limitations of a single neuron | Complete |
| [04](experiments/04_connected_neurons/) | Connected neurons and XOR | Complete |
| [05](experiments/05_backpropagation/) | Chain rule, backpropagation and numerical gradient checking | Complete |
| [06](experiments/06_deep_neural_networks/) | Deep networks, activation functions and gradient flow | Implemented |

Run from the repository root:

```bash
python3 experiments/01_single_neuron/neuron.py
python3 experiments/02_learning_neuron/neuron.py --learning-rate 1.0 --epochs 1000 --seed 42
python3 experiments/03_xor_limitation/neuron.py --learning-rate 1.0 --epochs 1000 --seed 42
python3 experiments/04_connected_neurons/neuron.py --learning-rate 1.0 --epochs 10000 --seed 42
python3 experiments/05_backpropagation/neuron.py
python3 experiments/06_deep_neural_networks/neuron.py
```

## Learning principles

- Make every mathematical operation explicit.
- Avoid unnecessary abstractions and AI frameworks initially.
- Understand why a new component is needed before introducing it.
- Keep experiments independent.

## Future roadmap (not implemented)

Save and reload trained parameters; image recognition; embeddings and latent space; generative language models; attention and transformers; mechanistic interpretability; neuralese.

The initial files are functional reconstructions of the original local experiments, not verbatim copies.
