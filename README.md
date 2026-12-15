# Neural Practice

Learn artificial neural networks from first principles, one independent experiment at a time. Python 3 standard library only for the first two experiments.

## Experiments

| Experiment | Concept | Status |
|---|---|---|
| [01](experiments/01_single_neuron/) | Anatomy of a single neuron and forward propagation | Complete |
| [02](experiments/02_learning_neuron/) | Supervised learning, binary cross-entropy and batch gradient descent | Complete |

Run from the repository root:

```bash
python3 experiments/01_single_neuron/neuron.py
python3 experiments/02_learning_neuron/neuron.py --learning-rate 1.0 --epochs 1000 --seed 42
```

## Learning principles

- Make every mathematical operation explicit.
- Avoid unnecessary abstractions and AI frameworks initially.
- Understand why a new component is needed before introducing it.
- Keep experiments independent.

## Future roadmap (not implemented)

Save and reload trained parameters; XOR and single-neuron limitations; connected neurons; backpropagation; deep networks; image recognition; embeddings and latent space; generative language models; attention and transformers; mechanistic interpretability; neuralese.

The initial files are functional reconstructions of the original local experiments, not verbatim copies.
