import argparse
import math
import random

TRAINING_DATA = [
    ((0, 0), 0),
    ((0, 1), 1),
    ((1, 0), 1),
    ((1, 1), 0),
]


def forward(inputs, weights, bias, trace=False):
    products = [x * w for x, w in zip(inputs, weights)]
    weighted_sum = sum(products)
    z = weighted_sum + bias
    if not math.isfinite(z):
        raise ValueError("Non-finite logit")
    exponential = math.exp(-abs(z))
    denominator = 1 + exponential
    numerator = 1 if z >= 0 else exponential
    probability = numerator / denominator
    if trace:
        print("  Products = " + ", ".join(f"{x} × {w:.9g}" for x, w in zip(inputs, weights)))
        print("           = " + ", ".join(f"{v:.9g}" for v in products))
        print("  Weighted sum = " + " + ".join(f"{v:.9g}" for v in products) + f" = {weighted_sum:.9g}")
        print(f"  z = {weighted_sum:.9g} + {bias:.9g} = {z:.9g}")
        print(f"  exp(-|z|) = exp(-{abs(z):.9g}) = {exponential:.9g}")
        print(f"  Prediction p = {numerator:.9g} / (1 + {exponential:.9g}) = {probability:.9g}")
    return z, probability


def binary_cross_entropy(z, label):
    t = z if label == 0 else -z
    return max(0, t) + math.log1p(math.exp(-abs(t)))


def train_epoch(weights, bias, learning_rate, trace=False):
    gradients = [0.0, 0.0]
    bias_gradient = 0.0
    for inputs, label in TRAINING_DATA:
        if trace:
            print(f"\nInputs {inputs}, label y = {label}")
        z, probability = forward(inputs, weights, bias, trace)
        loss = binary_cross_entropy(z, label)
        error = probability - label
        if trace:
            t = z if label == 0 else -z
            print(f"  BCE loss = max(0, {t:.9g}) + log1p(exp(-|{t:.9g}|)) = {loss:.9g}")
            print(f"  Error dL/dz = p - y = {probability:.9g} - {label} = {error:.9g}")
        for i, value in enumerate(inputs):
            gradient = error * value
            gradients[i] += gradient
            if trace:
                print(f"  dL/dw{i+1} = {error:.9g} × {value} = {gradient:.9g}")
        bias_gradient += error
        if trace:
            print(f"  dL/db  = {error:.9g} × 1 = {error:.9g}")
    count = len(TRAINING_DATA)
    updated_weights = []
    if trace:
        print("\nAverage the four gradients for each parameter, then update once")
    for name, value, total in zip(("w1", "w2", "b"), [*weights, bias], [*gradients, bias_gradient]):
        mean_gradient = total / count
        step = learning_rate * mean_gradient
        updated = value - step
        if trace:
            print(f"  Mean dL/d{name} = {total:.9g} / {count} = {mean_gradient:.9g}")
            print(f"  Step for {name} = {learning_rate:g} × ({mean_gradient:.9g}) = {step:.9g}")
            print(f"  New {name} = {value:.9g} - ({step:.9g}) = {updated:.9g}")
        updated_weights.append(updated)
    return updated_weights[:2], updated_weights[2]


def evaluate(weights, bias):
    total_loss = 0.0
    correct = 0
    for inputs, label in TRAINING_DATA:
        z, probability = forward(inputs, weights, bias)
        total_loss += binary_cross_entropy(z, label)
        correct += int(int(probability >= 0.5) == label)
    return total_loss / len(TRAINING_DATA), correct / len(TRAINING_DATA)


def print_predictions(title, weights, bias):
    print(f"\n{title}")
    print("Inputs      Label  Probability  Class")
    for inputs, label in TRAINING_DATA:
        _, p = forward(inputs, weights, bias)
        print(f"{str(inputs):12}{label:<7}{p:<13.6f}{int(p >= 0.5)}")


def print_progress(title, weights, bias):
    loss, accuracy = evaluate(weights, bias)
    params = ", ".join(f"w{i+1} = {w:.6f}" for i, w in enumerate(weights))
    print(f"{title} | loss = {loss:.6f} | accuracy = {accuracy:.1%} | {params}, b = {bias:.6f}")


def inference(weights, bias):
    print("\nInteractive inference. Enter two numbers separated by spaces, or q to quit.")
    while True:
        try:
            raw = input("x1 x2> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if raw.lower() == "q":
            return
        try:
            inputs = [float(v) for v in raw.split()]
            if len(inputs) != 2 or not all(math.isfinite(v) for v in inputs):
                raise ValueError("Enter exactly two finite numbers.")
            _, p = forward(inputs, weights, bias, trace=True)
            print(f"  Trained output = {p:.9g}, class = {int(p >= 0.5)}")
        except ValueError as exc:
            print(exc)


def main():
    parser = argparse.ArgumentParser(description="Attempt to train one neuron on XOR.")
    parser.add_argument("--learning-rate", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or args.epochs <= 0:
        parser.error("Learning rate and epochs must be positive; learning rate must be finite.")
    rng = random.Random(args.seed)
    weights = [rng.uniform(-1, 1) for _ in range(2)]
    bias = rng.uniform(-1, 1)
    print("Experiment 03 | The XOR Problem")
    print(f"Learning rate = {args.learning_rate:g}, epochs = {args.epochs}, seed = {args.seed}")
    print_predictions("Initial predictions", weights, bias)
    print_progress("Initial parameters", weights, bias)
    for epoch in range(1, args.epochs + 1):
        if epoch == 1:
            print("\nEpoch 1 | Per-example loss and gradient trace")
        weights, bias = train_epoch(weights, bias, args.learning_rate, trace=epoch == 1)
        if epoch == 1 or epoch % max(1, args.epochs // 10) == 0 or epoch == args.epochs:
            print_progress(f"After epoch {epoch}", weights, bias)
    print_predictions("Final predictions", weights, bias)
    print(f"\nReference minimum mean BCE = ln(2) = {math.log(2):.9f}")
    print("A single sigmoid neuron cannot classify all four XOR examples correctly.")
    inference(weights, bias)


if __name__ == "__main__":
    main()
