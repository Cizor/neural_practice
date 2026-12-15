import argparse
import math
import random

DATA = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]
NAMES = ("h1.w1", "h1.w2", "h1.b", "h2.w1", "h2.w2", "h2.b", "out.w1", "out.w2", "out.b")


def sigmoid(z):
    e = math.exp(-abs(z))
    return (1 if z >= 0 else e) / (1 + e)


def forward(x1, x2, a, trace=False):
    z1 = a[0]*x1 + a[1]*x2 + a[2]
    h1 = sigmoid(z1)
    z2 = a[3]*x1 + a[4]*x2 + a[5]
    h2 = sigmoid(z2)
    z3 = a[6]*h1 + a[7]*h2 + a[8]
    p = sigmoid(z3)
    if trace:
        print(f"  h1: z = {a[0]:.9g} * {x1} + {a[1]:.9g} * {x2} + {a[2]:.9g} = {z1:.9g}; sigmoid = {h1:.9g}")
        print(f"  h2: z = {a[3]:.9g} * {x1} + {a[4]:.9g} * {x2} + {a[5]:.9g} = {z2:.9g}; sigmoid = {h2:.9g}")
        print(f"  out: z = {a[6]:.9g} * {h1:.9g} + {a[7]:.9g} * {h2:.9g} + {a[8]:.9g} = {z3:.9g}; sigmoid = {p:.9g}")
    return h1, h2, z3, p


def loss(z, y):
    t = z if y == 0 else -z
    return max(0, t) + math.log1p(math.exp(-abs(t)))


def train_epoch(a, rate, trace=False):
    gradients = [0.0] * 9
    for (x1, x2), y in DATA:
        if trace:
            print(f"\nInputs ({x1}, {x2}), label = {y}")
        h1, h2, z, p = forward(x1, x2, a, trace)
        delta_out = p - y
        delta_h1 = delta_out * a[6] * h1 * (1-h1)
        delta_h2 = delta_out * a[7] * h2 * (1-h2)
        sample = [delta_h1*x1, delta_h1*x2, delta_h1,
                  delta_h2*x1, delta_h2*x2, delta_h2,
                  delta_out*h1, delta_out*h2, delta_out]
        if trace:
            print(f"  BCE = {loss(z,y):.9g}")
            print(f"  Output delta = {p:.9g} - {y} = {delta_out:.9g}")
            print(f"  Hidden 1 delta = {delta_out:.9g} * {a[6]:.9g} * {h1:.9g} * (1 - {h1:.9g}) = {delta_h1:.9g}")
            print(f"  Hidden 2 delta = {delta_out:.9g} * {a[7]:.9g} * {h2:.9g} * (1 - {h2:.9g}) = {delta_h2:.9g}")
        for i, g in enumerate(sample):
            gradients[i] += g / len(DATA)
            if trace:
                print(f"  dL/d{NAMES[i]} = {g:.9g}")
    updated = []
    if trace:
        print("\nBatch update (all gradients computed before changing any parameter)")
    for name, value, g in zip(NAMES, a, gradients):
        new = value - rate*g
        updated.append(new)
        if trace:
            print(f"  {name}: {value:.9g} - {rate:g} * ({g:.9g}) = {new:.9g}")
    return updated


def evaluate(a, table=False):
    total = 0.0
    correct = 0
    if table:
        print("Inputs    Label  Hidden 1   Hidden 2   Probability  Class")
    for (x1, x2), y in DATA:
        h1, h2, z, p = forward(x1, x2, a)
        c = int(p >= 0.5)
        correct += int(c == y)
        total += loss(z, y)
        if table:
            print(f"({x1}, {x2})    {y}      {h1:.6f}   {h2:.6f}   {p:.6f}     {c}")
    return total/len(DATA), correct/len(DATA)


def report(title, a, table=False):
    l, acc = evaluate(a, table)
    print(f"{title} | loss = {l:.6f} | accuracy = {acc:.1%}")
    print("  " + ", ".join(f"{n}={v:.6f}" for n,v in zip(NAMES,a)))


def main():
    parser = argparse.ArgumentParser(description="Solve XOR with three sigmoid neurons.")
    parser.add_argument("--learning-rate", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demo-only", action="store_true")
    parser.add_argument("--no-inference", action="store_true")
    args = parser.parse_args()
    if args.epochs <= 0 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Use positive epochs and a finite positive learning rate.")
    print("Experiment 04 | Connecting Neurons")
    print("\nStage 1: manually constructed XOR network (not trained)")
    # h1 approximates OR; h2 approximates NAND; output approximates AND.
    manual = [10, 10, -5, -10, -10, 15, 10, 10, -15]
    report("Manual network", manual, True)
    if args.demo_only:
        return
    print("\nStage 2: train a fresh network from random parameters")
    rng = random.Random(args.seed)
    a = [rng.uniform(-1, 1) for _ in range(9)]
    report("Initial", a, True)
    for epoch in range(1, args.epochs+1):
        if epoch == 1:
            print("\nEpoch 1 | Forward and backward calculations")
        a = train_epoch(a, args.learning_rate, epoch == 1)
        if epoch == 1 or epoch % max(1,args.epochs//10) == 0 or epoch == args.epochs:
            report(f"Epoch {epoch}", a)
    print("\nFinal predictions")
    report("Trained network", a, True)
    if args.no_inference:
        return
    print("\nInference: enter two binary inputs or q to quit.")
    while True:
        try:
            raw = input("x1 x2> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if raw.lower() == "q":
            break
        parts = raw.split()
        if len(parts) != 2 or any(v not in ("0","1") for v in parts):
            print("Enter two binary digits separated by spaces.")
            continue
        _, _, _, p = forward(int(parts[0]), int(parts[1]), a, True)
        print(f"  Probability = {p:.9g}, class = {int(p >= 0.5)}")


if __name__ == "__main__":
    main()
