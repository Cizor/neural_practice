import argparse
import math
import random

DATA = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]
NAMES = ("h1.w1", "h1.w2", "h1.b", "h2.w1", "h2.w2", "h2.b", "out.w1", "out.w2", "out.b")


def sigmoid(z):
    e = math.exp(-abs(z))
    return (1 if z >= 0 else e) / (1 + e)


def forward(a, x1, x2, y):
    z1 = a[0]*x1 + a[1]*x2 + a[2]
    z2 = a[3]*x1 + a[4]*x2 + a[5]
    h1, h2 = sigmoid(z1), sigmoid(z2)
    z3 = a[6]*h1 + a[7]*h2 + a[8]
    p = sigmoid(z3)
    t = z3 if y == 0 else -z3
    loss = max(0, t) + math.log1p(math.exp(-abs(t)))
    return z1, z2, h1, h2, z3, p, loss


def backward(a, x1, x2, y, trace=False):
    z1, z2, h1, h2, z3, p, loss = forward(a, x1, x2, y)
    d3 = p-y
    slope1 = h1*(1-h1)
    slope2 = h2*(1-h2)
    dh1 = d3*a[6]
    dh2 = d3*a[7]
    d1 = dh1*slope1
    d2 = dh2*slope2
    g = [d1*x1, d1*x2, d1, d2*x1, d2*x2, d2, d3*h1, d3*h2, d3]
    if trace:
        print(f"\nFORWARD: x=({x1}, {x2}), label={y}")
        print(f"  z1={z1:.9f}, h1={h1:.9f}; z2={z2:.9f}, h2={h2:.9f}")
        print(f"  z3={z3:.9f}, p={p:.9f}, BCE={loss:.9f}")
        print("\nBACKWARD: follow the chain rule from loss to inputs")
        print(f"  dL/dz3 = p-y = {p:.9f} - {y} = {d3:.9f}")
        print(f"  dL/dh1 = dL/dz3 * out.w1 = {d3:.9f} * {a[6]:.9f} = {dh1:.9f}")
        print(f"  dh1/dz1 = h1*(1-h1) = {slope1:.9f}")
        print(f"  dL/dz1 = dL/dh1 * dh1/dz1 = {d1:.9f}")
        print(f"  dL/dh2 = dL/dz3 * out.w2 = {d3:.9f} * {a[7]:.9f} = {dh2:.9f}")
        print(f"  dh2/dz2 = h2*(1-h2) = {slope2:.9f}")
        print(f"  dL/dz2 = dL/dh2 * dh2/dz2 = {d2:.9f}")
        for name, delta, incoming, grad in zip(NAMES, [d1]*3+[d2]*3+[d3]*3,
                [x1,x2,1,x1,x2,1,h1,h2,1], g):
            print(f"  dL/d{name} = {delta:.9f} * {incoming:.9f} = {grad:.9f}")
    return g


def mean_loss(a, data):
    return sum(forward(a, *x, y)[-1] for x,y in data)/len(data)


def mean_gradient(a, data):
    rows = [backward(a, *x, y) for x,y in data]
    return [sum(row[i] for row in rows)/len(rows) for i in range(9)]


def check(a, data, epsilon, title):
    print(f"\nGRADIENT CHECK: {title}")
    print("Parameter      Loss(+eps)     Loss(-eps)     Analytical      Numerical       Abs error")
    analytical = mean_gradient(a, data)
    errors = []
    for i, name in enumerate(NAMES):
        plus, minus = a.copy(), a.copy()
        plus[i] += epsilon
        minus[i] -= epsilon
        lp, lm = mean_loss(plus,data), mean_loss(minus,data)
        numeric = (lp-lm)/(2*epsilon)
        error = abs(numeric-analytical[i])
        errors.append(error)
        print(f"{name:12} {lp:14.9f} {lm:14.9f} {analytical[i]:15.9f} {numeric:15.9f} {error:12.3e}")
    passed = max(errors) < 1e-6
    print(f"Max absolute error = {max(errors):.3e}; {'PASS' if passed else 'FAIL'} (tolerance 1e-6)")
    return passed


def main():
    parser = argparse.ArgumentParser(description="Inspect and verify backpropagation.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epsilon", type=float, default=1e-5)
    parser.add_argument("--learning-rate", type=float, default=1.0)
    parser.add_argument("--example", type=int, choices=range(4), default=1)
    args = parser.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (args.epsilon,args.learning_rate)):
        parser.error("epsilon and learning rate must be finite and positive")
    rng = random.Random(args.seed)
    a = [rng.uniform(-1,1) for _ in NAMES]
    print("Experiment 05 | Backpropagation and gradient checking")
    for name, value in zip(NAMES,a):
        print(f"  {name} = {value:.9f}")
    x,y = DATA[args.example]
    backward(a,*x,y,trace=True)
    ok1 = check(a,[(x,y)],args.epsilon,"one example")
    ok2 = check(a,DATA,args.epsilon,"all four XOR examples")
    print("\nONE BATCH GRADIENT DESCENT STEP")
    g = mean_gradient(a,DATA)
    updated = [v-args.learning_rate*d for v,d in zip(a,g)]
    for name,v,d,u in zip(NAMES,a,g,updated):
        print(f"  {name}: {v:.9f} - {args.learning_rate:g} * ({d:.9f}) = {u:.9f}")
    before, after = mean_loss(a,DATA), mean_loss(updated,DATA)
    print(f"Mean loss before = {before:.9f}")
    print(f"Mean loss after  = {after:.9f}")
    print(f"Actual change = {after-before:.9f}")
    print(f"First-order predicted change = {-args.learning_rate*sum(d*d for d in g):.9f}")
    print("The first-order estimate is approximate; a large step can increase loss.")
    if not (ok1 and ok2):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
