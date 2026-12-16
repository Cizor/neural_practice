import argparse
import math
import random

DATA = [([0,0],0), ([0,1],1), ([1,0],1), ([1,1],0)]
ARCHITECTURES = [[2,2,1], [2,4,4,1], [2,4,4,4,4,1]]


def sigmoid(z):
    e = math.exp(-abs(z))
    return (1 if z >= 0 else e)/(1+e)


def initialize(sizes, seed):
    rng = random.Random(seed)
    return [[[rng.uniform(-1,1) for _ in range(n+1)]
             for _ in range(m)] for n,m in zip(sizes,sizes[1:])]


def forward(layers, x, activation):
    activations = [x]
    logits = []
    for i, layer in enumerate(layers):
        z = [sum(w*v for w,v in zip(row[:-1],activations[-1]))+row[-1]
             for row in layer]
        logits.append(z)
        activations.append([sigmoid(v) if activation == "sigmoid" or i == len(layers)-1
                            else max(0,v) for v in z])
    return activations, logits


def loss_and_gradient(layers, x, y, activation):
    a,z = forward(layers,x,activation)
    p = a[-1][0]
    t = z[-1][0] if y == 0 else -z[-1][0]
    loss = max(0,t)+math.log1p(math.exp(-abs(t)))
    deltas = [None]*len(layers)
    deltas[-1] = [p-y]
    for i in range(len(layers)-2,-1,-1):
        deltas[i] = []
        for j,h in enumerate(a[i+1]):
            signal = sum(row[j]*d for row,d in zip(layers[i+1],deltas[i+1]))
            slope = h*(1-h) if activation == "sigmoid" else float(z[i][j]>0)
            deltas[i].append(signal*slope)
    gradients = [[[d*v for v in a[i]+[1]] for d in ds]
                 for i,ds in enumerate(deltas)]
    return loss, gradients


def batch(layers, activation):
    g = [[[0.0 for _ in row] for row in layer] for layer in layers]
    loss = 0
    for x,y in DATA:
        l, sample = loss_and_gradient(layers,x,y,activation)
        loss += l/len(DATA)
        for i,layer in enumerate(sample):
            for j,row in enumerate(layer):
                for k,v in enumerate(row):
                    g[i][j][k] += v/len(DATA)
    return loss,g


def evaluate(layers, activation):
    loss = 0
    correct = 0
    for x,y in DATA:
        a,z = forward(layers,x,activation)
        t = z[-1][0] if y == 0 else -z[-1][0]
        loss += (max(0,t)+math.log1p(math.exp(-abs(t))))/len(DATA)
        correct += int(int(a[-1][0]>=0.5)==y)
    return loss,correct/len(DATA)


def gradient_rms(g):
    values = [v for row in g for v in row]
    return math.sqrt(sum(v*v for v in values)/len(values))


def report(epoch,layers,activation):
    loss,acc = evaluate(layers,activation)
    _,g = batch(layers,activation)
    print(f"Epoch {epoch:5} | loss={loss:.8f} | accuracy={acc:.0%} | gradient RMS: "+
          " -> ".join(f"{gradient_rms(layer):.3e}" for layer in g))


def check_gradients(layers, activation):
    _,g = batch(layers,activation)
    eps = 1e-5
    errors = []
    for i,layer in enumerate(layers):
        for j,row in enumerate(layer):
            for k,v in enumerate(row):
                row[k] = v+eps
                plus = evaluate(layers,activation)[0]
                row[k] = v-eps
                minus = evaluate(layers,activation)[0]
                row[k] = v
                errors.append(abs((plus-minus)/(2*eps)-g[i][j][k]))
    error = max(errors)
    print(f"Initial gradient check: max error={error:.3e}; {'PASS' if error<1e-6 else 'FAIL'}")
    return error<1e-6


def run(sizes,activation,args):
    layers = initialize(sizes,args.seed)
    count = sum(len(row) for layer in layers for row in layer)
    print(f"\nArchitecture: {sizes} | hidden activation: {activation} | parameters: {count}")
    if not check_gradients(layers,activation):
        print("Gradient check failed; stopping this run. ReLU may be nondifferentiable at zero.")
        return False
    report(0,layers,activation)
    for epoch in range(1,args.epochs+1):
        _,g = batch(layers,activation)
        for i,layer in enumerate(layers):
            for j,row in enumerate(layer):
                for k in range(len(row)):
                    row[k] -= args.learning_rate*g[i][j][k]
        if epoch==1 or epoch%max(1,args.epochs//10)==0 or epoch==args.epochs:
            report(epoch,layers,activation)
    print("Final predictions:")
    for x,y in DATA:
        a,_ = forward(layers,x,activation)
        print(f"  {x} label={y} probability={a[-1][0]:.6f} class={int(a[-1][0]>=0.5)}")
    return True


def main():
    p = argparse.ArgumentParser(description="Compare depth and gradient flow on XOR.")
    p.add_argument("--epochs",type=int,default=10000)
    p.add_argument("--learning-rate",type=float,default=0.1)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--activation",choices=["sigmoid","relu","both"],default="both")
    p.add_argument("--architecture",choices=["all","shallow","medium","deep"],default="all")
    args = p.parse_args()
    if args.epochs<1 or not math.isfinite(args.learning_rate) or args.learning_rate<=0:
        p.error("epochs and learning rate must be positive and finite")
    print("Experiment 06 | Depth and gradient flow")
    print("Gradient RMS columns run from first trainable layer to output layer.")
    architectures = ARCHITECTURES if args.architecture=="all" else [ARCHITECTURES[["shallow","medium","deep"].index(args.architecture)]]
    ok = True
    for sizes in architectures:
        for activation in (["sigmoid","relu"] if args.activation=="both" else [args.activation]):
            ok = run(sizes,activation,args) and ok
    if not ok:
        raise SystemExit(1)


if __name__=="__main__":
    main()
