import math


def read_number(prompt):
    while True:
        try:
            value = float(input(prompt))
            if math.isfinite(value):
                return value
        except ValueError:
            pass
        print("Enter a finite number.")


def main():
    print("Experiment 01 | Anatomy of an Artificial Neuron")
    inputs = [read_number(f"x{i} = ") for i in range(1, 4)]
    weights = [read_number(f"w{i} = ") for i in range(1, 4)]
    bias = read_number("Bias b = ")
    products = []
    subtotal = 0.0
    for i, (x, w) in enumerate(zip(inputs, weights), 1):
        product = x * w
        products.append(product)
        subtotal += product
        print(f"x{i} * w{i} = {x} * {w} = {product}; subtotal = {subtotal}")
    print(f"Weighted sum = {subtotal}")
    z = subtotal + bias
    print(f"z = {subtotal} + {bias} = {z}")
    if not math.isfinite(z):
        raise ValueError("Non-finite weighted sum")
    exponential = math.exp(-abs(z))
    numerator = 1.0 if z >= 0 else exponential
    denominator = 1.0 + exponential
    print(f"exp(-|z|) = {exponential}")
    print(f"Numerator = {numerator}")
    print(f"Denominator = {denominator}")
    print(f"Sigmoid output = {numerator / denominator}")


if __name__ == "__main__":
    main()
