import json
import random

from core import Tensor


class Module:
    def parameters(self):
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()

    def state_dict(self):
        return [p.data for p in self.parameters()]

    def load_state_dict(self, state):
        params = self.parameters()
        if len(state) != len(params):
            raise ValueError(f"Expected {len(params)} parameters, got {len(state)}")
        for p, value in zip(params, state):
            p.data = float(value)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.state_dict(), f, indent=2)

    def load(self, path):
        with open(path) as f:
            self.load_state_dict(json.load(f))


class Neuron(Module):
    def __init__(self, in_features, activation="tanh"):
        self.weights = [Tensor(random.uniform(-1, 1)) for _ in range(in_features)]
        self.bias = Tensor(random.uniform(-1, 1))
        self.activation = activation

    def __call__(self, inputs):
        out = sum((w * x for w, x in zip(self.weights, inputs)), self.bias)
        if self.activation == "tanh":
            return out.tanh()
        if self.activation == "relu":
            return out.relu()
        if self.activation == "sigmoid":
            return out.sigmoid()
        return out

    def parameters(self):
        return self.weights + [self.bias]


class Layer(Module):
    def __init__(self, in_features, out_features, activation="tanh"):
        self.neurons = [Neuron(in_features, activation) for _ in range(out_features)]

    def __call__(self, inputs):
        return [neuron(inputs) for neuron in self.neurons]

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]


class MLP(Module):
    def __init__(
        self,
        in_features,
        layer_sizes,
        activation="tanh",
        out_activation="sigmoid",
    ):
        sizes = [in_features] + layer_sizes
        self.layers = [
            Layer(
                sizes[i],
                sizes[i + 1],
                activation=out_activation if i == len(layer_sizes) - 1 else activation,
            )
            for i in range(len(layer_sizes))
        ]

    def __call__(self, inputs):
        x = inputs
        for layer in self.layers:
            x = layer(x)
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
