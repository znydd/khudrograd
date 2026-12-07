import math
from typing import Any


class Function:
    forward: Any
    backward: Any

    @classmethod
    def apply(cls, *args):
        result = Tensor(cls.forward(*args))
        for arg in args:
            if isinstance(arg, Tensor):
                result.inputs.add(arg)
        result.op = cls.__name__
        result.grad_fn = lambda grad: cls.backward(*args, grad)
        return result


class Add(Function):
    @staticmethod
    def forward(a, b):
        return a.data + b.data

    @staticmethod
    def backward(a, b, grad_output):
        a.grad += grad_output
        b.grad += grad_output


class Neg(Function):
    @staticmethod
    def forward(a):
        return -a.data

    @staticmethod
    def backward(a, grad_output):
        a.grad += -grad_output


class Sub(Function):
    @staticmethod
    def forward(a, b):
        return a.data - b.data

    @staticmethod
    def backward(a, b, grad_output):
        a.grad += grad_output
        b.grad += -grad_output


class Mul(Function):
    @staticmethod
    def forward(a, b):
        return a.data * b.data

    @staticmethod
    def backward(a, b, grad_output):
        a.grad += grad_output * b.data
        b.grad += grad_output * a.data


class Div(Function):
    @staticmethod
    def forward(a, b):
        return a.data / b.data

    @staticmethod
    def backward(a, b, grad_output):
        a.grad += grad_output / b.data
        b.grad += -grad_output * a.data / (b.data**2)


class Pow(Function):
    @staticmethod
    def forward(a, power):
        return a.data**power

    @staticmethod
    def backward(a, power, grad_output):
        a.grad += (power * (a.data ** (power - 1))) * grad_output


class Tanh(Function):
    @staticmethod
    def forward(a):
        x = max(-100.0, min(100.0, a.data))
        return (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)

    @staticmethod
    def backward(a, grad_output):
        t = Tanh.forward(a)
        a.grad += (1.0 - t**2) * grad_output


class Sigmoid(Function):
    @staticmethod
    def forward(a):
        x = max(-500.0, min(500.0, a.data))
        return 1.0 / (1.0 + math.exp(-x))

    @staticmethod
    def backward(a, grad_output):
        s = Sigmoid.forward(a)
        a.grad += s * (1.0 - s) * grad_output


class ReLU(Function):
    @staticmethod
    def forward(a):
        return a.data if a.data > 0 else 0.0

    @staticmethod
    def backward(a, grad_output):
        a.grad += (1.0 if a.data > 0 else 0.0) * grad_output


class Log(Function):
    @staticmethod
    def forward(a):
        x = max(1e-7, a.data)
        return math.log(x)

    @staticmethod
    def backward(a, grad_output):
        x = max(1e-7, a.data)
        a.grad += grad_output / x


class Tensor:
    def __init__(self, data):
        self.data = float(data)
        self.grad = 0.0
        self.grad_fn = None
        self.inputs = set()
        self.op = ""

    @staticmethod
    def _ensure_tensor(x):
        return x if isinstance(x, Tensor) else Tensor(x)

    def __add__(self, other):
        return Add.apply(self, self._ensure_tensor(other))

    def __radd__(self, other):
        return Add.apply(self._ensure_tensor(other), self)

    def __neg__(self):
        return Neg.apply(self)

    def __sub__(self, other):
        return Sub.apply(self, self._ensure_tensor(other))

    def __rsub__(self, other):
        return Sub.apply(self._ensure_tensor(other), self)

    def __mul__(self, other):
        return Mul.apply(self, self._ensure_tensor(other))

    def __rmul__(self, other):
        return Mul.apply(self._ensure_tensor(other), self)

    def __truediv__(self, other):
        return Div.apply(self, self._ensure_tensor(other))

    def __rtruediv__(self, other):
        return Div.apply(self._ensure_tensor(other), self)

    def __pow__(self, power):
        assert isinstance(power, (int, float)), "Pow only supports int/float exponents"
        return Pow.apply(self, power)

    def tanh(self):
        return Tanh.apply(self)

    def sigmoid(self):
        return Sigmoid.apply(self)

    def relu(self):
        return ReLU.apply(self)

    def log(self):
        return Log.apply(self)

    def backward(self):
        self.grad = 1.0

        topo = []
        visited = set()

        def build_topo(node):
            if node not in visited:
                visited.add(node)
                for inp in node.inputs:
                    build_topo(inp)
                topo.append(node)

        build_topo(self)

        for node in reversed(topo):
            if node.grad_fn:
                node.grad_fn(node.grad)

    def zero_grad(self):
        self.grad = 0.0

    def __repr__(self):
        op_str = f", op={self.op!r}" if self.op else ""
        return f"Tensor(data={self.data:.4f}, grad={self.grad:.4f}{op_str})"
