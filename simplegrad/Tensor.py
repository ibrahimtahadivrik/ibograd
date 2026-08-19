import numpy as np

class Tensor:
    counter = 1

    def __init__(self, data):
        self.data = np.asarray(data, dtype=float)
        self.grad = np.zeros_like(self.data)
        self.parents = []
        self.op = ""
        self.backward_fn = lambda: None
        self.id = Tensor.counter
        Tensor.counter += 1


    def __add__(self, other):
        new = Tensor(self.data + other.data)
        new.parents = [self, other]
        new.op = "+"

        def backward():
            self.grad += unbroadcast(new.grad, self.data.shape)
            other.grad += unbroadcast(new.grad, other.data.shape)

        new.backward_fn = backward
        return new

    def __sub__(self, other):
        new = Tensor(self.data - other.data)
        new.parents = [self, other]
        new.op = "-"

        def backward():
            self.grad += unbroadcast(new.grad, self.data.shape)
            other.grad -= unbroadcast(new.grad, other.data.shape)

        new.backward_fn = backward
        return new

    def __mul__(self, other):
        new = Tensor(self.data *other.data)
        new.parents = [self, other]
        new.op = "*"

        def backward():
            self.grad += unbroadcast(other.data * new.grad, self.data.shape)
            other.grad += unbroadcast(self.data * new.grad, other.data.shape)

        new.backward_fn = backward
        return new

    def __matmul__(self, other):
        new = Tensor(self.data @ other.data)
        new.parents = [self, other]
        new.op = "@"

        def backward():
            self.grad += new.grad @ other.data.T
            other.grad += self.data.T @ new.grad

        new.backward_fn = backward
        return new

    def __truediv__(self, other):
        new = Tensor(self.data / other.data)
        new.parents = [self, other]
        new.op = "/"
        def backward():
            self.grad += unbroadcast(new.grad / other.data, self.data.shape)
            other.grad -= unbroadcast(self.data * new.grad / other.data**2, other.data.shape)

        new.backward_fn = backward
        return new

    def sum(self):
        new = Tensor(np.sum(self.data))
        new.parents = [self]
        new.op = "sum"

        def backward():
            self.grad += np.ones_like(self.data) * new.grad

        new.backward_fn = backward
        return new

    def relu(self):
        new = Tensor(np.maximum(0, self.data))
        new.parents = [self]
        new.op = "ReLu"

        def backward():
            self.grad += (self.data > 0) * new.grad

        new.backward_fn = backward
        return new

    def backward(self):
        topo = []
        visited = set()

        def build_topo(node):
            if node not in visited:
                visited.add(node)
                for parent in node.parents:
                    build_topo(parent)
                topo.append(node)

        build_topo(self)

        self.grad = 1.0

        for v in reversed(topo):
            v.backward_fn()

def unbroadcast(grad, shape):
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)

    for axis, size in enumerate(shape):

        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)

    return grad