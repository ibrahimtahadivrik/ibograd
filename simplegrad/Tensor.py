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
            self.grad += new.grad
            other.grad += new.grad

        new.backward_fn = backward
        return new

    def __sub__(self, other):
        new = Tensor(self.data - other.data)
        new.parents = [self, other]
        new.op = "-"

        def backward():
            self.grad += new.grad
            other.grad -= new.grad

        new.backward_fn = backward
        return new

    def __mul__(self, other):
        new = Tensor(self.data *other.data)
        new.parents = [self, other]
        new.op = "*"

        def backward():
            self.grad += other.data * new.grad
            other.grad += self.data * new.grad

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
            self.grad += new.grad / other.data
            other.grad -= self.data * new.grad / other.data**2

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