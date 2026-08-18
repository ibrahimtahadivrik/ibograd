import numpy as np
from graphviz import Digraph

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

    def sum(self):
        new = Tensor(np.sum(self.data))
        new.parents = [self]
        new.op = "sum"

        def backward():
            self.grad += np.ones_like(self.data) * new.grad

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


def visualize(root):
    graph = Digraph(format="png")
    visited = set()

    def build(v):
        if v in visited:
            return

        visited.add(v)

        graph.node(
            str(v.id),
            f"data={v.data}\ngrad={v.grad}\nop={v.op}\nid={v.id}"
        )

        for parent in v.parents:
            graph.edge(str(parent.id), str(v.id))
            build(parent)

    build(root)

    return graph

def main():
    x = Tensor(np.array([[1., 2.],
                         [3., 4.]]))

    w = Tensor(np.array([[5., 6.],
                         [7., 8.]]))

    y = x @ w
    loss = y.sum()
    loss.backward()

    g = visualize(loss)
    g.render("graph", view=True)

if __name__ == '__main__':
    main()