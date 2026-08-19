import numpy as np
from graphviz import Digraph
from .Tensor import Tensor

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
    t = y.relu()
    t.backward()

    g = visualize(t)
    g.render("graph", view=True)

if __name__ == '__main__':
    main()