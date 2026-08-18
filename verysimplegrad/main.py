from graphviz import Digraph

class Value:
    counter = 0

    def __init__(self, data):
        self.data = data
        self.grad = 0.0
        self.parents = []
        self.op = ""
        self.backward_fn = lambda : None
        self.id = Value.counter
        Value.counter += 1

    def __add__(self, other):
        new = Value(self.data + other.data)
        new.parents = [self, other]
        new.op = "+"

        def backward():
            other.grad += new.grad
            self.grad += new.grad

        new.backward_fn = backward

        return new

    def __mul__(self, other):
        new = Value(self.data * other.data)
        new.parents = [self, other]
        new.op = "*"

        def backward():
            other.grad += new.grad*self.data
            self.grad += new.grad*other.data

        new.backward_fn = backward

        return new

    def __sub__(self, other):
        new = Value(self.data - other.data)
        new.parents = [self, other]

        def backward():
            other.grad -= new.grad
            self.grad += new.grad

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
            f"data={v.data:.3f}\ngrad={v.grad:.3f}\nop={v.op}\nid={v.id}"
        )

        for parent in v.parents:
            graph.node(
                str(parent.id),
                f"data={parent.data:.3f}\ngrad={parent.grad:.3f}"
            )

            graph.edge(str(parent.id), str(v.id))
            build(parent)

    build(root)

    return graph


def main():
    x = Value(2)
    y = Value(3)

    z = x * y
    w = z + x
    w.backward()

    g = visualize(w)
    g.render("graph", view=True)

if __name__ == '__main__':
    main()