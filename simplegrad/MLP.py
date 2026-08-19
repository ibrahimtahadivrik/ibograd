from .Tensor import Tensor
import numpy as np

class MLP:
    def __init__(self, inputDim: int,layersNums: list[int]):

        self.biases = []
        for num in layersNums:
            self.biases.append(Tensor(np.zeros(num)))

        self.weights = [Tensor(np.random.randn(inputDim, layersNums[0])*np.sqrt(2./inputDim))]
        for i in range(1, len(layersNums)):
            self.weights.append(Tensor(np.random.randn(layersNums[i-1], layersNums[i])*np.sqrt(2./layersNums[i-1])))

    def forward(self, X: Tensor):

        for i in range(len(self.weights)-1):
            X = (X @ self.weights[i] + self.biases[i]).relu()

        X = (X @ self.weights[-1] + self.biases[-1])
        return X

    def parameters(self):
        return self.weights + self.biases

    def gradDes(self, lr: float=0.01):
        parameters = self.parameters()
        for parameter in parameters:
            parameter.data = parameter.data - lr * parameter.grad

        self.zero_grad()

    def zero_grad(self):
        for i in range(len(self.weights)):
            self.weights[i].grad.fill(0)
        for i in range(len(self.biases)):
            self.biases[i].grad.fill(0)


def MSELoss(pred: Tensor, target: Tensor):
    return ((pred - target) * (pred - target)).sum() /  Tensor(np.array(pred.data.size, dtype=float))