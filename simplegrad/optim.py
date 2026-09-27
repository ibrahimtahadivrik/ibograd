import numpy as np


class SGD:
    def __init__(self, parameters, lr: float=0.01, momentum: float=0.0):
        self.parameters = parameters
        self.lr = lr
        self.momentum = momentum

        self.velocities = []
        for parameter in self.parameters:
            self.velocities.append(np.zeros_like(parameter.data))

    def step(self):
        for i in range(len(self.parameters)):
            parameter = self.parameters[i]

            self.velocities[i] = (self.momentum * self.velocities[i]
                                  + parameter.grad)

            parameter.data = parameter.data - self.lr * self.velocities[i]

    def zero_grad(self):
        for parameter in self.parameters:
            parameter.grad.fill(0)


class Adam:
    def __init__(self, parameters, lr: float=0.001, beta1: float=0.9,
                 beta2: float=0.999, epsilon: float=1e-8):
        self.parameters = parameters
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.t = 0

        self.firstMoments = []
        self.secondMoments = []
        for parameter in self.parameters:
            self.firstMoments.append(np.zeros_like(parameter.data))
            self.secondMoments.append(np.zeros_like(parameter.data))

    def step(self):
        self.t += 1

        for i in range(len(self.parameters)):
            parameter = self.parameters[i]

            self.firstMoments[i] = (self.beta1 * self.firstMoments[i]
                                    + (1 - self.beta1) * parameter.grad)
            self.secondMoments[i] = (self.beta2 * self.secondMoments[i]
                                     + (1 - self.beta2) * parameter.grad**2)

            firstMomentHat = self.firstMoments[i] / (1 - self.beta1**self.t)
            secondMomentHat = self.secondMoments[i] / (1 - self.beta2**self.t)

            parameter.data = (parameter.data
                              - self.lr * firstMomentHat
                              / (np.sqrt(secondMomentHat) + self.epsilon))

    def zero_grad(self):
        for parameter in self.parameters:
            parameter.grad.fill(0)


class AdamW(Adam):
    def __init__(self, parameters, lr: float=0.001, beta1: float=0.9,
                 beta2: float=0.999, epsilon: float=1e-8,
                 weightDecay: float=0.01, decayParameters=None):
        super().__init__(parameters, lr, beta1, beta2, epsilon)
        self.weightDecay = weightDecay
        self.decayParameters = (self.parameters if decayParameters is None
                                else decayParameters)

    def step(self):
        for parameter in self.decayParameters:
            parameter.data = parameter.data - self.lr * self.weightDecay * parameter.data

        super().step()
