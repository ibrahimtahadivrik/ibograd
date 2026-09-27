import numpy as np
from .Tensor import Tensor

def MSELoss(pred: Tensor, target: Tensor):
    return ((pred - target) * (pred - target)).sum() /  Tensor(np.array(pred.data.size, dtype=float))

