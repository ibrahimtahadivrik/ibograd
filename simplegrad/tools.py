import numpy as np



def split_train_test(x_data, y_data, test_ratio=0.2, seed:int =None):
    x_data = np.asarray(x_data)
    y_data = np.asarray(y_data)
    assert len(x_data) == len(y_data), "x and y must be the same length"

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x_data))

    x_data = x_data[idx]
    y_data = y_data[idx]

    train_len = int(len(x_data) * (1 - test_ratio))
    return (x_data[:train_len], x_data[train_len:],
            y_data[:train_len], y_data[train_len:])
