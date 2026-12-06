import numpy as np

def best_slope(xs, ys):
    xs = np.array(xs)
    ys = np.array(ys)
    return np.sum(xs * ys) / np.sum(xs ** 2)