import numpy as np

def diff(a: np.ndarray) -> np.ndarray:
    out = [0 for i in range(len(a))]
    out[0] = a[0]
    for i in range(1,len(a)):
        out[i] = a[i] - a[i-1]
    return out
