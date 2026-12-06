import numpy as np

def cumsum(a: np.ndarray) -> np.ndarray:
    cumsum = [0 for i in range(len(a))]
    cumsum[0] = a[0]
    for i in range(1,len(a)):
        cumsum[i] = cumsum[i-1] + a[i]
    return cumsum
