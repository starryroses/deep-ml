import numpy as np

def triu_ones(n):
    i = np.arange(n)[:, np.newaxis]
    j = np.arange(n)[np.newaxis, :]
    return (i <= j).astype(float)