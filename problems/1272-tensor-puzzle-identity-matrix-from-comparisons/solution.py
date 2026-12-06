import numpy as np

def eye(n: int) -> np.ndarray:
    mat = [[0 for i in range(n)]for j in range(n)]
    for i in range(n):
        mat[i][i] = 1
    return mat

