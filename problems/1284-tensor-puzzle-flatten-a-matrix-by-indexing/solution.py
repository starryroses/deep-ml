import numpy as np

def flatten(A: np.ndarray) -> np.ndarray:
    nrows, ncols = A.shape
    indices = np.arange(nrows * ncols)
    row = indices // ncols
    col = indices % ncols
    out = A[row, col]
    return out
