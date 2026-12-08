import numpy as np

def scatter_add(values: np.ndarray, indices: np.ndarray, n_bins: int) -> np.ndarray:
    bins = np.arange(n_bins)
    mask = indices[:, None] == bins[None, :]
    out = np.sum(mask * values[:, None], axis=0)
    return out
