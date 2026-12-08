import numpy as np

def true_distances(mask):
    mask = np.asarray(mask, dtype=bool)

    n = mask.shape[-1]
    indices = np.arange(n)

    # Previous True position
    prev_idx = np.maximum.accumulate(
        np.where(mask, indices, -1),
        axis=-1
    )

    prev = np.where(prev_idx >= 0, indices - prev_idx, -1)

    # Next True position
    next_idx = np.minimum.accumulate(
        np.where(mask, indices, n)[..., ::-1],
        axis=-1
    )[..., ::-1]

    next = np.where(next_idx < n, next_idx - indices, -1)

    return {
        "prev": prev.tolist(),
        "next": next.tolist()
    }