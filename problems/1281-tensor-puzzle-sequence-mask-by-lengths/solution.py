import numpy as np

def sequence_mask(values, lengths):
    positions = np.arange(values.shape[1])
    mask = positions < lengths[:, None]
    return np.where(mask, values, 0)