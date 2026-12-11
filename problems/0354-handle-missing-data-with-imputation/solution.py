import numpy as np

def impute_missing_data(data: np.ndarray, strategy: str = 'mean') -> np.ndarray:
    for i in range(data.shape[1]):
        col = data[:,i]
        if strategy == 'mean':
            value = np.nanmean(col)
        elif strategy == 'median':
            value = np.nanmedian(col)
        elif strategy == 'mode':
            values,counts = np.unique(col[~np.isnan(col)],return_counts=True)
            value = values[np.argmax(counts)]
        data[np.isnan(col),i] = value
    return data  

