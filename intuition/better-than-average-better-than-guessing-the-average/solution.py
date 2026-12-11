import numpy as np

def fit_score(actual, predicted):
    actual = np.array(actual)
    predicted = np.array(predicted)
    model_error = np.sum((actual - predicted)**2)
    baseline_error = np.sum((actual - np.mean(actual))**2)
    return 1 - (model_error / baseline_error)