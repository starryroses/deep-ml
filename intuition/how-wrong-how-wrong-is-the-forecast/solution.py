import numpy as np
def wrongness(forecast, actual):
    forecast = np.array(forecast)
    actual = np.array(actual)
    return np.mean(np.abs(forecast-actual)**2)
