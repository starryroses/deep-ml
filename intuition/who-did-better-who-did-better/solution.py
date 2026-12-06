import numpy as np
def standout(score, class_scores):
    mean = np.mean(class_scores)
    std = np.std(class_scores)
    if std == 0:
        return 0 
    return (score - mean) / std