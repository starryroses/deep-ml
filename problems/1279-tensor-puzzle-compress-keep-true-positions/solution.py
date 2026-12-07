import numpy as np

def compress(g: np.ndarray, v: np.ndarray) -> np.ndarray:
    ans = [0 for i in range(len(g))]
    index = 0
    for i in range(len(g)):
        if g[i] == True:
            ans[index] = v[i]
            index += 1
    return ans

