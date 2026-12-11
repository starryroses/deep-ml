import numpy as np
def careful_slope(xs, ys, caution):
    xs = np.array(xs)
    ys = np.array(ys)
    num = np.sum(xs*ys)
    deno = np.sum(xs**2) + caution
    return num/deno    
