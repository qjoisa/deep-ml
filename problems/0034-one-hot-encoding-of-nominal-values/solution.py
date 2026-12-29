import numpy as np

def to_categorical(x, n_col=None):
    # Your code here
    u = np.unique(x)

    if n_col is None: 
        n_col = u.shape[0] 

    out = np.zeros((x.shape[0],n_col))

    out[np.arange(len(x)),x] = 1

    return out