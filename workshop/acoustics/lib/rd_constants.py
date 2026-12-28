import numpy as np
from frontdata import DATA
def array(key):
    with np.load(DATA/'fields.npz',allow_pickle=False)as x:return x[key]
