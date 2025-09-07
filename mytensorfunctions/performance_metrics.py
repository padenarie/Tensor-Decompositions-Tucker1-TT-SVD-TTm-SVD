from mytensorfunctions.multilinear_operations import my_inner_prod
from mytensorfunctions.TT_SVD import Tensor_recon
import numpy as np
from mytensorfunctions.Tucker1 import Tuck1_tensordot


# Approximation error, give list of cores for TT-SVD as input and give final core for Tucker 1 as input
"""
Compute the normalized proximity error between two tensors or TT representations.
Args:
    GA (dict or np.ndarray): First TT core dictionary or tensor.
    UA (dict or list of np.ndarray): First factor matrices for Tucker-1 or list of TT cores.
    GB (dict or np.ndarray): Second TT core dictionary or tensor.
    UB (dict or list of np.ndarray): Second factor matrices for Tucker-1 or list of TT cores.
    method (str): 'TTSVD' for TT-SVD method, 'Tuck1' for Tucker-1 method.
"""

def prox_error(GA: dict, UA: dict | list, GB: dict, UB: dict | list, method: str) -> float:
    if method == 'TTSVD':
        if type(GA)==dict:
            A2 = Tensor_recon(GA)
        else:
            A2 = GA
        if type(GB)==dict:
            B2 = Tensor_recon(GB)
        else:
            B2 = GB
        return np.sqrt(my_inner_prod(A2-B2,A2-B2))/np.sqrt(my_inner_prod(A2,A2))
    elif method == 'Tuck1':
        if type(UA)==dict:
            A = Tuck1_tensordot(GA,UA)
        else:
            A = GA
        if type(UB)==dict:
            B = Tuck1_tensordot(GB,UB)
        else:
            B = GB
        return np.sqrt(my_inner_prod(A-B,A-B))/np.sqrt(my_inner_prod(A,A))