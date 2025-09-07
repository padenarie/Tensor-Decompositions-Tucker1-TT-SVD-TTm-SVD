import numpy as np
import scipy as sc
from mytensorfunctions.multilinear_operations import my_Nmode_prod, my_inner_prod, my_modeN_mat


def my_Tucker1(T: object,e: float) -> tuple[object, dict[int, object], dict[int, int]]:
    """
    Perform Tucker decomposition on a tensor.
    Args:
        T (array-like): Input tensor.
        e (float): Error tolerance.
    Returns:
        tuple: Core tensor, factor matrices, and ranks.
    """
    d = len(T.shape)
    delta = e/np.sqrt(d)*np.sqrt(my_inner_prod(T,T))

    U = {}
    G = np.copy(T)
    r = {} 

    for k in range(d):
        # U[k],S = np.linalg.svd(my_modeN_mat(T,k), full_matrices=False)[0:2]
        U[k],S = sc.linalg.svd(my_modeN_mat(T,k),full_matrices=False,compute_uv=True)[0:2]
        i = 0
        while np.sqrt(my_inner_prod(S[-1:-2-i:-1],S[-1:-2-i:-1])) <= delta:
            i = i + 1
        r[k] = len(S)-i
        U[k] = U[k][:,0:r[k]]
        G = my_Nmode_prod(G,np.asarray(U[k]).T,k)
    return G,U,r


def Tuck1_tensordot(G: object, U: list[object]) -> object:
    """
    Perform Tucker-1 tensordot operation on a core tensor and a list of factor matrices.
    Args:
        G (array-like): Core tensor.
        U (list of array-like): List of factor matrices.
    Returns:    
        array-like: Resulting tensor after Tucker-1 tensordot.
    """
    T = np.copy(G)
    for i in range(len(np.asarray(T.shape))):
        T = my_Nmode_prod(T,np.asarray(U[i]),i)
    return T