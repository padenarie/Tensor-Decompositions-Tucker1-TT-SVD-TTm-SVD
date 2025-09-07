import numpy as np
from mytensorfunctions.multilinear_operations import my_Nmode_prod, my_inner_prod, my_modeN_mat, my_modeN_mat_reverse, nk_unfold_Tensor, my_Tensordot
from itertools import chain
from mytensorfunctions.TT_SVD import TT_rounding

# TTm-SVD algorithm Must give an equal amount of dimensions for dims argument
def my_TTm_SVD(M: np.ndarray, dims: list[int], e: float) -> tuple[dict[int, np.ndarray], dict[int, int]]:
    """
    TTm-SVD algorithm for matrix to tensor train matrix decomposition.
    Args:
        M (np.ndarray): Input matrix.
        dims (list[int]): List of dimensions for tensorization.
        e (float): Truncation threshold.
    Returns:
        Tuple[dict[int, np.ndarray], dict[int, int]]: Dictionary of TTm cores and TTm ranks.
    """
    if np.prod(dims) != np.prod(M.shape):
        print('ERROR Chosen tensor dimensions do not match up with number of elements in matrix M:',np.prod(dims),'!=',np.prod(M.shape))
    T = np.reshape(M,[*dims],'F')
    T = np.transpose(T,list(chain.from_iterable((i,int(len(T.shape)/2+i)) for i in range(int(len(T.shape)/2)))))

    # TT-SVD algorithm
    # Init
    d = int(len(T.shape)/2)
    delta = e/np.sqrt(d-1)*np.sqrt(my_inner_prod(M,M))

    # Make copy of Tensor
    C = T
    r = {}; r[0] = 1; r[d] = 1
    G = {}
    ni = np.asarray(T.shape)[::2]
    nj = np.asarray(T.shape)[1::2]

    # For loop to create the tensor cores up to Gd
    for k in range(1,d):
        C = nk_unfold_Tensor(C,ni[k-1]*nj[k-1],r[k-1])
        U,S,Vh = np.linalg.svd(C,full_matrices=False)
        i = 0
        while np.sqrt(my_inner_prod(S[-1:-2-i:-1],S[-1:-2-i:-1])) <= delta:
            i = i + 1
        r[k] = len(S)-i
        G[k-1] = np.reshape(U[:,0:r[k]].T,([r[k-1],ni[k-1],nj[k-1],r[k]])[::-1],'C').T
        C = np.dot(np.diag(S[0:r[k]]),Vh[0:r[k],:])
    G[d-1] = np.reshape(C.T,([r[d-1],ni[d-1],nj[d-1],r[d]])[::-1],'C').T
    return G, r


def my_transpose_TTm(TT: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """
    Transpose each core in TTm format.
    Args:
        TT (dict[int, np.ndarray]): Dictionary of TTm cores.
    Returns:
        dict[int, np.ndarray]: Dictionary of transposed TTm cores.
    """
    TTnew = {}
    for i in range(len(TT)):
        TTnew[i] = np.transpose(TT[i],[0,2,1,3])
        print(TT[i].shape,TTnew[i].shape)
    return TTnew


# Dot product of matrix in TT format and vector in TT format
def matrixvec(GM: dict[int, np.ndarray], GV: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """
    Compute dot product of matrix in TTm format and vector in TT format.
    Args:
        GM (dict[int, np.ndarray]): TTm matrix cores.
        GV (dict[int, np.ndarray]): TT vector cores.
    Returns:
        dict[int, np.ndarray]: Dictionary of resulting TT cores after multiplication.
    """
    GMVprod = {}; rMVprod= {}; rMVprod[0] = 1

    for i in range(len(GM)):
        GMVprod[i] = np.transpose(my_Tensordot(GM[i],GV[i],[2,1]),[0,3,1,2,4])
        GMVprod[i] = np.reshape(GMVprod[i].T,[np.prod(GMVprod[i].shape[:2]),GMVprod[i].shape[2],np.prod(GMVprod[i].shape[3:])][::-1],'C').T
        rMVprod[i+1] = GM[i].shape[-1]*GV[i].shape[-1]
    return GMVprod, rMVprod


# Reconstruction of matrix from TTm format, input is the dictionary containing the cores and the shape of the original matrix
def TTm_recon(L: dict[int, np.ndarray], Mshape: tuple[int, ...]) -> np.ndarray:
    """
    Reconstruct matrix from TTm format.
    Args:
        L (dict[int, np.ndarray]): Dictionary of TTm cores.
        Mshape (tuple[int, ...]): Shape of the original matrix.
    Returns:
        np.ndarray: Reconstructed matrix.
    """
    T = my_Tensordot(np.asarray(L[0]),np.asarray(L[1]),[-1,0])

    for i in range(2,len(L)):
        T = my_Tensordot(T,np.asarray(L[i]),[-1,0]).squeeze()

    M = np.reshape(T.T.squeeze().transpose([*[i for i in range(0,len(T.squeeze().shape),2)],*[i for i in range(1,len(T.squeeze().shape),2)]]),Mshape[::-1],'C').T
    return M

# Rounding of matrix in TTm format
def TTm_rounding(GM: dict[int, np.ndarray], e: float) -> tuple[dict[int, np.ndarray], dict[int, int]]:
    """
    Rounding of matrix in TTm format.
    Args:
        GM (dict[int, np.ndarray]): Dictionary of TTm cores.
        e (float): Truncation threshold.
    Returns:
        Tuple[dict[int, np.ndarray], dict[int, int]]: Rounded TTm cores and ranks.
    """
    GM3d = {}; GM4d = {}
    for i in range(len(GM)):
        GM3d[i] = np.reshape(GM[i].T,[GM[i].shape[0],GM[i].shape[1]*GM[i].shape[2],GM[i].shape[3]][::-1],order='C').T

    GM3d_rounded,rM_rounded = TT_rounding(GM3d,e)

    for i in range(len(GM3d)):
        GM4d[i] = np.reshape(GM3d_rounded[i].T,[GM3d_rounded[i].shape[0],GM[i].shape[1],GM[i].shape[2],GM3d_rounded[i].shape[2]][::-1],order='C').T
    return GM4d,rM_rounded