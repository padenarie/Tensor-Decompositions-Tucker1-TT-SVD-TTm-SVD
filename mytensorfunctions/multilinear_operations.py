import numpy as np


def my_out_prod(L: list[np.ndarray]) -> np.ndarray:
    """
    Compute the outer product of a list of vectors or arrays.
    Args:
        L (list of np.ndarray): List of arrays to compute the outer product.
    Returns:
        np.ndarray: The resulting tensor from the outer product.
    """
    T_out = np.copy(L[0])
    for i in range(1,len(L)):
        T_out = np.multiply.outer(T_out,L[i])
    return T_out

def my_inner_prod(T1: np.ndarray, T2: np.ndarray) -> float:
    """
    Compute the inner product of two tensors.
    Args:
        T1 (np.ndarray): First tensor.
        T2 (np.ndarray): Second tensor.
    Returns:
        float: The inner product result.
    """
    return np.dot(T1.ravel(),T2.ravel())

def my_modeN_mat(T: np.ndarray, mode: int) -> np.ndarray:
    """
    Mode-n matricization of a tensor (n starts at 0).
    Args:
        T (np.ndarray): Input tensor.
        mode (int): Mode to matricize along (0-based).
    Returns:
        np.ndarray: Mode-n matricized tensor.
    """
    L = list(range(len(T.shape))); L.remove(len(T.shape)-(mode+1))
    return T.T.transpose([len(T.shape)-(mode+1),*L]).reshape((T.shape[mode],-1),order='C')

def my_modeN_mat_reverse(Tm: np.ndarray, Tshape: tuple[int, ...], mode: int) -> np.ndarray:
    """
    Reverse mode-n matricization to reconstruct the tensor.
    Args:
        Tm (np.ndarray): Matricized tensor.
        Tshape (tuple of int): Original tensor shape.
        mode (int): Mode used for matricization (0-based).
    Returns:
        np.ndarray: Reconstructed tensor.
    """
    if mode == -1:
        mode = len(Tshape)
    L = list(range(len(Tshape))); L.remove(mode)
    return Tm.T.reshape((np.asarray(Tshape)[[*L[::-1],mode]]),order='C').T.transpose((np.insert(list(range(1,len(Tshape))),mode,0)))

def my_Nmode_prod(T: np.ndarray, M: np.ndarray, mode: int) -> np.ndarray:
    """
    Dot product of tensor along N-mode with first dimension of matrix M (rows).
    Args:
        T (np.ndarray): Input tensor.
        M (np.ndarray): Matrix to multiply.
        mode (int): Mode to multiply along (0-based).
    Returns:
        np.ndarray: Resulting tensor after multiplication.
    """
    Tshape = np.asarray(T.shape)
    Tshape[mode] = M.shape[0]

    L1 = list(range(len(T.shape))); L1.remove(len(T.shape)-(mode+1))
    L2 = list(range(len(Tshape))); L2.remove(mode)
    return np.dot(T.T.transpose([len(T.shape)-(mode+1),*L1]).reshape((T.shape[mode],-1),order='C').T,M.T).reshape((np.asarray(Tshape)[[*L2[::-1],mode]]),order='C').T.transpose((np.insert(list(range(1,len(Tshape))),mode,0)))

def k_unfold_Tensor(T: np.ndarray, k: int) -> np.ndarray:
    """
    Return the k-th folding matrix of a tensor T (k starts at 0).
    Args:
        T (np.ndarray): Input tensor.
        k (int): Mode to unfold along (0-based).
    Returns:
        np.ndarray: The k-th folding matrix.
    """
    prod1 = np.prod(np.asarray(T.shape)[0:k+1],axis=0)
    prod2 = np.prod(np.asarray(T.shape)[k+1:],axis=0)
    return np.reshape(T.T,([prod1,prod2])[::-1],'C').T

def nk_unfold_Tensor(T: np.ndarray, nk: int, r: int) -> np.ndarray:
    """
    Return the k-th folding matrix of a tensor T with custom new rank r at k and original rank nk at k (k starts at 1).
    Args:
        T (np.ndarray): Input tensor.
        nk (int): Original rank at k.
        r (int): New rank at k.
    Returns:
        np.ndarray: The custom folding matrix.
    """
    numel = np.prod(np.asarray(T.shape),axis=0)
    return np.reshape(T.T,([int(r*nk),int(numel/(r*nk))])[::-1],'C').T

def unfold_Tensor(T: np.ndarray) -> dict[int, np.ndarray]:
    """
    Unfold complete tensor T and return a dict containing the fold matrices.
    Args:
        T (np.ndarray): Input tensor.
    Returns:
        dict[int, np.ndarray]: Dictionary of fold matrices by mode.
    """
    A = {}
    for k in range(1,len(T.shape)+1):
        A[k-1] = k_unfold_Tensor(T,k)
    return A

def unfold_rank(T: np.ndarray) -> np.ndarray:
    """
    Unfold tensor T and return an array containing the ranks of the folding matrices.
    Args:
        T (np.ndarray): Input tensor.
    Returns:
        np.ndarray: Array of ranks for each folding matrix.
    """
    A = unfold_Tensor(T)
    rank = np.empty(len(A),dtype=int)
    for i in range(len(A)):
        rank[i] = np.linalg.matrix_rank(np.asarray(A[i]))
    return rank

def delta_rank(M: np.ndarray, delta: float) -> int:
    """
    Compute the delta-rank of a matrix using SVD and a threshold delta.
    Args:
        M (np.ndarray): Input matrix.
        delta (float): Threshold for singular values.
    Returns:
        int: Delta-rank value.
    """
    S = np.linalg.svd(M,full_matrices=False)[1]
    i = 0
    while np.linalg.norm(S[-1:-2-i:-1]) <= delta:
        i = i + 1
    return len(S)-i

def my_Tensordot(A: np.ndarray, B: np.ndarray, modes: list[int]) -> np.ndarray:
    """
    Custom version of tensordot, allowing multiple modes (number of modes must be even).
    Args:
        A (np.ndarray): First tensor.
        B (np.ndarray): Second tensor.
        modes (list of int): List of modes to contract (even length).
    Returns:
        np.ndarray: Resulting tensor after contraction.
    """
    for i in range(len(modes)):
        if modes[i] < 0 and i < int(len(modes)/2):
            modes[i] = len(A.shape) + modes[i]
        elif modes[i] < 0 and i >= int(len(modes)/2):
            modes[i] = len(B.shape) + modes[i]

    A_order = list(range(len(A.shape))); [A_order.remove(elA) for elA in modes[:int(len(modes)/2)]]
    B_order = list(range(len(B.shape))); [B_order.remove(elB) for elB in modes[int(len(modes)/2):]]

    Anew = A.transpose([*A_order,*modes[:int(len(modes)/2)]])
    Bnew = B.transpose([*modes[int(len(modes)/2):],*B_order])

    if len(Anew.shape) == int(len(modes)/2):
        Anew2 = Anew.reshape([np.prod(Anew.shape[-int(len(modes)/2):])])
        Bnew2 = Bnew.reshape([np.prod(Bnew.shape[:int(len(modes)/2)])])
    else:
        Anew2 = Anew.reshape([np.prod(Anew.shape[:-int(len(modes)/2)]),np.prod(Anew.shape[-int(len(modes)/2):])])
        Bnew2 = Bnew.reshape([np.prod(Bnew.shape[:int(len(modes)/2)]),np.prod(Bnew.shape[int(len(modes)/2):])])

    T = np.dot(Anew2,Bnew2)

    return np.reshape(T,[*Anew.shape[0:-int(len(modes)/2)],*Bnew.shape[int(len(modes)/2):]])