import numpy as np
from mytensorfunctions.multilinear_operations import my_Nmode_prod, my_inner_prod, my_modeN_mat, my_modeN_mat_reverse, nk_unfold_Tensor, my_Tensordot
from scipy import linalg

# TT-SVD algorithm
def my_TT_SVD(T: np.ndarray, e: float) -> tuple[dict[int, np.ndarray], dict[int, int]]:
    """
    TT-SVD algorithm for tensor decomposition.
    Args:
        T (np.ndarray): Input tensor.
        e (float): Truncation threshold.
    Returns:
        Tuple[dict[int, np.ndarray], dict[int, int]]: Dictionary of tensor cores and TT-ranks.
    """
    # Init
    d = len(T.shape)
    delta = e/np.sqrt(d-1)*np.sqrt(my_inner_prod(T,T))

    # Make copy of Tensor
    C = T
    r = {}; r[0] = 1; r[d] = 1
    G = {}
    n = np.asarray(T.shape)

    # For loop to create the tensor cores up to Gd
    for k in range(0,d-1):
        C = np.reshape(C.T,([int(r[k]*n[k]),int(np.prod(np.asarray(C.shape),axis=0)/(r[k]*n[k]))])[::-1],'C').T

        # U,S,Vh = np.linalg.svd(C,full_matrices=False)
        U,S,Vh = linalg.svd(C,full_matrices=False,compute_uv=True)
        i = 0
        while np.sqrt(my_inner_prod(S[-1:-2-i:-1],S[-1:-2-i:-1])) <= delta:
            i = i + 1
        r[k+1] = len(S)-i
        G[k] = np.reshape(U[:,0:r[k+1]].T,([r[k],n[k],r[k+1]])[::-1],'C').T
        C = np.dot(np.diag(S[0:r[k+1]]),Vh[0:r[k+1],:])
    G[d-1] = C[...,np.newaxis]
    return G, r



def Tensor_recon(L: list[np.ndarray]) -> np.ndarray:
    """
    Reconstruct tensor from list of TT cores.
    Args:
        L (list of np.ndarray): List of TT cores.
    Returns:
        np.ndarray: Reconstructed tensor.
    """
    T = my_Tensordot(np.asarray(L[0]),np.asarray(L[1]),[-1,0])

    for i in range(2,len(L)):
        T = my_Tensordot(T,np.asarray(L[i]),[-1,0])
    return T.squeeze()


def my_innerprodTTAA(GA: dict[int, np.ndarray], GB: dict[int, np.ndarray]) -> float:
    """
    Compute inner product of two TT tensors using last core.
    Args:
        GA (dict[int, np.ndarray]): First TT tensor cores.
        GB (dict[int, np.ndarray]): Second TT tensor cores.
    Returns:
        float: Inner product result.
    """
    return my_inner_prod(list(GA.values())[-1],list(GB.values())[-1])


# innerproduct of Tensors using numpy tensordot
def my_innerprodTTAB_numpy(GA: list[np.ndarray], GB: list[np.ndarray]) -> float:
    """
    Compute inner product of two TT tensors using numpy tensordot.
    Args:
        GA (list[np.ndarray]): First TT tensor cores.
        GB (list[np.ndarray]): Second TT tensor cores.
    Returns:
        float: Inner product result.
    """
    InProd = np.tensordot(GA[0],GB[0],([1],[1]))
    InProd = np.tensordot(InProd,GA[1],(1,0))
    for i in range(1,len(GA)-1):
        InProd = np.tensordot(InProd,GB[i],([-3,-2],[0,1]))
        InProd = np.tensordot(InProd,GA[i+1],(2,0))
    return np.tensordot(InProd,GB[len(GB)-1],([-3,-2],[0,1])).squeeze()


# Own tensortrain inner product
def my_innerprodTTAB(GA: list[np.ndarray], GB: list[np.ndarray]) -> float:
    """
    Compute inner product of two TT tensors using custom tensordot.
    Args:
        GA (list[np.ndarray]): First TT tensor cores.
        GB (list[np.ndarray]): Second TT tensor cores.
    Returns:
        float: Inner product result.
    """
    InProd = my_Tensordot(GA[0],GB[0],[1,1])

    for i in range(1,len(GA)):
        # Add last tensor rank border dimension if missing
        if len(GA[i].shape) == 2:
            GA[i] =  GA[i][..., np.newaxis]
        if len(GB[i].shape) == 2:
            GB[i] =  GB[i][..., np.newaxis]

        if i == 1:
            InProd = my_Tensordot(InProd,GA[i],[1,0])
        else:
            InProd = my_Tensordot(InProd,GA[i],[-2,0])
        InProd = my_Tensordot(InProd,GB[i],[-3,-2,0,1])
    return InProd.squeeze()

# Innerproduct of TT train from literature using Kronecker product and columnwise Kronecker product (Khatri Rao product)
def my_innerprodTTABLit(GA: list[np.ndarray], GB: list[np.ndarray]) -> float:
    """
    Compute inner product of TT tensors using Kronecker and Khatri-Rao products (literature method).
    Args:
        GA (list[np.ndarray]): First TT tensor cores.
        GB (list[np.ndarray]): Second TT tensor cores.
    Returns:
        float: Inner product result.
    """
    d = len(GA)
    v = np.sum(linalg.khatri_rao(GA[0][0,:,:].T,GB[0][0,:,:].T),axis=1)

    for k in range(1,d-1):
          v = np.dot(v,(np.sum([np.kron(GA[k][:,i],GB[k][:,i]) for i in range(GA[k].shape[1])],axis=0)))
    return np.dot(v,(np.sum([np.kron(GA[d-1][:,i],GB[d-1][:,i]) for i in range(GA[d-1].shape[1])],axis=0)))



def site_k_mixed_canon(GA: list[np.ndarray], l: int, e: float) -> tuple[dict[int, np.ndarray], np.ndarray, dict[int, np.ndarray]]:
    """
    Compute site-k mixed canonical form for TT tensor.
    Args:
        GA (list[np.ndarray]): TT tensor cores.
        l (int): Site index (starts at 0).
        e (float): Truncation threshold.
    Returns:
        Tuple[dict[int, np.ndarray], np.ndarray, dict[int, np.ndarray]]: Left cores, singular values, right cores.
    """
    if l == len(GA):
        return GA, 0,0
    else:
        T = my_Tensordot(np.asarray(GA[len(GA)-2]),np.asarray(GA[len(GA)-1]),[len(np.asarray(GA[0]).shape)-1,0])
        for i in range(3,len(GA)-l+2):
            T = my_Tensordot(GA[len(GA)-i],np.asarray(T),[-1,0])

        # site-k-canonical mixed form other side
        C = np.copy(T)
        n = [GA[i].shape[1] for i in range(len(GA))]
        r = [GA[i].shape[-1] for i in range(len(GA))]; r[len(GA)-1] = 1; r.insert(0,1); G = {}

        # Decompose current tensor C with SVD, store S, go further with Vh  
        C = np.reshape(C.T,([int(r[l-1]*n[l-1]),int(np.prod(np.asarray(C.shape),axis=0)/(r[l-1]*n[l-1]))])[::-1],'C').T
        U,S_core,Vh = np.linalg.svd(C,full_matrices=False)
        Gl = {i:GA[i] for i in range(l-1)}
        Gl[l-1] = np.reshape(U.T,([r[l-1],n[l-1],S_core.shape[0]])[::-1],'C').T
        C = Vh; r_right = {}; r_right[l] = S_core.shape[0]; r_right[0] = 1; n_right = n[l::][::-1]

        for k in range(1,len(GA)-l):
            C = np.reshape(C.T,[r_right[l]*np.prod(n_right[k::]),n_right[k-1]*r_right[k-1]][::-1],order='C').T
            R,Q = linalg.rq(C)
            r_right[k] = Q.shape[0]
            G[len(GA)-k] = np.reshape(Q.T,([r_right[k],n_right[k-1],r_right[k-1]][::-1]),'C').T
            C = R
        
        if len(GA)-l == 1:
            k = 0
            
        G[l] = np.reshape(C.T,[len(S_core),n_right[-1],r_right[k]][::-1],'C').T
        return Gl,S_core,G
    

def site_k_mixed_canon_truncated(GA: list[np.ndarray], l: int, e: float) -> tuple[dict[int, np.ndarray], np.ndarray, dict[int, np.ndarray]]:
    """
    Compute truncated site-k mixed canonical form for TT tensor.
    Args:
        GA (list[np.ndarray]): TT tensor cores.
        l (int): Site index (starts at 0).
        e (float): Truncation threshold.
    Returns:
        Tuple[dict[int, np.ndarray], np.ndarray, dict[int, np.ndarray]]: Left cores, singular values, right cores.
    """
    if l == len(GA):
        return GA, 0,0
    else:
        T = np.tensordot(np.asarray(GA[len(GA)-2]),np.asarray(GA[len(GA)-1]),axes=[[len(np.asarray(GA[0]).shape)-1],[0]])
        for i in range(3,len(GA)-l+2):
            T = np.tensordot(GA[len(GA)-i],np.asarray(T),[[-1],[0]])   

        # site-k-canonical mixed form other side
        C = T
        d = len(GA)
        delta = e/np.sqrt(d-1)*np.sqrt(my_innerprodTTAA(GA,GA))
        n = [GA[i].shape[1] for i in range(len(GA))]
        r = [GA[i].shape[-1] for i in range(len(GA))]; r[len(GA)-1] = 1; r.insert(0,1)
        G = {}

        # Decompose current tensor C with SVD, store S, go further with Vh      
        C = nk_unfold_Tensor(C,n[l-1],r[l-1])  
        U,S_core,Vh = np.linalg.svd(C,full_matrices=False)
        
        i = 0
        while np.sqrt(my_inner_prod(S_core[-1:-2-i:-1],S_core[-1:-2-i:-1])) <= delta:
            i = i + 1
        r[l] = len(S_core)-i
     
        C = Vh
        r_right = {}; r_right[len(GA)-l] = r[l]; r_right[0] = 1
        n_right = n[l::][::-1]

        for k in range(1,len(GA)-l):
            C = np.reshape(C,[r_right[len(GA)-l]*np.prod(n_right[k::]),n_right[k-1]*r_right[k-1]],order='F')
            U,S,Vh = np.linalg.svd(C,full_matrices=False)

            i = 0
            while np.sqrt(my_inner_prod(S[-1:-2-i:-1],S[-1:-2-i:-1])) <= delta:
                i = i + 1
            r_right[k] = len(S)-i

            G[len(GA)-k] = np.reshape(Vh[0:r_right[k],:],([r_right[k],n_right[k-1],r_right[k-1]]),'F')
            C = np.dot(U[:,0:r_right[k]],np.diag(S[0:r_right[k]]))
        
        if len(GA)-l == 1:
            k = 0
            
        G[l] = np.reshape(C,[len(S_core),n_right[-1],r_right[k]],'F')
        Gl = {i:GA[i] for i in range(l)}
        return Gl,S_core,G
    
    
# Function to reconstruct site-k-mixed-canonical form
def site_k_recon(Gl: dict[int, np.ndarray], S_core: np.ndarray, Gr: dict[int, np.ndarray]) -> np.ndarray:
    """
    Reconstruct tensor from site-k mixed canonical form.
    Args:
        Gl (dict[int, np.ndarray]): Left TT cores.
        S (np.ndarray): Singular values.
        Gr (dict[int, np.ndarray]): Right TT cores.
    Returns:
        np.ndarray: Reconstructed tensor.
    """
    l = len(Gl); Tl = Gl[0]

    for i in range(1,l):
        Tl = np.tensordot(Tl,Gl[i],[-1,0])
    
    Tr = Gr[len(Gl)+len(Gr)-1]
    for i in range(l+1,len(Gl)+len(Gr)):
        Tr = np.tensordot(Gr[len(Gl)+len(Gr)+l-1-i],Tr,[-1,0])
        
    S_core = np.diag(S_core)
    Trec_left = np.tensordot(Tl,S_core,[-1,0]).squeeze()

    return np.tensordot(Trec_left,Tr,[-1,0]).squeeze()


# Function to um up 2 tensors in tensor train format
def addTT(GA: list[np.ndarray], GB: list[np.ndarray]) -> tuple[dict[int, np.ndarray], dict[int, int]]:
    """
    Add two TT tensors together.
    Args:
        GA (list[np.ndarray]): First TT tensor cores.
        GB (list[np.ndarray]): Second TT tensor cores.
    Returns:
        Tuple[dict[int, np.ndarray], dict[int, int]]: Resulting TT cores and ranks.
    """
    GC = {}
    # First core
    GC[0] = np.concatenate((GA[0],GB[0]),axis=-1)

    # Middle cores
    rC = {}; rC[0] = 1; rC[len(GA)] = 1
    for i in range(1,len(GA)-1):
        rC[i] = GA[i].shape[0] + GB[i].shape[0]
        GC[i] = np.concatenate((np.concatenate((GA[i],np.zeros(GA[i].shape)),axis=-1),np.concatenate((np.zeros(GB[i].shape),GB[i]),axis=-1)),axis=0)

    # Last core
    if len(GA)==2:
        i = 0

    GC[i+1] = np.concatenate((GA[i+1],GB[i+1]),axis=0)
    rC[i+1] = GA[i+1].shape[0] + GB[i+1].shape[0]
    return GC, rC

# TT-rounding algorithm
def TT_rounding(GA: list[np.ndarray], e: float) -> tuple[dict[int, np.ndarray], dict[int, int]]:
    """
    TT-rounding algorithm for compressing TT tensors.
    Args:
        GA (list[np.ndarray]): TT tensor cores.
        e (float): Truncation threshold.
    Returns:
        Tuple[dict[int, np.ndarray], dict[int, int]]: Compressed TT cores and ranks.
    """
    # Init
    d = len(GA); Gqr = {}
    delta = e/np.sqrt(d-1)*np.sqrt(my_inner_prod(GA[len(GA)-1],GA[len(GA)-1]))

    if len(GA[len(GA)-1].shape) == 2:
            GA[len(GA)-1] = GA[len(GA)-1][..., np.newaxis]

    # Right-to-left truncation
    Gqr[d-1] = GA[d-1]

    for k in range(d-1,0,-1):  
        R, Gqr[k]= linalg.rq(np.reshape(Gqr[k].T,[Gqr[k].shape[0],np.prod(Gqr[k].shape[1:])][::-1],'C').T)
        Gqr[k] = np.reshape(Gqr[k].T,[Gqr[k].shape[0],GA[k].shape[1],int(Gqr[k].shape[-1]/GA[k].shape[1])][::-1],'C').T
        Gqr[k-1] = my_Nmode_prod(GA[k-1],R.T,2)
        
    # Compression for orthogonalized representation
    r = {}; r[0] = 1; r[d] = 1

    for k in range(0,d-1):
        U,S,Vh = linalg.svd(np.reshape(Gqr[k].T,[Gqr[k].shape[0]*GA[k].shape[1],Gqr[k].shape[-1]][::-1],'C').T,full_matrices=False,compute_uv=True)

        i = 0
        while np.sqrt(my_inner_prod(S[-1:-2-i:-1],S[-1:-2-i:-1])) <= delta:
            i = i + 1
        r[k+1] = len(S)-i

        Gqr[k] = U[:,0:r[k+1]]; S = S[0:r[k+1]]; Vh = Vh[0:r[k+1],:]
        Gqr[k+1] = my_Nmode_prod(Gqr[k+1],np.dot(np.diag(S),Vh),0)
        Gqr[k] = np.reshape(Gqr[k].T,[r[k],GA[k].shape[1],r[k+1]][::-1],'C').T
    return Gqr,r

# Transpose a tensor which is in tensor train format, input is the dictionary containing the cores
def my_transpose_TT(TT: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """
    Transpose a tensor in TT format.
    Args:
        TT (dict[int, np.ndarray]): TT tensor cores.
    Returns:
        dict[int, np.ndarray]: Transposed TT cores.
    """
    TTreverse = {}
    for i in range(len(TT)):
        TTreverse[i] = np.asarray(TT[len(TT)-1-i]).T
    return TTreverse

# Function to compute non-truncated TT-ranks of a tensor
def predict_TTranks(dims: list[int]) -> list[int]:
    """
    Compute non-truncated TT-ranks for a tensor given its dimensions.
    Args:
        dims (list[int]): List of tensor dimensions.
    Returns:
        list[int]: List of TT-ranks.
    """
    r = {}; r[0] = 1; r[len(dims)] = 1; i_left = 0; i_right = 0

    for _ in range(len(dims)-1):
        if r[i_left]*dims[i_left] >= r[len(dims)-i_right]*dims[len(dims)-1-i_right]:
            r[len(dims)-1-i_right] = r[len(dims)-i_right]*dims[len(dims)-1-i_right]
            i_right += 1
        elif r[i_left]*dims[i_left] < r[len(dims)-i_right]*dims[len(dims)-1-i_right]:
            r[i_left+1] = r[i_left]*dims[i_left]
            i_left += 1
    r = [r[i] for i in range(len(r))]
    return r