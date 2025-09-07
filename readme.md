
# Tensor Decomposition & Multilinear Operations Project

This repository was created for the Tensor Research Assignment at TU Delft, as part of the Master’s program in Systems & Control.

All functions and code in this project are intended for educational and research purposes only, and are not production-ready. The focus is on building and validating the core components of the Tucker1, TT-SVD, and TTm-SVD tensor decompositions.

## Notebooks Overview

- **Baboon_Compression.ipynb**: Compares the compression and error performance of tensor decompositions on the Baboon image.
- **MultiLinear_operations.ipynb**: Demonstrates the construction and validation of multilinear operations, including N-fold, N-mode product, and tensordot.
- **Tensor_decompositions.ipynb**: Details the creation and validation of tensor decompositions, verifying that decomposition and recomposition yield correct results.

## mytensorfunctions Package

All core functions for tensor operations, decompositions, and performance metrics are provided in the `mytensorfunctions` package:

### image_processing.py
- `rgb2gray(img_rgb)`: Convert an RGB image to grayscale by averaging the RGB channels.

### multilinear_operations.py
- `my_out_prod(L)`
- `my_inner_prod(T1, T2)`
- `my_modeN_mat(T, mode)`
- `my_modeN_mat_reverse(Tm, Tshape, mode)`
- `my_Nmode_prod(T, M, mode)`
- `k_unfold_Tensor(T, k)`
- `nk_unfold_Tensor(T, nk, r)`
- `unfold_Tensor(T)`
- `unfold_rank(T)`
- `delta_rank(M, delta)`
- `my_Tensordot(A, B, modes)`

### performance_metrics.py
- `prox_error(A, B)`: Compute normalized proximity error between two tensors or TT representations.

### TT_SVD.py
- `my_TT_SVD(T, e)`
- `Tensor_recon(L)`
- `my_innerprodTTAA(GA, GB)`
- `my_innerprodTTAB_numpy(GA, GB)`
- `my_innerprodTTAB(GA, GB)`
- `my_innerprodTTABLit(GA, GB)`
- `site_k_mixed_canon(GA, l, e)`
- `site_k_recon(Gl, S, Gr)`
- `addTT(GA, GB)`
- `TT_rounding(GA, e)`
- `my_transpose_TT(TT)`
- `predict_TTranks(dims)`

### TTm_SVD.py
- `my_TTm_SVD(M, dims, e)`
- `my_transpose_TTm(TT)`
- `matrixvec(GM, GV)`
- `TTm_recon(L, Mshape)`
- `TTm_rounding(GM, e)`

### Tucker1.py
- `my_Tucker1(T, e)`
- `Tuck1_tensordot(G, U)`

## StarterKit Exercises

This folder contains old, archived build notebook files for reference and legacy code.

