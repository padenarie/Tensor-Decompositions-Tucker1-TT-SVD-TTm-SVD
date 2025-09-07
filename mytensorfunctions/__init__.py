
"""
myfunctions package

This package provides modules for tensor operations, image processing, performance metrics, and tensor decompositions.
Created as preparation for Master's thesis on tensor methods. By no means are these functions optimized for performance or production use. They are merely for educational purposes & serve as a basis for understanding tensor decompositions and operations.

Author:
Pierre-Antoine Denarié
"""

from .image_processing import *
from .multilinear_operations import *   
from .performance_metrics import *
from .TT_SVD import *
from .TTm_SVD import *
from .Tucker1 import *
