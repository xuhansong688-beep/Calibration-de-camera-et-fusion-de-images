"""Laplacian Pyramid Module"""
import numpy as np
from downsample import downsample
from upsample import upsample
from pyramid_filter import pyramid_filter

def laplacian_pyramid(I, nlev=None):
    """Construct Laplacian pyramid"""
    r, c = I.shape[0], I.shape[1]
    
    if nlev is None:
        nlev = int(np.floor(np.log2(min(r, c))))
    
    pyr = []
    filter_coeffs = pyramid_filter()
    J = I.copy()
    
    for l in range(nlev - 1):
        I = downsample(J, filter_coeffs)
        odd = 2 * np.array(I.shape[:2]) - np.array(J.shape[:2])
        pyr.append(J - upsample(I, odd, filter_coeffs))
        J = I.copy()
    
    pyr.append(J)
    
    return pyr
