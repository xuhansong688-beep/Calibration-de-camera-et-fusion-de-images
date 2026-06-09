"""Reconstruction Module"""
import numpy as np
from upsample import upsample
from pyramid_filter import pyramid_filter

def reconstruct_laplacian_pyramid(pyr):
    """Reconstruct image from Laplacian pyramid"""
    nlev = len(pyr)
    filter_coeffs = pyramid_filter()
    
    R = pyr[-1].copy()
    
    for l in range(nlev - 2, -1, -1):
        odd = 2 * np.array(R.shape[:2]) - np.array(pyr[l].shape[:2])
        R = pyr[l] + upsample(R, odd, filter_coeffs)
    
    return R
