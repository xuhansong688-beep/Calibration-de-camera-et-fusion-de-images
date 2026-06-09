"""Gaussian Pyramid Module"""
import numpy as np
from downsample import downsample
from pyramid_filter import pyramid_filter

def gaussian_pyramid(I, nlev=None):
    """Construct Gaussian pyramid"""
    r, c = I.shape[0], I.shape[1]
    
    if nlev is None:
        nlev = int(np.floor(np.log2(min(r, c))))
    
    pyr = []
    pyr.append(I)
    
    filter_coeffs = pyramid_filter()
    
    for l in range(1, nlev):
        I = downsample(I, filter_coeffs)
        pyr.append(I)
    
    return pyr
