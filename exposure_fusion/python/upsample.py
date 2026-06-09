"""Upsampling Module"""
import numpy as np
from numpy import pad

def upsample(I, odd, filter_coeffs):
    """Upsample by 2 with interpolation"""
    if len(I.shape) == 2:
        I = I[:, :, np.newaxis]
        was_2d = True
    else:
        was_2d = False
    
    I = pad(I, ((1, 1), (1, 1), (0, 0)), mode='edge')
    
    r = 2 * I.shape[0]
    c = 2 * I.shape[1]
    k = I.shape[2]
    
    R = np.zeros((r, c, k))
    R[0:r:2, 0:c:2, :] = 4 * I
    
    for channel in range(k):
        result = R[:, :, channel]
        for y in range(r):
            result[y, :] = np.convolve(result[y, :], filter_coeffs, mode='same')
        for x in range(c):
            result[:, x] = np.convolve(result[:, x], filter_coeffs, mode='same')
        R[:, :, channel] = result
    
    R = R[2:r - 2 - odd[0], 2:c - 2 - odd[1], :]
    
    if was_2d:
        R = R[:, :, 0]
    
    return R
