"""Downsampling Module"""
import numpy as np

def downsample(I, filter_coeffs):
    """Downsample by 2 with low-pass filter"""
    if len(I.shape) == 2:
        I = I[:, :, np.newaxis]
    
    border_mode = 'symmetric'
    r, c, k = I.shape
    R = np.zeros_like(I)
    
    for channel in range(k):
        result = np.zeros_like(I[:, :, channel])
        for y in range(r):
            result[y, :] = np.convolve(I[y, :, channel], filter_coeffs, mode='same')
        
        for x in range(c):
            result[:, x] = np.convolve(result[:, x], filter_coeffs, mode='same')
        
        R[:, :, channel] = result
    
    R = R[0:r:2, 0:c:2, :]
    
    if R.shape[2] == 1:
        R = R[:, :, 0]
    
    return R
