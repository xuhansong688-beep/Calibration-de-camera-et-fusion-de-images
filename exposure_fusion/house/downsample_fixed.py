"""Downsampling Module"""
import numpy as np
from scipy.ndimage import convolve

def downsample(I, filter_coeffs):
    """Downsample by 2 with low-pass filter"""
    if len(I.shape) == 2:
        I = I[:, :, np.newaxis]
    
    border_mode = 'symmetric'
    r, c, k = I.shape
    R = np.zeros_like(I)
    
    for channel in range(k):
        channel_img = I[:, :, channel]
        temp = convolve(channel_img, filter_coeffs[:, np.newaxis], mode=border_mode)
        temp = convolve(temp, filter_coeffs[np.newaxis, :], mode=border_mode)
        R[:, :, channel] = temp
    
    R = R[0:r:2, 0:c:2, :]
    
    if R.shape[2] == 1:
        R = R[:, :, 0]
    
    return R
