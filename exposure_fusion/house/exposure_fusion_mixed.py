"""
Exposure Fusion Module (Supports mixed RGB and Grayscale)
Implementation of Exposure Fusion algorithm.

Based on:
"Exposure Fusion"
Tom Mertens, Jan Kautz and Frank Van Reeth
In Proceedings of Pacific Graphics 2007
"""

import numpy as np
from gaussian_pyramid import gaussian_pyramid
from laplacian_pyramid import laplacian_pyramid
from reconstruct_laplacian_pyramid import reconstruct_laplacian_pyramid


def contrast(I):
    """
    Contrast measure using simple gradients.
    Works for both RGB and Grayscale.
    
    Parameters:
        I: Image stack (H x W x C x N)
    
    Returns:
        Contrast map (H x W x N)
    """
    N = I.shape[3]
    C = np.zeros((I.shape[0], I.shape[1], N))
    
    for i in range(N):
        if I.shape[2] == 3:  # RGB
            mono = np.mean(I[:, :, :, i], axis=2)
        else:  # Grayscale
            mono = I[:, :, 0, i]
        
        grad_x = np.zeros_like(mono)
        if mono.shape[1] > 1:
            grad_x[:, :-1] = np.abs(mono[:, 1:] - mono[:, :-1])
        
        grad_y = np.zeros_like(mono)
        if mono.shape[0] > 1:
            grad_y[:-1, :] = np.abs(mono[1:, :] - mono[:-1, :])
        
        C[:, :, i] = grad_x + grad_y
    
    return C


def saturation(I):
    """
    Saturation measure as standard deviation of color channels.
    Works for both RGB and Grayscale.
    
    Parameters:
        I: Image stack (H x W x C x N)
    
    Returns:
        Saturation map (H x W x N)
    """
    N = I.shape[3]
    C = np.zeros((I.shape[0], I.shape[1], N))
    
    for i in range(N):
        if I.shape[2] == 3:  # RGB
            R = I[:, :, 0, i]
            G = I[:, :, 1, i]
            B = I[:, :, 2, i]
            mu = (R + G + B) / 3
            C[:, :, i] = np.sqrt(((R - mu)**2 + (G - mu)**2 + (B - mu)**2) / 3)
        else:  # Grayscale - no saturation, use ones
            C[:, :, i] = 1.0
    
    return C


def well_exposedness(I):
    """
    Well-exposedness measure.
    Works for both RGB and Grayscale.
    
    Parameters:
        I: Image stack (H x W x C x N)
    
    Returns:
        Exposure map (H x W x N)
    """
    sig = 0.2
    N = I.shape[3]
    C = np.zeros((I.shape[0], I.shape[1], N))
    
    for i in range(N):
        if I.shape[2] == 3:  # RGB
            R = np.exp(-0.5 * (I[:, :, 0, i] - 0.5)**2 / sig**2)
            G = np.exp(-0.5 * (I[:, :, 1, i] - 0.5)**2 / sig**2)
            B = np.exp(-0.5 * (I[:, :, 2, i] - 0.5)**2 / sig**2)
            C[:, :, i] = R * G * B
        else:  # Grayscale
            C[:, :, i] = np.exp(-0.5 * (I[:, :, 0, i] - 0.5)**2 / sig**2)
    
    return C


def exposure_fusion(I, m):
    """
    Main exposure fusion function.
    Supports both RGB and Grayscale.
    
    Parameters:
        I: Image stack (H x W x C x N) - N images, C=1 or 3
        m: 3-tuple [contrast_weight, saturation_weight, exposedness_weight]
    
    Returns:
        Fused image (H x W x C)
    
    Example:
        result = exposure_fusion(I, [1, 1, 1])
    """
    r, c = I.shape[0], I.shape[1]
    C = I.shape[2]
    N = I.shape[3]
    
    W = np.ones((r, c, N))
    
    contrast_param = m[0]
    sat_param = m[1]
    wexp_param = m[2]
    
    if contrast_param > 0:
        W = W * contrast(I)**contrast_param
    
    if sat_param > 0:
        W = W * saturation(I)**sat_param
    
    if wexp_param > 0:
        W = W * well_exposedness(I)**wexp_param
    
    W = W + 1e-12
    W = W / np.sum(W, axis=2, keepdims=True)
    
    pyr = gaussian_pyramid(np.zeros((r, c, C)))
    nlev = len(pyr)
    
    for i in range(N):
        pyrW = gaussian_pyramid(W[:, :, i])
        pyrI = laplacian_pyramid(I[:, :, :, i])
        
        for l in range(nlev):
            w = np.repeat(pyrW[l][:, :, np.newaxis], C, axis=2)
            pyr[l] = pyr[l] + w * pyrI[l]
    
    R = reconstruct_laplacian_pyramid(pyr)
    
    return R


if __name__ == "__main__":
    print("Exposure Fusion module loaded.")
    print("Usage: from exposure_fusion import exposure_fusion")
