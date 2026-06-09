"""Pyramid Display Module"""
import numpy as np
import matplotlib.pyplot as plt

def display_pyramid(pyr):
    """Display pyramid contents"""
    L = len(pyr)
    r = pyr[0].shape[0]
    c = pyr[0].shape[1]
    k = pyr[0].shape[2] if len(pyr[0].shape) > 2 else 1
    
    total_width = sum([pyr[l].shape[1] for l in range(L)])
    R = np.zeros((r, total_width, k))
    
    offset = 0
    for l in range(L):
        I = pyr[l]
        h, w = I.shape[0], I.shape[1]
        R[0:h, offset:offset + w, :] = I
        offset += w
    
    if np.min(R) < 1e-5:
        a = np.min(R)
        b = np.max(R)
        R = (R - a) / (b - a)
    
    plt.figure()
    if k == 1:
        plt.imshow(R, cmap='gray')
    else:
        R_clipped = np.clip(R, 0, 1)
        plt.imshow(R_clipped)
    plt.axis('off')
    plt.tight_layout()
    plt.show()
