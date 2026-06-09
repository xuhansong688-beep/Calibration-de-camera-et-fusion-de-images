"""
Example Script for Exposure Fusion (Supports mixed RGB and Grayscale)
Demonstrates how to use the exposure fusion algorithm.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, r'd:\Grenoble\stage\exposure_fusion\python_mixed')

from load_images import load_images
from exposure_fusion import exposure_fusion


def example():
    """
    Main example demonstrating exposure fusion.
    
    Loads images from 'house' directory and performs fusion.
    """
    print("Loading images...")
    I = load_images(r'd:\Grenoble\stage\exposure_fusion\house')
    
    print(f"Loaded {I.shape[3]} images of size {I.shape[0]}x{I.shape[1]}")
    if I.shape[2] == 1:
        print("Type: Grayscale")
    else:
        print("Type: RGB")
    
    print("\nDisplaying input sequence...")
    num_images = min(4, I.shape[3])
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Input sequence')
    
    for i in range(num_images):
        row = i // 2
        col = i % 2
        if I.shape[2] == 1:
            axes[row, col].imshow(I[:, :, 0, i], cmap='gray')
        else:
            axes[row, col].imshow(np.clip(I[:, :, :, i], 0, 1))
        axes[row, col].axis('off')
        axes[row, col].set_title(f'Image {i+1}')
    
    plt.tight_layout()
    plt.show()
    
    print("\nPerforming exposure fusion...")
    R = exposure_fusion(I, [1, 1, 1])
    
    print("\nDisplaying result...")
    plt.figure(figsize=(10, 8))
    plt.suptitle('Result')
    if R.shape[2] == 1:
        plt.imshow(R[:, :, 0], cmap='gray')
    else:
        plt.imshow(np.clip(R, 0, 1))
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    
    print("\nDone!")
    
    return R


if __name__ == "__main__":
    result = example()
