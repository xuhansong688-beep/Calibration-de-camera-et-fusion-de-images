"""
Script to generate all Python files from MATLAB exposure fusion code
"""

import os

base_path = r"d:\Grenoble\stage\exposure_fusion\python"

files_content = {
    "pyramid_filter.py": '''"""
Pyramid Filter Module
This is a 1-dimensional 5-tap low pass filter.
"""

import numpy as np


def pyramid_filter():
    """
    Returns the 1D pyramid filter coefficients.
    
    Returns:
        numpy.ndarray: 1D filter with 5 taps
    """
    return np.array([0.0625, 0.25, 0.375, 0.25, 0.0625])


if __name__ == "__main__":
    f = pyramid_filter()
    print("Pyramid filter:", f)
''',

    "downsample.py": '''"""
Downsampling Module
Performs 2x downsampling with low-pass filtering.
"""

import numpy as np
from scipy.ndimage import convolve


def downsample(I, filter_coeffs):
    """
    Downsample image by 2 with prior low-pass filtering.
    
    Parameters:
        I: Input image (H x W x C or H x W)
        filter_coeffs: 1D separable low-pass filter
    
    Returns:
        Downsampled image (H/2 x W/2 x C or H/2 x W/2)
    """
    if len(I.shape) == 2:
        I = I[:, :, np.newaxis]
    
    border_mode = 'symmetric'
    
    R = convolve(I, filter_coeffs[:, np.newaxis], mode=border_mode)
    R = convolve(R, filter_coeffs[np.newaxis, :], mode=border_mode)
    
    r, c, k = I.shape
    R = R[0:r:2, 0:c:2, :]
    
    if R.shape[2] == 1:
        R = R[:, :, 0]
    
    return R


if __name__ == "__main__":
    test_img = np.random.rand(100, 100, 3)
    from pyramid_filter import pyramid_filter
    filter_coeffs = pyramid_filter()
    
    downsampled = downsample(test_img, filter_coeffs)
    print(f"Original shape: {test_img.shape}")
    print(f"Downsampled shape: {downsampled.shape}")
''',

    "upsample.py": '''"""
Upsampling Module
Performs 2x upsampling with interpolation.
"""

import numpy as np
from scipy.ndimage import convolve


def upsample(I, odd, filter_coeffs):
    """
    Upsample image by 2 with interpolation.
    
    Parameters:
        I: Input image (H x W x C or H x W)
        odd: 2-element array indicating if upsampled image should be odd for each dimension
        filter_coeffs: 1D separable low-pass filter
    
    Returns:
        Upsampled image (2H x 2W x C or 2H x 2W)
    """
    if len(I.shape) == 2:
        I = I[:, :, np.newaxis]
        was_2d = True
    else:
        was_2d = False
    
    from numpy.pad import pad
    
    I = pad(I, ((1, 1), (1, 1), (0, 0)), mode='edge')
    
    r = 2 * I.shape[0]
    c = 2 * I.shape[1]
    k = I.shape[2]
    
    R = np.zeros((r, c, k))
    R[0:r:2, 0:c:2, :] = 4 * I
    
    R = convolve(R, filter_coeffs[:, np.newaxis], mode='constant')
    R = convolve(R, filter_coeffs[np.newaxis, :], mode='constant')
    
    R = R[2:r - 2 - odd[0], 2:c - 2 - odd[1], :]
    
    if was_2d:
        R = R[:, :, 0]
    
    return R


if __name__ == "__main__":
    test_img = np.random.rand(50, 50, 3)
    odd = np.array([0, 0])
    from pyramid_filter import pyramid_filter
    filter_coeffs = pyramid_filter()
    
    upsampled = upsample(test_img, odd, filter_coeffs)
    print(f"Original shape: {test_img.shape}")
    print(f"Upsampled shape: {upsampled.shape}")
''',

    "gaussian_pyramid.py": '''"""
Gaussian Pyramid Construction Module
Constructs Gaussian pyramid from input image.
"""

import numpy as np
from downsample import downsample
from pyramid_filter import pyramid_filter


def gaussian_pyramid(I, nlev=None):
    """
    Construct Gaussian pyramid from image.
    
    Parameters:
        I: Input image (H x W x C)
        nlev: Number of pyramid levels (optional, auto-computed if not provided)
    
    Returns:
        list: Gaussian pyramid as list of images
    """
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


if __name__ == "__main__":
    test_img = np.random.rand(256, 256, 3)
    
    gp = gaussian_pyramid(test_img)
    
    for i, level in enumerate(gp):
        print(f"Level {i}: shape {level.shape}")
''',

    "laplacian_pyramid.py": '''"""
Laplacian Pyramid Construction Module
Constructs Laplacian pyramid from input image.
"""

import numpy as np
from downsample import downsample
from upsample import upsample
from pyramid_filter import pyramid_filter


def laplacian_pyramid(I, nlev=None):
    """
    Construct Laplacian pyramid from image.
    
    Parameters:
        I: Input image (H x W x C)
        nlev: Number of pyramid levels (optional)
    
    Returns:
        list: Laplacian pyramid
    """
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


if __name__ == "__main__":
    test_img = np.random.rand(256, 256, 3)
    
    lp = laplacian_pyramid(test_img)
    
    for i, level in enumerate(lp):
        print(f"Level {i}: shape {level.shape}")
''',

    "reconstruct_laplacian_pyramid.py": '''"""
Laplacian Pyramid Reconstruction Module
Reconstructs image from Laplacian pyramid.
"""

import numpy as np
from upsample import upsample
from pyramid_filter import pyramid_filter


def reconstruct_laplacian_pyramid(pyr):
    """
    Reconstruct image from Laplacian pyramid.
    
    Parameters:
        pyr: Laplacian pyramid (list of images)
    
    Returns:
        numpy.ndarray: Reconstructed image
    """
    nlev = len(pyr)
    filter_coeffs = pyramid_filter()
    
    R = pyr[-1].copy()
    
    for l in range(nlev - 2, -1, -1):
        odd = 2 * np.array(R.shape[:2]) - np.array(pyr[l].shape[:2])
        R = pyr[l] + upsample(R, odd, filter_coeffs)
    
    return R


if __name__ == "__main__":
    import numpy as np
    from laplacian_pyramid import laplacian_pyramid
    
    test_img = np.random.rand(128, 128, 3)
    
    lp = laplacian_pyramid(test_img)
    reconstructed = reconstruct_laplacian_pyramid(lp)
    
    print(f"Original shape: {test_img.shape}")
    print(f"Reconstructed shape: {reconstructed.shape}")
    print(f"Max difference: {np.max(np.abs(test_img - reconstructed))}")
''',

    "load_images.py": '''"""
Image Loading Module
Loads a sequence of images from a directory.
"""

import os
import numpy as np
from PIL import Image


def load_images(path, reduce=1):
    """
    Load a sequence of images from directory.
    
    Parameters:
        path: Directory path containing images
        reduce: Downsampling factor (optional, default=1)
    
    Returns:
        numpy.ndarray: Image stack (H x W x 3 x N)
    """
    if not (0 < reduce <= 1):
        raise ValueError("reduce must fulfill: 0 < reduce <= 1")
    
    jpg_files = [f for f in os.listdir(path) if f.lower().endswith('.jpg')]
    ppm_files = [f for f in os.listdir(path) if f.lower().endswith('.ppm')]
    
    if len(jpg_files) > 0:
        files = jpg_files
    elif len(ppm_files) > 0:
        files = ppm_files
    else:
        raise FileNotFoundError("no files found")
    
    files.sort()
    
    first_img = Image.open(os.path.join(path, files[0])).convert('RGB')
    sz = np.array(first_img.size)
    
    r = int(np.floor(sz[1] * reduce))
    c = int(np.floor(sz[0] * reduce))
    
    I = np.zeros((r, c, 3, len(files)))
    
    for i, filename in enumerate(files):
        filepath = os.path.join(path, filename)
        img = Image.open(filepath).convert('RGB')
        im = np.array(img, dtype=np.float64) / 255.0
        
        if im.shape[0] != sz[1] or im.shape[1] != sz[0]:
            raise ValueError("images must all have the same size")
        
        if reduce < 1:
            img_resized = img.resize((c, r), Image.BICUBIC)
            im = np.array(img_resized, dtype=np.float64) / 255.0
        
        I[:, :, :, i] = im
    
    return I


if __name__ == "__main__":
    print("Testing load_images...")
    print("Usage: I = load_images('path/to/images')")
''',

    "display_pyramid.py": '''"""
Pyramid Display Module
Displays pyramid contents horizontally.
"""

import numpy as np
import matplotlib.pyplot as plt


def display_pyramid(pyr):
    """
    Display the contents of a pyramid.
    
    Parameters:
        pyr: Pyramid as returned by gaussian_pyramid or laplacian_pyramid
    """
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


if __name__ == "__main__":
    import numpy as np
    from gaussian_pyramid import gaussian_pyramid
    
    test_img = np.random.rand(128, 128, 3)
    gp = gaussian_pyramid(test_img)
    
    display_pyramid(gp)
    print("Close the figure to exit")
    plt.show()
'''
}

print("File generation script ready!")
