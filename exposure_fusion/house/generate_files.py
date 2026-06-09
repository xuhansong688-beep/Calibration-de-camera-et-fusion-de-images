"""
Script to generate all Python exposure fusion files
"""

import os

base_path = r"d:\Grenoble\stage\exposure_fusion\python"

files = {
    "pyramid_filter.py": '''"""Pyramid Filter Module"""
import numpy as np

def pyramid_filter():
    """Returns 5-tap low pass filter"""
    return np.array([0.0625, 0.25, 0.375, 0.25, 0.0625])
''',

    "downsample.py": '''"""Downsampling Module"""
import numpy as np
from scipy.ndimage import convolve

def downsample(I, filter_coeffs):
    """Downsample by 2 with low-pass filter"""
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
''',

    "upsample.py": '''"""Upsampling Module"""
import numpy as np
from scipy.ndimage import convolve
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
    
    R = convolve(R, filter_coeffs[:, np.newaxis], mode='constant')
    R = convolve(R, filter_coeffs[np.newaxis, :], mode='constant')
    
    R = R[2:r - 2 - odd[0], 2:c - 2 - odd[1], :]
    
    if was_2d:
        R = R[:, :, 0]
    
    return R
''',

    "gaussian_pyramid.py": '''"""Gaussian Pyramid Module"""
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
''',

    "laplacian_pyramid.py": '''"""Laplacian Pyramid Module"""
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
''',

    "reconstruct_laplacian_pyramid.py": '''"""Reconstruction Module"""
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
''',

    "load_images.py": '''"""Image Loading Module"""
import os
import numpy as np
from PIL import Image

def load_images(path, reduce=1):
    """Load image sequence from directory"""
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
''',

    "display_pyramid.py": '''"""Pyramid Display Module"""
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
'''
}

for filename, content in files.items():
    filepath = os.path.join(base_path, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f'Created: {filename}')

print(f'\\nAll basic files created in {base_path}')
