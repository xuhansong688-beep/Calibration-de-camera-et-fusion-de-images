"""Copy fixed files to python directory"""
import os
import shutil

source_dir = r"d:\Grenoble\stage\exposure_fusion\house"
dest_dir = r"d:\Grenoble\stage\exposure_fusion\python"

# 修复后的 downsample.py
downsample_code = '''"""Downsampling Module"""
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
'''

# 修复后的 upsample.py
upsample_code = '''"""Upsampling Module"""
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
'''

# 写入文件
with open(os.path.join(dest_dir, "downsample.py"), "w") as f:
    f.write(downsample_code)

with open(os.path.join(dest_dir, "upsample.py"), "w") as f:
    f.write(upsample_code)

print("Files copied and fixed successfully!")
