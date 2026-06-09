"""
Image Loading Module (Supports mixed RGB and Grayscale)
"""
import os
import numpy as np
from PIL import Image


def load_images(path, reduce=1):
    """
    Load a sequence of images from directory.
    Supports both RGB and Grayscale images.
    
    Parameters:
        path: Directory path containing images
        reduce: Downsampling factor (optional, default=1)
    
    Returns:
        numpy.ndarray: Image stack (H x W x C x N), C=1 for grayscale, C=3 for RGB
    """
    if not (0 < reduce <= 1):
        raise ValueError("reduce must fulfill: 0 < reduce <= 1")
    
    jpg_files = [f for f in os.listdir(path) if f.lower().endswith('.jpg')]
    ppm_files = [f for f in os.listdir(path) if f.lower().endswith('.ppm')]
    png_files = [f for f in os.listdir(path) if f.lower().endswith('.png')]
    
    files = jpg_files + ppm_files + png_files
    if len(files) == 0:
        raise FileNotFoundError("no files found")
    
    files.sort()
    
    first_img = Image.open(os.path.join(path, files[0]))
    if first_img.mode in ('L', '1', 'P'):  # Grayscale
        channels = 1
    else:  # RGB
        channels = 3
    
    sz = np.array(first_img.size)
    r = int(np.floor(sz[1] * reduce))
    c = int(np.floor(sz[0] * reduce))
    
    I = np.zeros((r, c, channels, len(files)))
    
    for i, filename in enumerate(files):
        filepath = os.path.join(path, filename)
        img = Image.open(filepath)
        
        if img.mode in ('L', '1', 'P'):
            img_gray = img.convert('L')
            if reduce < 1:
                img_gray = img_gray.resize((c, r), Image.BICUBIC)
            im = np.array(img_gray, dtype=np.float64) / 255.0
            if channels == 3:
                im = np.repeat(im[:, :, np.newaxis], 3, axis=2)
        else:
            img_rgb = img.convert('RGB')
            if reduce < 1:
                img_rgb = img_rgb.resize((c, r), Image.BICUBIC)
            im = np.array(img_rgb, dtype=np.float64) / 255.0
            if channels == 1:
                im = np.mean(im, axis=2)
        
        if im.ndim == 2:
            im = im[:, :, np.newaxis]
        
        I[:, :, :, i] = im
    
    return I


if __name__ == "__main__":
    print("Testing load_images...")
    print("Usage: I = load_images('path/to/images')")
