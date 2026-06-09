"""Image Loading Module"""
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
