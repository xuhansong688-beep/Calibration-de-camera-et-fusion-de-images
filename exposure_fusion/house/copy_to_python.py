"""
Copy all Python files to python folder
"""
import shutil
import os

source = r"d:\Grenoble\stage\exposure_fusion\house"
dest = r"d:\Grenoble\stage\exposure_fusion\python"

files = [
    "pyramid_filter.py",
    "downsample.py",
    "upsample.py",
    "gaussian_pyramid.py",
    "laplacian_pyramid.py",
    "reconstruct_laplacian_pyramid.py",
    "load_images.py",
    "display_pyramid.py",
    "exposure_fusion.py",
    "example.py"
]

for f in files:
    src_path = os.path.join(source, f)
    dst_path = os.path.join(dest, f)
    if os.path.exists(src_path):
        shutil.copy2(src_path, dst_path)
        print(f"Copied: {f}")
    else:
        print(f"Not found: {f}")

print(f"\nAll files copied to {dest}")
