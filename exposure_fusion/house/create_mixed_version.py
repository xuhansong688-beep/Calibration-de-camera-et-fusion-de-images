"""Create mixed version directory and copy files"""
import os
import shutil

source_dir = r"d:\Grenoble\stage\exposure_fusion\python"
dest_dir = r"d:\Grenoble\stage\exposure_fusion\python_mixed"

# 创建新文件夹
if not os.path.exists(dest_dir):
    os.makedirs(dest_dir)

print(f"Created directory: {dest_dir}")

# 复制所有源文件
files_to_copy = [
    "pyramid_filter.py",
    "gaussian_pyramid.py",
    "laplacian_pyramid.py",
    "reconstruct_laplacian_pyramid.py",
    "display_pyramid.py",
    "downsample.py",
    "upsample.py"
]

for filename in files_to_copy:
    src_path = os.path.join(source_dir, filename)
    dst_path = os.path.join(dest_dir, filename)
    if os.path.exists(src_path):
        shutil.copy2(src_path, dst_path)
        print(f"Copied: {filename}")
    else:
        print(f"Warning: {filename} not found!")

print("\nAll base files copied successfully!")
