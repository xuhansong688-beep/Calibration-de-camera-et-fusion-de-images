"""Copy the modified files to python_mixed directory"""
import os
import shutil

source_dir = r"d:\Grenoble\stage\exposure_fusion\house"
dest_dir = r"d:\Grenoble\stage\exposure_fusion\python_mixed"

# Copy modified files
files_to_copy = [
    "load_images_final.py",
    "exposure_fusion_final.py",
    "example_final.py"
]

# Rename when copying
rename_map = {
    "load_images_final.py": "load_images.py",
    "exposure_fusion_final.py": "exposure_fusion.py",
    "example_final.py": "example.py"
}

for src_name, dst_name in rename_map.items():
    src_path = os.path.join(source_dir, src_name)
    dst_path = os.path.join(dest_dir, dst_name)
    
    if os.path.exists(src_path):
        shutil.copy2(src_path, dst_path)
        print(f"Copied: {src_name} -> {dst_name}")
    else:
        print(f"Warning: {src_name} not found!")

print("\n✅ All files copied successfully!")
print(f"\nNow you can use: cd {dest_dir}")
print("And run: python example.py")
