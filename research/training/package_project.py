"""
Package the project into a clean ZIP archive for sharing with collaborators / friends.
Excludes machine-specific virtual environments (.venv), temp caches (__pycache__),
and redundant raw_images (dataset/ already contains the clean, organized images).
"""

import os
import zipfile
from pathlib import Path

def package():
    base_dir = Path(r"C:\Users\Dell\Downloads\SWaMS_India_Plant_Water_Dataset\SWaMS_India_Plant_Water_Dataset")
    output_zip = Path(r"C:\Users\Dell\Downloads\SWaMS_India_Trained_Package.zip")

    exclude_dirs = {".venv", "__pycache__", ".git", ".idea", ".vscode", "raw_images"}
    exclude_extensions = {".pyc"}

    print(f"Creating package: {output_zip} ...")
    total_files = 0

    with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(base_dir):
            # Prune excluded directories
            dirs[:] = [d for d in dirs if d not in exclude_dirs]

            for file in files:
                file_path = Path(root) / file
                if file_path.suffix.lower() in exclude_extensions:
                    continue

                rel_path = file_path.relative_to(base_dir)
                zipf.write(file_path, arcname=rel_path)
                total_files += 1

    size_mb = output_zip.stat().st_size / (1024 * 1024)
    print(f"Package created successfully!")
    print(f"Total files packaged: {total_files}")
    print(f"File size: {size_mb:.2f} MB")
    print(f"Location: {output_zip}")

if __name__ == "__main__":
    package()
