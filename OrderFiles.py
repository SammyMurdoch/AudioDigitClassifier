import os
import shutil

root_dir = "spectrograms_npy"

for filename in os.listdir(root_dir):
    if not filename.endswith(".npy"):
        continue

    label = filename.split("_", 1)[0]

    class_dir = os.path.join(root_dir, label)
    os.makedirs(class_dir, exist_ok=True)

    src_path = os.path.join(root_dir, filename)
    dst_path = os.path.join(class_dir, filename)

    shutil.move(src_path, dst_path)

print("Reorganisation complete.")