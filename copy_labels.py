# copy_labels.py
import os
import shutil

DATA = r"D:\111\Sail through waves\data"
src = os.path.join(DATA, "detection", "yolo")
dst = os.path.join(DATA, "labels")

os.makedirs(dst, exist_ok=True)
for f in os.listdir(src):
    if f.endswith(".txt"):
        shutil.copy2(os.path.join(src, f), dst)
print("标签复制完成！")