# remove_vessel_labels.py
import os

DATA_ROOT = r"D:\111\Sail through waves\data"
for split in ["train", "val", "test"]:
    label_dir = os.path.join(DATA_ROOT, split, "labels")
    for fname in os.listdir(label_dir):
        if not fname.endswith(".txt"):
            continue
        path = os.path.join(label_dir, fname)
        with open(path, "r") as f:
            lines = f.readlines()
        # 只保留不是类别6的行
        new_lines = [l for l in lines if not l.startswith("6 ")]
        with open(path, "w") as f:
            f.writelines(new_lines)
    print(f"{split} 处理完成")