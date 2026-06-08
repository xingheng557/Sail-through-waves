# fix_kayak_labels.py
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
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if parts and parts[0] == "7":
                parts[0] = "6"
            new_lines.append(" ".join(parts) + "\n")
        with open(path, "w") as f:
            f.writelines(new_lines)
    print(f"{split} 中的 kayak ID 已调整为 6")