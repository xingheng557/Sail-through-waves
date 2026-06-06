# check_split.py
import os

DATA = r"D:\111\Sail through waves\data"
for split in ["train", "val", "test"]:
    img_dir = os.path.join(DATA, split, "images")
    lbl_dir = os.path.join(DATA, split, "labels")
    imgs = len(os.listdir(img_dir)) if os.path.exists(img_dir) else 0
    lbls = len(os.listdir(lbl_dir)) if os.path.exists(lbl_dir) else 0
    print(f"{split}: 图像 {imgs} 张，标签 {lbls} 个")