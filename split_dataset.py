# split_dataset.py
import os
import shutil

DATA = r"D:\111\Sail through waves\data"
IMG_SRC = os.path.join(DATA, "images")
LBL_SRC = os.path.join(DATA, "labels")

# 输出目录（物理划分）
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(DATA, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(DATA, split, "labels"), exist_ok=True)

# 处理每个 txt 文件
for split in ["train", "val", "test"]:
    txt_path = os.path.join(DATA, f"{split}.txt")
    if not os.path.exists(txt_path):
        print(f"{split}.txt 不存在，跳过")
        continue

    with open(txt_path, "r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip()]

    img_dst_dir = os.path.join(DATA, split, "images")
    lbl_dst_dir = os.path.join(DATA, split, "labels")

    copied = 0
    missing_img = 0
    missing_lbl = 0

    for line in lines:
        # 统一分隔符
        line = line.replace("\\", "/")
        # 提取文件名，例如 "images/00001.jpg"
        parts = line.split("/")
        if len(parts) >= 2:
            filename = parts[-1]  # "00001.jpg"
        else:
            filename = line  # 可能直接是文件名

        src_img = os.path.join(IMG_SRC, filename)
        src_lbl = os.path.join(LBL_SRC, filename.replace(".jpg", ".txt"))

        if not os.path.exists(src_img):
            missing_img += 1
            continue
        if not os.path.exists(src_lbl):
            missing_lbl += 1
            continue

        # 复制
        shutil.copy2(src_img, os.path.join(img_dst_dir, filename))
        shutil.copy2(src_lbl, os.path.join(lbl_dst_dir, filename.replace(".jpg", ".txt")))
        copied += 1

    print(f"{split}: 成功复制 {copied} 对，缺失图像 {missing_img}，缺失标签 {missing_lbl}")

print("\n数据集物理划分完成！")
print(f"训练集: {DATA}/train/images & {DATA}/train/labels")
print(f"验证集: {DATA}/val/images   & {DATA}/val/labels")
print(f"测试集: {DATA}/test/images  & {DATA}/test/labels")