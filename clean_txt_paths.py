# -*- coding: utf-8 -*-
"""
将 train.txt / val.txt / test.txt 中的路径从 ./images/xxx.jpg 转为 images/xxx.jpg
"""

import os

DATA_ROOT = r"D:\111\Sail through waves\data"
TXT_FILES = ["train.txt", "val.txt", "test.txt"]

for filename in TXT_FILES:
    filepath = os.path.join(DATA_ROOT, filename)
    if not os.path.exists(filepath):
        print(f"{filename} 不存在，跳过")
        continue

    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    cleaned = []
    for line in lines:
        line = line.strip()
        if line.startswith("./"):
            line = line[2:]   # 去掉 ./
        if line:              # 忽略空行
            cleaned.append(line)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(cleaned))

    print(f"{filename} 已清理，保留 {len(cleaned)} 行")

print("完成")