# generate_radar_maps_csv.py
"""
离线生成雷达特征图（.npy），用于多模态融合训练。
使用内置 csv 模块读取雷达 CSV，无需 pandas。
输出目录：E:\waterscenes
"""

import os
import csv
import numpy as np

# ===== 配置 =====
DATA_DIR = r"D:\111\Sail through waves\data"
RADAR_DIR = os.path.join(DATA_DIR, "radar")          # 原始雷达CSV目录
OUT_DIR = r"E:\waterscenes"                          # 输出 .npy 特征图目录（E盘）

IMG_WIDTH = 1920
IMG_HEIGHT = 1080
OUT_H, OUT_W = 640, 640   # 训练时resize后的尺寸

SPLITS = ['train', 'val', 'test']
USE_CHANNELS = ['range', 'power', 'doppler', 'density']


def read_radar_csv(csv_path):
    """用 csv 模块读取雷达文件，返回列名列表和行数据（二维列表）"""
    with open(csv_path, newline='') as f:
        reader = csv.reader(f)
        rows = list(reader)
    if not rows:
        return [], []
    header = rows[0]
    data_rows = rows[1:]
    return header, data_rows


def create_radar_map(csv_path):
    """生成多通道特征图 (C, H, W)"""
    if not os.path.exists(csv_path):
        return np.zeros((len(USE_CHANNELS), OUT_H, OUT_W), dtype=np.float32)

    header, data_rows = read_radar_csv(csv_path)
    if not header or not data_rows:
        return np.zeros((len(USE_CHANNELS), OUT_H, OUT_W), dtype=np.float32)

    # 确定各字段的列索引
    try:
        u_idx = header.index('u')
        v_idx = header.index('v')
    except ValueError:
        # 如果列名不对，尝试其他常见拼写
        try:
            u_idx = header.index('U')
            v_idx = header.index('V')
        except ValueError:
            return np.zeros((len(USE_CHANNELS), OUT_H, OUT_W), dtype=np.float32)

    channel_indices = {}
    for ch in USE_CHANNELS:
        if ch == 'density':
            continue
        if ch in header:
            channel_indices[ch] = header.index(ch)
        else:
            channel_indices[ch] = None

    # 收集有效投影点
    us, vs = [], []
    channel_values = {ch: [] for ch in USE_CHANNELS if ch != 'density'}

    for row in data_rows:
        try:
            u = float(row[u_idx])
            v = float(row[v_idx])
        except (ValueError, IndexError):
            continue
        if 0 <= u < IMG_WIDTH and 0 <= v < IMG_HEIGHT:
            us.append(u)
            vs.append(v)
            for ch, idx in channel_indices.items():
                if idx is not None:
                    try:
                        val = float(row[idx])
                    except (ValueError, IndexError):
                        val = 0.0
                    channel_values[ch].append(val)
                else:
                    channel_values[ch].append(0.0)

    if not us:
        return np.zeros((len(USE_CHANNELS), OUT_H, OUT_W), dtype=np.float32)

    # 缩放坐标
    scale_x = OUT_W / IMG_WIDTH
    scale_y = OUT_H / IMG_HEIGHT
    u_int = np.clip((np.array(us) * scale_x).astype(int), 0, OUT_W - 1)
    v_int = np.clip((np.array(vs) * scale_y).astype(int), 0, OUT_H - 1)

    maps = np.zeros((len(USE_CHANNELS), OUT_H, OUT_W), dtype=np.float32)
    count = np.zeros((OUT_H, OUT_W), dtype=np.int32)

    # 累加各通道数值
    for i, ch in enumerate(USE_CHANNELS):
        if ch == 'density':
            continue
        vals = np.array(channel_values[ch], dtype=np.float32)
        np.add.at(maps[i], (v_int, u_int), vals)
        if i == 0:
            np.add.at(count, (v_int, u_int), 1)

    # 平均
    count = count.astype(np.float32)
    count[count == 0] = 1.0
    for i in range(len(USE_CHANNELS)):
        if USE_CHANNELS[i] == 'density':
            maps[i] = count.copy()  # 密度
        else:
            maps[i] /= count

    # 归一化到 [0,1]
    for i in range(len(USE_CHANNELS)):
        max_val = np.max(maps[i])
        if max_val > 0:
            maps[i] /= max_val

    return maps


def process_split(split_name):
    img_dir = os.path.join(DATA_DIR, split_name, "images")
    out_dir = os.path.join(OUT_DIR, split_name)
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(img_dir):
        print(f"跳过 {split_name}: 图像目录不存在 {img_dir}")
        return

    img_files = [f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg', '.png'))]
    print(f"处理 {split_name} 集，共 {len(img_files)} 张图像")

    for fname in img_files:
        base = os.path.splitext(fname)[0]
        radar_csv = os.path.join(RADAR_DIR, f"{base}.csv")
        out_path = os.path.join(out_dir, f"{base}.npy")

        if os.path.exists(out_path):
            continue

        radar_map = create_radar_map(radar_csv)
        np.save(out_path, radar_map)

    print(f"{split_name} 完成")


if __name__ == "__main__":
    print("开始生成雷达特征图（使用内置 csv 模块）...")
    for split in SPLITS:
        process_split(split)
    print(f"完成！特征图保存至 {OUT_DIR}")