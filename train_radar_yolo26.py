# -*- coding: utf-8 -*-
"""
WaterScenes 雷达-图像融合训练 YOLO26 模型
使用早期融合（通道拼接）策略。
每次训练结果保存到 runs/train1, train2, train3... 中
"""

import os
import torch
from ultralytics import YOLO
from fusion_dataset import FusionDataset

# ===== 配置 =====
# 7 类数据配置文件（已移除 vessel）
DATA_YAML = os.path.join(os.path.dirname(__file__), "waterscenes_no_vessel.yaml")

# 多通道模型配置文件（ch=7，即 RGB + 4 雷达通道）
MODEL_YAML = os.path.join(os.path.dirname(__file__), "yolo26n_radar.yaml")

# 预训练权重（原始 3 通道 yolo26n）
PRETRAINED = os.path.join(os.path.dirname(__file__), "..", "ultralytics-main", "yolo26n.pt")

# 训练参数
EPOCHS = 100
IMG_SIZE = 640
BATCH = 16
DEVICE = 0
WORKERS = 4
# 结果保存根目录
RUNS_DIR = r"D:\111\Sail through waves\runs"

# 雷达特征图存放目录（已在 E 盘生成）
RADAR_MAP_DIR = r"E:\waterscenes"


def get_next_run_name(base_dir, prefix="train"):
    """获取下一个可用的目录名，如 train1, train2, train3..."""
    os.makedirs(base_dir, exist_ok=True)
    existing = [
        d for d in os.listdir(base_dir)
        if d.startswith(prefix) and os.path.isdir(os.path.join(base_dir, d))
    ]
    max_num = 0
    for d in existing:
        try:
            num = int(d[len(prefix):])
            max_num = max(max_num, num)
        except ValueError:
            pass
    return f"{prefix}{max_num + 1}"


def train():
    run_name = get_next_run_name(RUNS_DIR, prefix="train")
    save_dir = os.path.join(RUNS_DIR, run_name)

    print(f"数据配置: {DATA_YAML}")
    print(f"模型配置: {MODEL_YAML}")
    print(f"预训练权重: {PRETRAINED}")
    print(f"训练轮数: {EPOCHS}, 图像尺寸: {IMG_SIZE}, 批次: {BATCH}")
    print(f"雷达特征图目录: {RADAR_MAP_DIR}")
    print(f"结果保存目录: {save_dir}")

    # ---------- 构建模型 ----------
    # 使用多通道 yaml 创建模型（该 yaml 应设置 ch: 7）
    model = YOLO(MODEL_YAML, task='detect')

    # 加载预训练权重，并自动适配第一层卷积的通道数
    if os.path.exists(PRETRAINED):
        ckpt = torch.load(PRETRAINED, map_location='cpu')
        model_state = ckpt['model'].model
        # 获取预训练权重中第一层卷积的权重形状
        old_weight = model_state[0].conv.weight  # shape: (out_channels, 3, kernel, kernel)
        new_in_channels = 7  # 3 RGB + 4 雷达
        if old_weight.shape[1] != new_in_channels:
            print(f"扩展第一层输入通道：{old_weight.shape[1]} -> {new_in_channels}")
            # 创建新的卷积权重，复制 RGB 部分，雷达部分用 0 初始化
            new_weight = torch.zeros(old_weight.shape[0], new_in_channels,
                                    *old_weight.shape[2:])
            new_weight[:, :3] = old_weight  # 前 3 通道复制预训练权重
            model_state[0].conv.weight = torch.nn.Parameter(new_weight)
            # 同时将模型定义中的输入通道数改为 7，避免 size mismatch
            model.model.yaml['ch'] = new_in_channels
            model.model.model[0].conv.in_channels = new_in_channels
            # 重新构建第一层卷积，使其与权重形状匹配
            # 因为 ultralytics 在加载 state_dict 时会自动处理，这里直接 load_state_dict
        # 加载修改后的权重（严格模式关闭，允许第一层差异）
        model.model.load_state_dict(model_state.state_dict(), strict=False)
        print("已加载预训练权重并完成通道扩展。")
    else:
        print("未找到预训练权重，将从头训练。")

    # ---------- 替换数据集构建函数 ----------
    def custom_build_dataset(img_path, batch, data, mode, rect=False, stride=32):
        return FusionDataset(
            img_path=img_path,
            imgsz=IMG_SIZE,
            batch_size=batch,
            augment=mode == 'train',
            hyp=model.overrides,
            rect=rect,
            cache=False,
            single_cls=False,
            stride=int(stride),
            pad=0.0 if mode == 'train' else 0.5,
            prefix=f'{mode}: ',
            data=data,
            radar_map_dir=RADAR_MAP_DIR  # 雷达特征图存放路径
        )

    import ultralytics.data.build as build
    build.build_yolo_dataset = custom_build_dataset

    # ---------- 开始训练 ----------
    results = model.train(
        data=DATA_YAML,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        patience=20,
        save=True,
        save_period=10,
        project=RUNS_DIR,
        name=run_name,
        exist_ok=False,
        pretrained=False,   # 我们已经手动加载了权重
        optimizer="auto",
        verbose=True,
        seed=42,
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
        degrees=10, translate=0.1, scale=0.5,
        shear=2, perspective=0.0,
        flipud=0.0, fliplr=0.5,
        mosaic=1.0, mixup=0.1,
    )

    best_pt = os.path.join(results.save_dir, "weights", "best.pt")
    print(f"\n✅ 训练完成！最佳模型: {best_pt}")
    return best_pt


if __name__ == "__main__":
    train()