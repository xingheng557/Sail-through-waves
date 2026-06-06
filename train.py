# -*- coding: utf-8 -*-
"""
WaterScenes 数据集训练 YOLOv8 模型
每次训练结果保存到 runs/train1, train2, train3... 中
"""

from ultralytics import YOLO
import os

# ===== 配置 =====
DATA_YAML = os.path.join(os.path.dirname(__file__), "waterscenes.yaml")

# 模型选择
YOLO26_MODEL = os.path.join(os.path.dirname(__file__), "..", "ultralytics-main", "yolo26n.pt")
MODEL_PATH = YOLO26_MODEL if os.path.exists(YOLO26_MODEL) else "yolov8s.pt"
MODEL_NAME = "yolo26n" if os.path.exists(YOLO26_MODEL) else "yolov8s"

# 训练参数
EPOCHS = 10
IMG_SIZE = 640
BATCH = 16
DEVICE = 0
WORKERS = 4

# 结果保存根目录
RUNS_DIR = r"D:\111\Sail through waves\runs"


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
    print(f"模型: {MODEL_PATH}")
    print(f"训练轮数: {EPOCHS}, 图像尺寸: {IMG_SIZE}, 批次: {BATCH}")
    print(f"结果保存目录: {save_dir}")

    model = YOLO(MODEL_PATH)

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
        project=RUNS_DIR,          # 根目录 D:\...\runs
        name=run_name,             # train1, train2...
        exist_ok=False,            # 因为我们是新建的，所以设为 False
        pretrained=True,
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