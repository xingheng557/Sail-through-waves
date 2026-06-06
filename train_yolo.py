# -*- coding: utf-8 -*-
"""
在 WaterScenes 数据集上训练 YOLOv8 模型
"""

from ultralytics import YOLO
import os
import glob

# 数据集配置文件
DATA_YAML = os.path.join(os.path.dirname(__file__), "waterscenes.yaml")

# 自定义模型权重路径（你的 yolo26 模型）
YOLO26_MODEL = os.path.join(os.path.dirname(__file__), "..", "ultralytics-main", "yolo26n.pt")

# 训练参数
MODEL_PATH = YOLO26_MODEL  if os.path.exists(YOLO26_MODEL) else "yolov8s.pt"
MODEL_NAME = "yolo26n"     if os.path.exists(YOLO26_MODEL) else "yolov8s"
EPOCHS = 100
IMG_SIZE = 640
BATCH = 16
DEVICE = 0
WORKERS = 4


def train():
    print(f"数据配置: {DATA_YAML}")
    print(f"模型: {MODEL_PATH}")
    print(f"训练轮数: {EPOCHS}, 图像尺寸: {IMG_SIZE}, 批次: {BATCH}")

    # 加载自定义 yolo26 模型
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
        project="runs/train",
        name=f"waterscenes_{MODEL_NAME}",
        exist_ok=True,
        pretrained=True,
        optimizer="auto",
        verbose=True,
        seed=42,
        hsv_h=0.015,  hsv_s=0.7,  hsv_v=0.4,
        degrees=10,   translate=0.1, scale=0.5,
        shear=2,      perspective=0.0,
        flipud=0.0,   fliplr=0.5,
        mosaic=1.0,   mixup=0.1,
    )

    best_pt = os.path.join(results.save_dir, "weights", "best.pt")
    print(f"\n✅ 训练完成！最佳模型: {best_pt}")
    return best_pt


def evaluate(model_path=None):
    """在测试集上评估模型"""
    if model_path is None:
        candidates = glob.glob(f"runs/train/waterscenes_{MODEL_NAME}/weights/best.pt")
        if not candidates:
            candidates = sorted(glob.glob("runs/train/*/weights/best.pt"),
                              key=os.path.getmtime, reverse=True)
        model_path = candidates[0] if candidates else None

    if not model_path or not os.path.exists(model_path):
        print(f"未找到模型: {model_path}")
        print("请先运行 train()")
        return

    print(f"评估模型: {model_path}")
    model = YOLO(model_path)

    metrics = model.val(
        data=DATA_YAML,
        split="test",
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        plots=True,
    )

    print(f"\n📊 评估结果:")
    print(f"  mAP50-95:  {metrics.box.map:.4f}")
    print(f"  mAP50:     {metrics.box.map50:.4f}")
    print(f"  mAP75:     {metrics.box.map75:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall:    {metrics.box.mr:.4f}")


if __name__ == "__main__":
    best_pt = train()
    evaluate(best_pt)