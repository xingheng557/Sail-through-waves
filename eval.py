# -*- coding: utf-8 -*-
"""
WaterScenes 数据集评估 YOLOv8 模型
每次评估结果保存到 runs/val1, val2, ... 并输出 CSV 文件
"""

from ultralytics import YOLO
import os
import glob
import argparse
import re
import csv
import numpy as np

# ===== 配置 =====
DATA_YAML = os.path.join(os.path.dirname(__file__), "waterscenes.yaml")
MODEL_NAME = "yolo26n"  # 用于自动查找模型

# 评估参数
IMG_SIZE = 640
BATCH = 16
DEVICE = 0
WORKERS = 4

# 结果保存根目录
RUNS_DIR = r"D:\111\Sail through waves\runs"


def get_next_val_name(base_dir, prefix="val"):
    """获取下一个可用的 val 目录名，如 val1, val2, val3..."""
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


def find_best_model():
    """自动查找最新的best.pt"""
    # 优先查找 train1, train2... 等自动编号的目录
    candidates = sorted(
        glob.glob(os.path.join(RUNS_DIR, "train*", "weights", "best.pt")),
        key=os.path.getmtime,
        reverse=True
    )
    if not candidates:
        # 兼容旧的命名方式
        candidates = sorted(
            glob.glob(os.path.join(RUNS_DIR, "train", "*", "weights", "best.pt")),
            key=os.path.getmtime,
            reverse=True
        )
    return candidates[0] if candidates else None


def evaluate(model_path=None, split="test"):
    """
    评估模型

    Args:
        model_path: 模型路径，None则自动查找
        split: 评估集，test或val
    """
    # 查找模型
    if model_path is None:
        model_path = find_best_model()

    if not model_path or not os.path.exists(model_path):
        print(f"❌ 未找到模型文件")
        print(f"请指定模型路径: python eval.py --model path/to/best.pt")
        return

    # 尝试从模型路径中提取 train 编号，使 val 目录与 train 目录对应
    match = re.search(r"train(\d+)", model_path)
    if match:
        val_name = f"val{match.group(1)}"
    else:
        val_name = get_next_val_name(RUNS_DIR, prefix="val")

    val_dir = os.path.join(RUNS_DIR, val_name)

    print(f"\n{'='*60}")
    print(f"评估模型")
    print(f"{'='*60}")
    print(f"模型: {model_path}")
    print(f"数据: {DATA_YAML}")
    print(f"评估集: {split}")
    print(f"结果保存目录: {val_dir}")

    # 加载模型
    model = YOLO(model_path)

    # 验证，指定 project 和 name 控制保存路径
    metrics = model.val(
        data=DATA_YAML,
        split=split,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        plots=True,
        project=RUNS_DIR,   # 根目录 D:\111\Sail through waves\runs
        name=val_name,      # val1, val2, ...
        exist_ok=False,     # 若目录已存在则报错，防止覆盖（但因提取编号，一般不会重复）
    )

    # 输出结果
    print(f"\n{'='*60}")
    print(f"📊 评估结果")
    print(f"{'='*60}")
    print(f"  mAP50-95:  {metrics.box.map:.4f}")
    print(f"  mAP50:     {metrics.box.map50:.4f}")
    print(f"  mAP75:     {metrics.box.map75:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall:    {metrics.box.mr:.4f}")

    # 各类别性能
    class_names = {
        0: "pedestrian", 1: "pier", 2: "buoy", 3: "sailor",
        4: "ship", 5: "boat", 6: "vessel", 7: "kayak"
    }

    per_class_ap50 = None
    per_class_map50_95 = None

    if hasattr(metrics, 'ap_class_index') and metrics.ap_class_index is not None:
        # 尝试获取每类AP50
        if hasattr(metrics.box, 'ap50_per_class'):
            per_class_ap50 = metrics.box.ap50_per_class
        elif hasattr(metrics.box, 'all_ap50'):
            per_class_ap50 = metrics.box.all_ap50

        # 获取每类mAP50-95 (备选)
        if hasattr(metrics.box, 'maps'):
            per_class_map50_95 = metrics.box.maps
        elif hasattr(metrics.box, 'all_maps'):
            per_class_map50_95 = metrics.box.all_maps

        if per_class_ap50 is not None:
            print(f"\n各类别AP50:")
            for i, ap in enumerate(per_class_ap50):
                cls_id = metrics.ap_class_index[i] if i < len(metrics.ap_class_index) else i
                cls_name = class_names.get(int(cls_id), f"class_{int(cls_id)}")
                print(f"  {cls_name:12s}: {ap:.4f}")
        elif per_class_map50_95 is not None:
            print(f"\n各类别mAP50-95:")
            for i, m in enumerate(per_class_map50_95):
                cls_id = metrics.ap_class_index[i] if i < len(metrics.ap_class_index) else i
                cls_name = class_names.get(int(cls_id), f"class_{int(cls_id)}")
                print(f"  {cls_name:12s}: {m:.4f}")

    # ---------- 保存 CSV 文件 ----------
    csv_path = os.path.join(val_dir, "eval_metrics.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # 写入总体指标
        writer.writerow(["Metric", "Value"])
        writer.writerow(["mAP50-95", f"{metrics.box.map:.4f}"])
        writer.writerow(["mAP50", f"{metrics.box.map50:.4f}"])
        writer.writerow(["mAP75", f"{metrics.box.map75:.4f}"])
        writer.writerow(["Precision", f"{metrics.box.mp:.4f}"])
        writer.writerow(["Recall", f"{metrics.box.mr:.4f}"])

        # 写入各类别指标（优先 AP50，否则 mAP50-95）
        if per_class_ap50 is not None and len(per_class_ap50) > 0:
            writer.writerow([])
            writer.writerow(["Class", "AP50"])
            for i, ap in enumerate(per_class_ap50):
                cls_id = metrics.ap_class_index[i] if i < len(metrics.ap_class_index) else i
                cls_name = class_names.get(int(cls_id), f"class_{int(cls_id)}")
                writer.writerow([cls_name, f"{ap:.4f}"])
        elif per_class_map50_95 is not None and len(per_class_map50_95) > 0:
            writer.writerow([])
            writer.writerow(["Class", "mAP50-95"])
            for i, m in enumerate(per_class_map50_95):
                cls_id = metrics.ap_class_index[i] if i < len(metrics.ap_class_index) else i
                cls_name = class_names.get(int(cls_id), f"class_{int(cls_id)}")
                writer.writerow([cls_name, f"{m:.4f}"])

    print(f"\n📁 评估指标已保存至: {csv_path}")
    print(f"结果已保存至: {metrics.save_dir}")


def list_models():
    """列出所有可用的模型"""
    all_models = sorted(
        glob.glob(os.path.join(RUNS_DIR, "train*", "weights", "best.pt")),
        key=os.path.getmtime,
        reverse=True
    )
    if not all_models:
        all_models = sorted(
            glob.glob(os.path.join(RUNS_DIR, "train", "*", "weights", "best.pt")),
            key=os.path.getmtime,
            reverse=True
        )

    if not all_models:
        print("未找到训练好的模型")
        return

    print(f"\n找到 {len(all_models)} 个模型:")
    print(f"{'='*80}")
    for i, model_path in enumerate(all_models):
        mtime = os.path.getmtime(model_path)
        size_mb = os.path.getsize(model_path) / (1024*1024)
        import datetime
        time_str = datetime.datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M')
        print(f"{i+1}. {model_path}")
        print(f"   大小: {size_mb:.1f}MB, 时间: {time_str}")
    print(f"{'='*80}")

    print(f"\n使用示例: python eval.py --model {all_models[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='评估YOLO模型')
    parser.add_argument('--model', type=str, default=r"D:\111\Sail through waves\runs\train1\weights\best.pt", help='模型路径')
    parser.add_argument('--split', type=str, default='test', choices=['test', 'val'], help='评估集')
    parser.add_argument('--list', action='store_true', help='列出所有模型')

    args = parser.parse_args()

    if args.list:
        list_models()
    else:
        evaluate(args.model, args.split)