# -*- coding: utf-8 -*-
"""
WaterScenes 数据集评估 YOLOv8 模型
"""

from ultralytics import YOLO
import os
import glob
import argparse

# ===== 配置 =====
DATA_YAML = os.path.join(os.path.dirname(__file__), "waterscenes.yaml")
MODEL_NAME = "yolo26n"  # 用于自动查找模型

# 评估参数
IMG_SIZE = 640
BATCH = 16
DEVICE = 0
WORKERS = 4


def find_best_model():
    """自动查找最新的best.pt"""
    # 优先查找当前配置的训练结果
    candidates = glob.glob(f"runs/train/waterscenes_{MODEL_NAME}*/weights/best.pt")
    
    if not candidates:
        # 查找所有训练结果
        candidates = sorted(
            glob.glob("runs/train/*/weights/best.pt"),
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
    
    print(f"\n{'='*60}")
    print(f"评估模型")
    print(f"{'='*60}")
    print(f"模型: {model_path}")
    print(f"数据: {DATA_YAML}")
    print(f"评估集: {split}")
    
    # 加载模型
    model = YOLO(model_path)
    
    # 验证
    metrics = model.val(
        data=DATA_YAML,
        split=split,
        imgsz=IMG_SIZE,
        batch=BATCH,
        device=DEVICE,
        workers=WORKERS,
        plots=True,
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
    if hasattr(metrics, 'ap_class_index') and metrics.ap_class_index is not None:
        class_names = {
            0: "pedestrian", 1: "pier", 2: "buoy", 3: "sailor",
            4: "ship", 5: "boat", 6: "vessel", 7: "kayak"
        }
        
        print(f"\n各类别AP50:")
        for i, ap in enumerate(metrics.ap50):
            cls_id = metrics.ap_class_index[i] if hasattr(metrics, 'ap_class_index') else i
            cls_name = class_names.get(int(cls_id), f"class_{int(cls_id)}")
            print(f"  {cls_name:12s}: {ap:.4f}")
    
    print(f"\n结果保存在: {os.path.dirname(model_path)}")


def list_models():
    """列出所有可用的模型"""
    all_models = sorted(
        glob.glob("runs/train/*/weights/best.pt"),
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
    parser.add_argument('--model', type=str, default=None, help='模型路径')
    parser.add_argument('--split', type=str, default='test', choices=['test', 'val'], help='评估集')
    parser.add_argument('--list', action='store_true', help='列出所有模型')
    
    args = parser.parse_args()
    
    if args.list:
        list_models()
    else:
        evaluate(args.model, args.split)