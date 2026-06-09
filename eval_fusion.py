# eval_fusion.py
import os, argparse, re, csv, time
import numpy as np
import torch
from ultralytics import YOLO
from fusion_dataset import FusionDataset
import ultralytics.data.build as build

# 配置
DATA_YAML = os.path.join(os.path.dirname(__file__), "waterscenes.yaml")
RADAR_MAP_DIR = r"E:\waterscenes"
RUNS_DIR = r"D:\111\Sail through waves\runs"
IMG_SIZE = 640
BATCH = 16
DEVICE = 0   # 若没有GPU，改为'cpu'
WORKERS = 4

def get_next_val_name(base_dir, prefix="val"):
    os.makedirs(base_dir, exist_ok=True)
    existing = [d for d in os.listdir(base_dir) if d.startswith(prefix) and os.path.isdir(os.path.join(base_dir, d))]
    max_num = 0
    for d in existing:
        try:
            num = int(d[len(prefix):])
            max_num = max(max_num, num)
        except ValueError: pass
    return f"{prefix}{max_num + 1}"

def evaluate(model_path=None, split="test"):
    if model_path is None:
        import glob
        candidates = sorted(glob.glob(os.path.join(RUNS_DIR, "train*", "weights", "best.pt")),
                            key=os.path.getmtime, reverse=True)
        model_path = candidates[0] if candidates else None

    if not model_path or not os.path.exists(model_path):
        print("❌ 未找到模型文件")
        return

    match = re.search(r"train(\d+)", model_path)
    val_name = f"val{match.group(1)}" if match else get_next_val_name(RUNS_DIR)
    val_dir = os.path.join(RUNS_DIR, val_name)
    os.makedirs(val_dir, exist_ok=True)

    print(f"\n{'='*60}\n评估融合模型\n{'='*60}")
    print(f"模型: {model_path}\n数据: {DATA_YAML}\n评估集: {split}\n结果保存: {val_dir}")

    model = YOLO(model_path)

    def custom_build_dataset(img_path, batch, data, mode, rect=False, stride=32):
        return FusionDataset(
            img_path=img_path, imgsz=IMG_SIZE, batch_size=batch,
            augment=False, hyp=model.overrides, rect=rect, cache=False,
            single_cls=False, stride=int(stride), pad=0.5,
            prefix=f'{split}: ', data=data, radar_map_dir=RADAR_MAP_DIR, split=split
        )
    build.build_yolo_dataset = custom_build_dataset

    start_time = time.time()

    metrics = model.val(
        data=DATA_YAML, split=split, imgsz=IMG_SIZE, batch=BATCH,
        device=DEVICE, workers=WORKERS, plots=True,
        project=RUNS_DIR, name=val_name, exist_ok=False,
    )

    total_time = time.time() - start_time
    speed = metrics.speed

    # 输出结果
    print(f"\n{'='*60}\n📊 评估结果\n{'='*60}")
    print(f"  mAP50-95:  {metrics.box.map:.4f}")
    print(f"  mAP50:     {metrics.box.map50:.4f}")
    print(f"  mAP75:     {metrics.box.map75:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall:    {metrics.box.mr:.4f}")

    class_names = {0:"pedestrian",1:"pier",2:"buoy",3:"sailor",4:"ship",5:"boat",6:"kayak"}
    per_class_ap50 = None
    per_class_map50_95 = None
    if hasattr(metrics, 'ap_class_index') and metrics.ap_class_index is not None:
        if hasattr(metrics.box, 'ap50_per_class'):
            per_class_ap50 = metrics.box.ap50_per_class
        elif hasattr(metrics.box, 'all_ap50'):
            per_class_ap50 = metrics.box.all_ap50
        if hasattr(metrics.box, 'maps'):
            per_class_map50_95 = metrics.box.maps
        elif hasattr(metrics.box, 'all_maps'):
            per_class_map50_95 = metrics.box.all_maps

        if per_class_ap50 is not None:
            print("\n各类别AP50:")
            for i, ap in enumerate(per_class_ap50):
                cls_id = metrics.ap_class_index[i] if i < len(metrics.ap_class_index) else i
                cls_name = class_names.get(int(cls_id), f"class_{int(cls_id)}")
                print(f"  {cls_name:12s}: {ap:.4f}")
        elif per_class_map50_95 is not None:
            print("\n各类别mAP50-95:")
            for i, m in enumerate(per_class_map50_95):
                cls_id = metrics.ap_class_index[i] if i < len(metrics.ap_class_index) else i
                cls_name = class_names.get(int(cls_id), f"class_{int(cls_id)}")
                print(f"  {cls_name:12s}: {m:.4f}")

    # 保存性能数据
    perf_csv = os.path.join(val_dir, "performance.csv")
    with open(perf_csv, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(["Metric","Value"])
        w.writerow(["preprocess_ms", f"{speed['preprocess']:.2f}"])
        w.writerow(["inference_ms", f"{speed['inference']:.2f}"])
        w.writerow(["loss_ms", f"{speed['loss']:.2f}"])
        w.writerow(["postprocess_ms", f"{speed['postprocess']:.2f}"])
        total_ms = speed['preprocess'] + speed['inference'] + speed['loss'] + speed['postprocess']
        w.writerow(["total_ms", f"{total_ms:.2f}"])
        w.writerow(["fps", f"{1000.0 / total_ms:.2f}"])
        w.writerow(["total_eval_time_s", f"{total_time:.2f}"])

    print(f"\n⏱️ 性能指标:")
    print(f"  预处理: {speed['preprocess']:.2f} ms, 推理: {speed['inference']:.2f} ms, 后处理: {speed['postprocess']:.2f} ms")
    print(f"  单帧总耗时: {total_ms:.2f} ms, FPS: {1000.0 / total_ms:.1f}")

    # 保存评估指标
    csv_path = os.path.join(val_dir, "eval_metrics.csv")
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(["Metric","Value"])
        w.writerow(["mAP50-95",f"{metrics.box.map:.4f}"])
        w.writerow(["mAP50",f"{metrics.box.map50:.4f}"])
        w.writerow(["mAP75",f"{metrics.box.map75:.4f}"])
        w.writerow(["Precision",f"{metrics.box.mp:.4f}"])
        w.writerow(["Recall",f"{metrics.box.mr:.4f}"])
        if per_class_ap50 is not None and len(per_class_ap50)>0:
            w.writerow([]); w.writerow(["Class","AP50"])
            for i, ap in enumerate(per_class_ap50):
                cls_id = metrics.ap_class_index[i] if i < len(metrics.ap_class_index) else i
                cls_name = class_names.get(int(cls_id), f"class_{int(cls_id)}")
                w.writerow([cls_name, f"{ap:.4f}"])
        elif per_class_map50_95 is not None and len(per_class_map50_95)>0:
            w.writerow([]); w.writerow(["Class","mAP50-95"])
            for i, m in enumerate(per_class_map50_95):
                cls_id = metrics.ap_class_index[i] if i < len(metrics.ap_class_index) else i
                cls_name = class_names.get(int(cls_id), f"class_{int(cls_id)}")
                w.writerow([cls_name, f"{m:.4f}"])

    print(f"\n📁 评估指标: {csv_path}")
    print(f"⏱️ 性能数据: {perf_csv}")
    print(f"结果目录: {metrics.save_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None)
    parser.add_argument('--split', type=str, default='test', choices=['test','val'])
    args = parser.parse_args()
    evaluate(args.model, args.split)