import os
import torch
from ultralytics import YOLO
from fusion_dataset import FusionDataset
import ultralytics.data.build as build

# 配置
DATA_YAML = os.path.join(os.path.dirname(__file__), "waterscenes.yaml")
RADAR_MAP_DIR = r"E:\waterscenes"
RUNS_DIR = r"D:\111\Sail through waves\runs"
EPOCHS = 100
IMG_SIZE = 640
BATCH = 16
DEVICE = 0
WORKERS = 4

def get_next_run_name(base_dir, prefix="train"):
    # ... (保持不变)
    os.makedirs(base_dir, exist_ok=True)
    existing = [d for d in os.listdir(base_dir) if d.startswith(prefix) and os.path.isdir(os.path.join(base_dir, d))]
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
    print(f"训练轮数: {EPOCHS}, 图像尺寸: {IMG_SIZE}, 批次: {BATCH}")
    print(f"雷达特征图目录: {RADAR_MAP_DIR}")
    print(f"结果保存目录: {save_dir}")

    # ---- 加载并修改模型 ----
    model = YOLO("yolov8n.pt")   # 自动下载官方权重

    # 修改第一层卷积
    old_conv = model.model.model[0].conv
    new_conv = torch.nn.Conv2d(7, old_conv.out_channels,
                               old_conv.kernel_size, old_conv.stride,
                               old_conv.padding, bias=old_conv.bias is not None)
    new_conv.weight.data[:, :3] = old_conv.weight.data
    new_conv.weight.data[:, 3:] = 0.0
    model.model.model[0].conv = new_conv

    # 修改检测头为7类
    detect = model.model.model[-1]
    detect.nc = 7
    detect.no = 7 + detect.reg_max * 4
    ch_list = [256, 512, 1024]    # YOLOv8n 三个检测头的输入通道
    detect.ch = ch_list
    detect.cv2 = torch.nn.ModuleList([torch.nn.Conv2d(c, detect.no, 1) for c in ch_list])
    detect.cv3 = torch.nn.ModuleList([torch.nn.Conv2d(c, detect.no, 1) for c in ch_list])

    # 替换数据集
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
            radar_map_dir=RADAR_MAP_DIR,
            split=mode
        )
    build.build_yolo_dataset = custom_build_dataset

    # 训练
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
        pretrained=False,          # 我们已经手动加载并修改了权重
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