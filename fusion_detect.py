# -*- coding: utf-8 -*-
"""
WaterScenes 相机-雷达融合检测脚本
功能：使用YOLO检测+4D雷达点云投影，为每个检测目标关联雷达深度信息
"""

import os
import sys
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

# ---- 添加 WaterScenes devkit 路径 ----
WATERSCENES_PATH = r"D:\111\WaterScenes-main"
sys.path.insert(0, WATERSCENES_PATH)
from WaterScenes.Transformation import project_pcl_to_image, canvas_crop
from WaterScenes.Config import label_color, label_code

# ---- 配置 ----
DATA_PATH = r"D:\111\Sail through waves\data"
IMG_WIDTH, IMG_HEIGHT = 1920, 1080

# YOLO 类别名称 (WaterScenes 数据集)
CLASS_NAMES = {
    0: "pedestrian", 1: "pier", 2: "buoy", 3: "sailor",
    4: "ship", 5: "boat", 6: "vessel", 7: "kayak"
}


def load_data(frame_id):
    """加载一帧的图像、雷达、标定数据"""
    img_path = os.path.join(DATA_PATH, "image", f"{frame_id}.jpg")
    radar_path = os.path.join(DATA_PATH, "radar", f"{frame_id}.csv")
    calib_path = os.path.join(DATA_PATH, "calib", f"{frame_id}.txt")
    label_path = os.path.join(DATA_PATH, "detection", "yolo", f"{frame_id}.txt")

    # 读取图像
    image = np.array(Image.open(img_path))

    # 读取雷达数据
    radar_df = pd.read_csv(radar_path)

    # 读取标定矩阵
    with open(calib_path, "r") as f:
        lines = f.readlines()
        t_camera_radar = np.array(lines[0].strip().split(' ')[1:], dtype=np.float32).reshape(4, 4)
        camera_projection_matrix = np.array(lines[1].strip().split(' ')[1:], dtype=np.float32).reshape(3, 4)

    # 读取标注（GT）
    gt_boxes = []
    if os.path.exists(label_path):
        with open(label_path, "r") as f:
            for line in f.readlines():
                parts = line.strip().split()
                cls_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:5])
                xmin = int((cx - 0.5 * w) * IMG_WIDTH)
                ymin = int((cy - 0.5 * h) * IMG_HEIGHT)
                xmax = int((cx + 0.5 * w) * IMG_WIDTH)
                ymax = int((cy + 0.5 * h) * IMG_HEIGHT)
                gt_boxes.append({"class": cls_id, "bbox": [xmin, ymin, xmax, ymax]})

    return image, radar_df, t_camera_radar, camera_projection_matrix, gt_boxes


def run_yolo_detection(image, model):
    """运行YOLOv8检测"""
    from ultralytics import YOLO
    results = model(image, verbose=False)
    detections = []
    if results[0].boxes is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        clss = results[0].boxes.cls.cpu().numpy()
        for box, conf, cls in zip(boxes, confs, clss):
            cls = int(cls)
            if conf > 0.25:  # 置信度阈值
                detections.append({
                    "bbox": box.astype(int).tolist(),
                    "conf": float(conf),
                    "class": cls
                })
    return detections


def project_radar(radar_df, t_camera_radar, camera_projection_matrix):
    """将雷达点云投影到图像平面"""
    uvs, point_depth, power, pcl = project_pcl_to_image(
        radar_df, t_camera_radar, camera_projection_matrix, (IMG_HEIGHT, IMG_WIDTH)
    )
    idx = canvas_crop(uvs, (IMG_HEIGHT, IMG_WIDTH), pcl.values, point_depth)
    return uvs[idx], point_depth[idx], power.values[idx], pcl.values[idx]


def associate_radar_with_detections(detections, uvs, depths, powers, pcl_vals):
    """为每个检测框关联雷达点，计算平均距离"""
    for det in detections:
        xmin, ymin, xmax, ymax = det["bbox"]
        radar_indices = []
        for i in range(len(uvs)):
            u, v = uvs[i]
            if xmin <= u <= xmax and ymin <= v <= ymax:
                radar_indices.append(i)

        if radar_indices:
            det["radar_count"] = len(radar_indices)
            det["radar_depth_mean"] = np.mean(depths[radar_indices])
            det["radar_depth_std"] = np.std(depths[radar_indices])
            det["radar_points_uv"] = uvs[radar_indices]
            det["radar_points_depth"] = depths[radar_indices]
        else:
            det["radar_count"] = 0
            det["radar_depth_mean"] = None
            det["radar_depth_std"] = None
            det["radar_points_uv"] = []
            det["radar_points_depth"] = []

    return detections


def visualize(image, detections, uvs, powers, gt_boxes=None, frame_id=""):
    """可视化：检测框 + 雷达点云 + GT框"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 9))
    ax.imshow(image)
    ax.set_title(f"Frame: {frame_id} | Radar + YOLO Fusion", fontsize=14)

    # 绘制雷达点云（按RCS着色）
    if len(uvs) > 0:
        p_norm = np.clip(powers, 0, 10)
        scatter = ax.scatter(uvs[:, 0], uvs[:, 1], c=p_norm, s=1,
                             cmap='jet', alpha=0.6, vmin=0, vmax=5)
        cbar = plt.colorbar(scatter, ax=ax, fraction=0.02, pad=0.02)
        cbar.set_label('RCS (dBsm)', fontsize=10)

    # 绘制检测框
    colors_det = ['#00FF00', '#FF4444', '#4444FF', '#FFFF00', '#FF00FF', '#00FFFF',
                  '#FF8800', '#88FF00']
    for det in detections:
        xmin, ymin, xmax, ymax = det["bbox"]
        cls_id = det["class"]
        cls_name = CLASS_NAMES.get(cls_id, f"cls_{cls_id}")
        color = colors_det[cls_id % len(colors_det)]

        rect = Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                         linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)

        # 标签
        label_parts = [f"{cls_name} {det['conf']:.2f}"]
        if det["radar_count"] > 0:
            label_parts.append(f"depth:{det['radar_depth_mean']:.1f}m")
            label_parts.append(f"pts:{det['radar_count']}")
        label = " | ".join(label_parts)
        ax.text(xmin, ymin - 8, label, fontsize=9, color='white',
                bbox=dict(boxstyle='round', facecolor=color, alpha=0.8))

    # 绘制GT框（绿色虚线）
    if gt_boxes:
        for gt in gt_boxes:
            xmin, ymin, xmax, ymax = gt["bbox"]
            rect = Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                             linewidth=1.5, edgecolor='lime', facecolor='none',
                             linestyle='--')
            ax.add_patch(rect)
            cls_name = CLASS_NAMES.get(gt["class"], f"cls_{gt['class']}")
            ax.text(xmin, ymax + 12, f"GT:{cls_name}", fontsize=8,
                    color='lime', bbox=dict(facecolor='black', alpha=0.5))

    # 图例
    legend_handles = [
        mpatches.Patch(color='lime', alpha=0.5, label='Ground Truth'),
        mpatches.Patch(color=(1, 0.4, 0.4, 0.5), label='YOLO Detection')
    ]
    ax.legend(handles=legend_handles, loc='upper right', fontsize=9)

    ax.axis('off')
    plt.tight_layout()
    return fig


def main():
    # 加载YOLO模型best.pt模型路径（修改这里）
    ##MODEL_PATH = r"D:\111\my_training\runs\detect\train\weights\best.pt"
    print("加载 YOLO 模型...")
    from ultralytics import YOLO
    model_path = "yolov8s.pt"  # 使用预训练模型
    model = YOLO(model_path)
    print("模型加载完毕！")

    # 处理多帧
    frame_ids = ["00001", "00002", "00003", "00010", "00050"]

    for frame_id in frame_ids:
        print(f"\n处理帧: {frame_id}")
        try:
            image, radar_df, T_cr, P_cam, gt_boxes = load_data(frame_id)
        except FileNotFoundError as e:
            print(f"  跳过 {frame_id}: 文件缺失 - {e}")
            continue

        # YOLO检测
        detections = run_yolo_detection(image, model)
        print(f"  检测到 {len(detections)} 个目标")

        # 雷达投影
        uvs, depths, powers, pcl_vals = project_radar(radar_df, T_cr, P_cam)
        print(f"  投影 {len(uvs)} 个雷达点到图像")

        # 关联
        detections = associate_radar_with_detections(detections, uvs, depths, powers, pcl_vals)
        for det in detections:
            if det["radar_count"] > 0:
                print(f"  [{CLASS_NAMES.get(det['class'],'?')}] "
                      f"bbox={det['bbox']}, conf={det['conf']:.2f}, "
                      f"depth={det['radar_depth_mean']:.1f}±{det['radar_depth_std']:.1f}m, "
                      f"radar_pts={det['radar_count']}")

        # 可视化
        fig = visualize(image, detections, uvs, powers, gt_boxes, frame_id)

        # 保存结果
        os.makedirs("./output", exist_ok=True)
        fig.savefig(f"./output/fusion_{frame_id}.jpg", dpi=100, bbox_inches='tight')
        print(f"  结果已保存: ./output/fusion_{frame_id}.jpg")
        plt.close(fig)


if __name__ == "__main__":
    main()
